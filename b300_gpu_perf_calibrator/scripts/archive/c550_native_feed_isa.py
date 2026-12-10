"""Recover the closed GEMM feed from a Kineto symbol and check it with the vendor assembler."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import mmap
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from c550_match_device_asm import text_symbols


def bundle_functions(path, symbols):
    """Read only the selected STT_FUNC ranges from the device bundle."""
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        magic = b"__CLANG_OFFLOAD_BUNDLE__"
        if not data[:len(magic)] == magic:
            raise ValueError(f"{path} is not a Clang bundle")
        entries, = struct.unpack_from("<Q", data, len(magic))
        cursor = len(magic) + 8
        for _ in range(entries):
            start, length, size = struct.unpack_from("<QQQ", data, cursor)
            cursor += 24
            target = data[cursor:cursor + size].decode()
            cursor += size
            if length and target.startswith("maca-") and data[start:start + 4] == b"\x7fELF":
                base = start
                break
        else:
            raise ValueError("Device ELF missing")
        table, = struct.unpack_from("<Q", data, base + 40)
        step, count = struct.unpack_from("<HH", data, base + 58)
        sections = [struct.unpack_from("<IIQQQQIIQQ", data, base + table + i * step) for i in range(count)]
        result = {}
        for section in sections:
            if section[1] != 2:  # SHT_SYMTAB
                continue
            names = base + sections[section[6]][4]
            for entry in range(section[4], section[4] + section[5], section[9]):
                name, kind, _, index, value, size = struct.unpack_from("<IBBHQQ", data, base + entry)
                if kind & 15 != 2 or not size:
                    continue
                symbol = data[names + name:data.find(b"\0", names + name)].decode()
                if symbol in symbols:
                    text = sections[index]
                    start = base + text[4] + value - text[3]
                    result[symbol] = bytes(data[start:start + size])
        return target, result


SHARED_READ = {0x4B: "lds_b32", 0x7B: "lds_b64", 0xBB: "lds_b128"}
SHARED_WRITE = {(0x9B, 1): "sts_b32", (0xCB, 1): "sts_b64", (0x0B, 2): "sts_b128"}
BRANCH = {0x60: "bra_smskz", 0x70: "bra_smsks"}


def decode(word, pc):
    lo, hi, dst, zero, arg0, arg1, arg2, arg3 = word
    offset = int.from_bytes(word[2:4], "little")
    row = {"pc": pc}
    if hi == 0 and lo in SHARED_READ:
        row.update(op=SHARED_READ[lo], asm=f"{SHARED_READ[lo]} r{arg3}, r{arg0}, 0x{offset:x}",
                   destination=arg3)
    elif (lo, hi) in SHARED_WRITE:
        op = SHARED_WRITE[lo, hi]
        row.update(op=op, asm=f"{op} r{arg0}, 0x{offset:x}, r{arg1}")
    elif (lo, hi) == (0x19, 2):
        b = (arg1 >> 1) | ((arg2 & 1) << 7)
        c = (arg2 >> 2) | ((arg3 & 3) << 6)
        row.update(op="mma_16x16x16bf16", asm=f"mma_16x16x16bf16 r{dst}, r{arg0}, r{b}, r{c}",
                   destination=dst, a=arg0, b=b, accumulator=c)
    elif word == bytes.fromhex("c003000000000000"):
        row.update(op="barrier", asm="barrier")
    elif lo in BRANCH and word[1:4] == b"\x23\x00\x00":
        target = pc + 8 + int.from_bytes(word[4:8], "little", signed=True) * 8
        row.update(op=BRANCH[lo], target=target, asm=f"{BRANCH[lo]} label_{target}")
    elif word[:2] == b"\x7c\x00":
        # Compare instruction/route fields using the assembler, leaving the descriptor
        # and predicate registers on the native instruction opaque.
        flags = (" ret0_en" if arg3 & 128 else "") + (" bsm" if zero & 4 else "")
        row.update(op="ldg_b128_bsm" if zero & 4 else "ldg_b128_register",
                   variant=f"ldg_b128 r4, r12, 0x0{flags}")
    else:
        return None
    return row


def assemble(rows, code, cpu, compiler, directory):
    by_pc = {row["pc"]: row for row in rows}
    targets = {r["target"] for r in rows if "target" in r}
    program = [".text", ".globl feed", ".type feed,@function", "feed:"]
    field_templates = []
    for pc in range(0, len(code), 8):
        if pc in targets:
            program.append(f"label_{pc}:")
        row = by_pc.get(pc, {})
        word = code[pc:pc + 8]
        program.append(row.get("asm", ".byte " + ",".join(map(str, word))))
        if "variant" in row:
            field_templates.append((row, word))
    program.extend([".size feed, .-feed", ".globl fields", ".type fields,@function", "fields:"])
    program.extend(row["variant"] for row, _ in field_templates)
    program.append(".size fields, .-fields")
    source = directory / "verify.s"
    source.write_text("\n".join(program) + "\n")
    obj = directory / "verify.o"
    subprocess.run([str(compiler), "-cc1as", "-triple", "mxc-metax-macahca", "-target-cpu", cpu,
                    "-filetype", "obj", "-o", str(obj), str(source)], check=True)
    functions = text_symbols(obj.read_bytes(), prefix="")
    if functions["feed"] != code:
        first = next(i for i, (a, b) in enumerate(zip(functions["feed"], code)) if a != b)
        raise ValueError(f"Native byte at 0x{first:x} differs from reassembly")
    for i, (row, word) in enumerate(field_templates):
        encoded = functions["fields"][8 * i:8 * i + 8]
        if word[:2] != encoded[:2] or ((word[3] ^ encoded[3]) & 4) or ((word[7] ^ encoded[7]) & 128):
            raise ValueError(f"Native global load opcode or route differs at {row['pc']}")
    return {"complete_instruction_matches": sum("asm" in r for r in rows),
            "global_load_field_matches": len(field_templates), "function_bytes": len(code),
            "scope": "Only listed complete instructions are decoded. For global loads the opcode and the BSM/return bits "
                     "match assembly with the same opcode, BSM path and return flag. "
                     "Other native descriptor/predicate bits and unlisted instructions remain opaque."}


def inspect(symbol, code, cpu, compiler, directory):
    rows = [row for pc in range(0, len(code), 8) if (row := decode(code[pc:pc + 8], pc))]
    verified = assemble(rows, code, cpu, compiler, directory)
    loop, = [r for r in rows if "target" in r and r["target"] < r["pc"]]
    sections = {"entry": (0, loop["target"]), "loop": (loop["target"], loop["pc"] + 8),
                "drain_and_epilogue": (loop["pc"] + 8, len(code))}
    phases = {}
    for name, (start, end) in sections.items():
        subset = [r for r in rows if start <= r["pc"] < end]
        mma = [r for r in subset if r["op"] == "mma_16x16x16bf16"]
        phases[name] = dict(pc_range=[start, end], op_counts=dict(Counter(r["op"] for r in subset)),
                            accumulators=dict(Counter(r["destination"] for r in mma)))
    return dict(symbol=symbol, sha256=hashlib.sha256(code).hexdigest(), verified=verified,
                phases=phases, instructions=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("bundles", nargs="+", type=Path)
    parser.add_argument("--compiler", type=Path, default=Path("/opt/maca/mxgpu_llvm/bin/mxcc"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    captured = json.load(gzip.open(args.trace))
    symbols = {c["profiles"]["native"]["invocations"][0][0]["name"] for c in captured["cases"]}
    rows = []
    with TemporaryDirectory(dir=Path.cwd()) as tmp:
        for bundle in args.bundles:
            target, code = bundle_functions(bundle, symbols)
            if set(code) != symbols:
                raise ValueError(f"Missing captured symbols in {bundle}")
            rows.append(dict(bundle=bundle.name, target=target, kernels=[
                inspect(name, data, target.split("--")[-1], args.compiler, Path(tmp))
                for name, data in sorted(code.items())]))
    with gzip.open(args.output, "wt") as f:
        json.dump(dict(compiler_version=subprocess.check_output([str(args.compiler), "--version"], text=True),
                       bundles=rows), f, separators=(",", ":"))
