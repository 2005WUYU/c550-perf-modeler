"""Match vendor-emitted, reassembled function bytes against the executed device ELF."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import tarfile
from tempfile import TemporaryDirectory


def text_symbols(blob, *, prefix="_Z"):
    table, = struct.unpack_from("<Q", blob, 40)
    size, count, names = struct.unpack_from("<3H", blob, 58)
    sections = [struct.unpack_from("<IIQQQQIIQQ", blob, table+i*size) for i in range(count)]
    def section_bytes(header):
        return blob[header[4]:header[4]+header[5]]
    def label(strings, offset):
        return strings[offset:strings.index(0, offset)].decode()
    section_names = section_bytes(sections[names])
    result = {}
    for header in sections:
        if header[1] != 2:  # SHT_SYMTAB
            continue
        names = section_bytes(sections[header[6]])
        for p in range(header[4], header[4]+header[5], header[9]):
            name, _, _, index, addr, length = struct.unpack_from("<IBBHQQ", blob, p)
            if not length or index >= count:
                continue
            fn = label(names, name)
            sh = sections[index]
            if label(section_names, sh[0]).startswith(".text") and fn.startswith(prefix):
                offset = sh[4] + addr - sh[3]
                result[fn] = blob[offset:offset+length]
    return result


def bundled_library(blob):
    signature = b"__CLANG_OFFLOAD_BUNDLE__"
    start = blob.index(signature)
    p = start+len(signature)
    images, = struct.unpack_from("<Q", blob, p)
    p += 8
    for _ in range(images):
        offset, length, name_len = struct.unpack_from("<QQQ", blob, p)
        p += 24
        target = blob[p:p+name_len].decode()
        p += name_len
        device = blob[start+offset:start+offset+length]
        if target.startswith("maca-") and device.startswith(b"\x7fELF"):
            return target, device
    raise ValueError("No MACA device ELF in this library")


def match(source, library, workspace, driver_processes=None):
    gcc_major = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    flags = ["mxcc", f"-gcc-version={gcc_major}", "-O3", "-x", "maca", "-std=c++17", "-I", str(source.parent),
             "-shared", "-fPIC", str(source), "-lmcruntime", "-o", str(workspace/"dry-run.so")]
    dry = subprocess.run(flags+["-###"], capture_output=True, text=True)
    assembly = workspace/"device.s"
    # The MACA 3.7 driver exits 1 on -###. Its exported cc1 recipe was
    # verified by C550_probe/c550_supplement_probes/extract_isa.py.
    if driver_processes:
        invocations=json.loads(driver_processes.read_text())
        command=next(args.copy() for args in invocations if "-cc1" in args and "-emit-obj" in args
                     and args[args.index("-triple")+1]=="mxc-metax-macahca")
        command[command.index("-emit-obj")]="-S"
        command[command.index("-o")+1]=str(assembly)
        command[-1]=str(source)
    else:
        recipe = json.loads(Path(__file__).with_name("c550_mxcc_37_assembly.json").read_text())
        command = [arg.format(source=str(source), assembly=str(assembly), gcc_major=gcc_major) for arg in recipe]
    subprocess.run(command, check=True)
    cpu = command[command.index("-target-cpu")+1]
    obj = workspace/"reassembled.o"
    subprocess.run([command[0], "-cc1as", "-triple", "mxc-metax-macahca", "-target-cpu", cpu,
                    "-filetype", "obj", "-o", str(obj), str(assembly)], check=True)
    if driver_processes:
        # References to device globals (for example a padded zero vector) are
        # relocated by the device linker. Compare both functions after this step.
        link=next(args.copy() for args in invocations if Path(args[0]).name=="lld"
                  and "elf64_metaxgpu" in args and args[-1].endswith(".o"))
        linked=workspace/"device-linked.out"
        link[-1]=str(obj)
        link[link.index("-o")+1]=str(linked)
        subprocess.run(link,check=True)
        obj=linked
    original = library.read_bytes()
    triple, device = bundled_library(original)
    expected = text_symbols(device)
    actual = text_symbols(obj.read_bytes())
    target_text = assembly.read_text()
    rows = {}
    for symbol, code in expected.items():
        label = re.search(r"^" + re.escape(symbol) + r":.*$", target_text, re.M)
        if not label or symbol not in actual:
            continue
        text = target_text[label.end():]
        end = re.search(r"^\s*\.size\s+" + re.escape(symbol) + r"\b|^\.Lfunc_end\d+:", text, re.M)
        body = text[:end.start()] if end else text
        ops = re.findall(r"^\s*([a-z][a-z0-9_]+)\s+[^;\n]+", body, re.M)
        rows[symbol] = dict(matching_bytes=code == actual[symbol], symbol_bytes=len(code),
                            executable_sha256=hashlib.sha256(code).hexdigest(),
                            reassembled_sha256=hashlib.sha256(actual[symbol]).hexdigest(),
                            mnemonics=dict(Counter(ops)), assembly=body)
    return dict(library_sha256=hashlib.sha256(original).hexdigest(), target=triple, cpu=cpu,
                elf_machine=struct.unpack_from("<H",device,18)[0], device_sha256=hashlib.sha256(device).hexdigest(),
                method="Vendor cc1 emits the assembly from the driver's own arguments. cc1as reassembles it. "
                       "Each function is associated with executed instructions only if its entire .text range matches.",
                compiler_command=command, driver_dry_run=dict(returncode=dry.returncode,
                         stdout=dry.stdout,stderr=dry.stderr), functions=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, help="Historical diverse tile compiler bundle")
    p.add_argument("--source", type=Path)
    p.add_argument("--library", type=Path)
    p.add_argument("--driver-processes", type=Path, help="actual compiler subprocess argv recorded while building this source")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with TemporaryDirectory(dir=Path.cwd()) as folder:
        workspace = Path(folder)
        if args.archive:
            with tarfile.open(args.archive) as tar:
                for member in ("scripts/operator_diverse_tiles.cu", "diverse-tiles.so", "diverse_bindings.inc"):
                    (workspace/Path(member).name).write_bytes(tar.extractfile(member).read())
            source = workspace/"operator_diverse_tiles.cu"
            library = workspace/"diverse-tiles.so"
        else:
            source, library = args.source.resolve(), args.library.resolve()
        result = match(source, library, workspace, args.driver_processes)
    with gzip.open(args.output,"wt") as dest:
        json.dump(result,dest,separators=(",",":"))
    print(sum(row["matching_bytes"] for row in result["functions"].values()), "/", len(result["functions"]),
          "function byte ranges match")
