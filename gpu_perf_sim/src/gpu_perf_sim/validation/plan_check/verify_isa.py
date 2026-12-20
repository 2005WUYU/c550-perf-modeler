"""Compare trusted MACA validation artifacts with the linked device image offline.

`verified` reports a reassembly check on .text and .note. `source_verified`
reports a separate check on two builds of the same source with -S and
-emit-obj. The latter can succeed when a mnemonic has multiple encodings.
Neither test launches the executable or proves a schedule's performance.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import tempfile

from gpu_perf_sim.hw_probe.extensions.introspection.maca_asm_parser import (
    DEFAULT_MXCC_PATH, XCORE1000_CC1_FLAGS,
)
from .backend import _ADAPTER, _SRC, _device_elf, _section, _sha


_FINAL_ALIGN = re.compile(
    rb"(?m)(^\s*\.end_macahca_kernel\s+\.text\s+\.fill 4, 8, 0x2320\s+)"
    rb"\.p2align 8(?=\s+\.Lfunc_end\d+:\s+\.size\s+plan_kernel,)"
)


def _assemble(source: bytes, work: Path) -> bytes:
    (work / "check.s").write_bytes(source)
    subprocess.run([
        str(DEFAULT_MXCC_PATH), "-cc1as", "-triple", "mxc-metax-macahca", "-target-cpu",
        "xcore1000", "-filetype", "obj", "-o", "check.o", "check.s",
    ], check=True, capture_output=True, timeout=30, cwd=work)
    return (work / "check.o").read_bytes()


def _padding_length(raw: bytes, rebuilt: bytes) -> int:
    """Allow only trailing alignment after the four explicit 8-byte words."""
    if len(raw) != len(rebuilt) or raw == rebuilt or len(raw) % 256:
        return 0
    start = next(i for i, (a, b) in enumerate(zip(raw, rebuilt)) if a != b)
    count = len(raw) - start
    word = (0x2320).to_bytes(8, "little")
    if (start < 32 or count >= 256 or rebuilt[start:] != bytes(count)
            or raw[start:] != word * (count // 8) or raw[start - 32:start] != word * 4):
        return 0
    return count


def _reassembly(device: bytes, assembly: bytes, work: Path) -> dict:
    text, note = _section(device, b".text"), _section(device, b".note")
    if not text or not note:
        raise ValueError("empty device section")
    obj = _assemble(assembly, work)
    raw = rebuilt = _section(obj, b".text")
    note_ok = _section(obj, b".note") == note
    padding = 0
    match = "exact" if raw == text else "mismatch"
    if raw != text:
        # The assembler pads with 0x2320 words, while the device compiler
        # zero-fills to 256 bytes. Derive the length from the assembly alone.
        adjusted, count = _FINAL_ALIGN.subn(
            rb"\g<1>.zero ((256 - ((. - plan_kernel) % 256)) % 256)", assembly,
        )
        if count == 1:
            obj = _assemble(adjusted, work)
            rebuilt = _section(obj, b".text")
            note_ok = note_ok and _section(obj, b".note") == note
            padding = _padding_length(raw, rebuilt)
            if padding and rebuilt == text:
                match = "exact_except_trailing_alignment"
    offsets = [i for i, (a, b) in enumerate(zip(rebuilt, text)) if a != b]
    return {
        "text_bytes": len(text), "text_sha256": _sha(text),
        "raw_assembled_text_sha256": _sha(raw),
        "zero_aligned_assembled_text_sha256": _sha(rebuilt), "alignment_bytes": padding,
        "differing_bytes": len(offsets) + abs(len(rebuilt) - len(text)),
        "first_differing_offsets": offsets[:8],
        "note_identical": note_ok, "match": match, "verified": note_ok and match != "mismatch",
    }


def _recompile(device: bytes, assembly: bytes, work: Path) -> dict:
    # Identical source files, flags, paths and working directory for both runs.
    # The output mode is the only compiler option that changes.
    def build(mode: str) -> bytes:
        flags = [mode if arg == "-S" else arg for arg in XCORE1000_CC1_FLAGS]
        subprocess.run([
            str(DEFAULT_MXCC_PATH), *flags, f"-I{_SRC}", "-main-file-name", "host.cu",
            "-o", "rebuilt", "-x", "maca", str(work / "host.cu"),
        ], check=True, capture_output=True, timeout=90, cwd=work)
        return (work / "rebuilt").read_bytes()

    saved = build("-S")
    obj = build("-emit-obj")
    text, note = _section(obj, b".text"), _section(obj, b".note")
    asm_ok = saved == assembly
    text_ok = text == _section(device, b".text")
    note_ok = note == _section(device, b".note")
    return {
        "source_verified": asm_ok and text_ok and note_ok,
        "recompiled_assembly_identical": asm_ok, "recompiled_assembly_sha256": _sha(saved),
        "recompiled_text_identical": text_ok, "recompiled_text_sha256": _sha(text),
        "recompiled_note_identical": note_ok, "recompiled_note_sha256": _sha(note),
    }


def verify(directory: Path) -> dict:
    """Read a trusted compile_kernel directory. All compiler writes are temporary."""
    directory = Path(directory)
    meta = json.loads((directory / "compile.json").read_bytes())
    if meta["architecture"] != "xcore1000" or meta["entry"] != "plan_kernel":
        raise ValueError("expected an xcore1000 plan_kernel")
    host = (directory / "plan").read_bytes()
    device = (directory / "device.elf").read_bytes()
    assembly = (directory / "device.s").read_bytes()
    source = (directory / "kernel.cuh").read_bytes()
    wrapper = (directory / "host.cu").read_bytes()
    for name, data in (("host", host), ("device", device), ("source", source),
                       ("wrapper", wrapper), ("adapter", _ADAPTER.read_bytes())):
        if _sha(data) != meta[name + "_sha256"]:
            raise ValueError(f"changed compilation artifact: {name}")
    if _sha(assembly) != meta["isa"]["sha256"]:
        raise ValueError("changed compilation artifact: device.s")
    if _device_elf(host, meta["architecture"]) != device:
        raise ValueError("embedded device ELF mismatch")
    with tempfile.TemporaryDirectory(prefix="plan_isa_") as tmp:
        work = Path(tmp)
        (work / "host.cu").write_bytes(wrapper)
        (work / "kernel.cuh").write_bytes(source)
        return {
            "device_sha256": _sha(device), "assembly_sha256": _sha(assembly),
            **_reassembly(device, assembly, work), **_recompile(device, assembly, work),
        }
