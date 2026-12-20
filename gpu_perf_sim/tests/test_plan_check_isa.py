"""Offline ISA verification never launches the compiled executable."""
from __future__ import annotations

import hashlib
import json

import pytest

from gpu_perf_sim.validation.plan_check import backend, verify_isa


def test_only_bounded_terminal_padding_after_four_fill_words_is_eligible():
    word = (0x2320).to_bytes(8, "little")
    prefix = b"x" * 128 + word * 4
    raw = prefix + word * 12
    rebuilt = prefix + bytes(96)
    assert verify_isa._padding_length(raw, rebuilt) == 96
    assert verify_isa._padding_length(raw, raw) == 0
    assert verify_isa._padding_length(raw, rebuilt[:-8]) == 0
    assert verify_isa._padding_length(raw, rebuilt[:-1] + b"\x01") == 0
    assert verify_isa._padding_length(raw, b"z" + rebuilt[1:]) == 0
    assert verify_isa._padding_length(b"x" * 160 + word * 12, b"x" * 160 + bytes(96)) == 0
    assert verify_isa._padding_length(word * 64, word * 32 + bytes(256)) == 0


def test_verify_detects_changed_instruction_even_with_updated_assembly_hash(tmp_path):
    if not backend.DEFAULT_MXCC_PATH.exists():
        pytest.skip("offline integration requires the MACA toolkit")
    pytest.importorskip("msgpack")
    source = """
    extern "C" __global__ __launch_bounds__(128)
    void plan_kernel(const void* A, const void* B, void* Out) {
        int i = threadIdx.x;
        static_cast<unsigned*>(Out)[i] = static_cast<const unsigned*>(A)[i] ^ 0x123u;
    }
    """
    meta = backend.compile_kernel(source, tmp_path, grid=(1, 1, 1), threads=128,
                                  shared_bytes=0, output_bytes=512)
    files = {f.name: f.read_bytes() for f in tmp_path.iterdir()}
    good = verify_isa.verify(tmp_path)
    assert files == {f.name: f.read_bytes() for f in tmp_path.iterdir()}
    assert good["verified"] and good["source_verified"]
    assert good["note_identical"] and good["recompiled_note_identical"]
    assert good["recompiled_assembly_sha256"] == meta["isa"]["sha256"]
    assert good["recompiled_text_sha256"] == good["text_sha256"]
    assert good["differing_bytes"] == 0
    if good["match"] == "exact_except_trailing_alignment":
        assert 0 < good["alignment_bytes"] < 256
        assert good["text_sha256"] != good["raw_assembled_text_sha256"]
        assert good["text_sha256"] == good["zero_aligned_assembled_text_sha256"]
    else:
        assert good["match"] == "exact" and good["text_sha256"] == good["raw_assembled_text_sha256"]

    changed = files["device.s"].replace(b"0x123,", b"0x321,", 1)
    assert changed != files["device.s"]
    (tmp_path / "device.s").write_bytes(changed)
    with pytest.raises(ValueError, match="device.s"):
        verify_isa.verify(tmp_path)
    meta["isa"]["sha256"] = hashlib.sha256(changed).hexdigest()
    (tmp_path / "compile.json").write_text(json.dumps(meta))
    bad = verify_isa.verify(tmp_path)
    assert not bad["verified"] and not bad["source_verified"]
    assert bad["match"] == "mismatch" and bad["differing_bytes"] > 0
    assert bad["first_differing_offsets"][0] < bad["text_bytes"] - bad["alignment_bytes"]
    assert not bad["recompiled_assembly_identical"] and bad["recompiled_text_identical"]

    changed_device = files["device.elf"] + b"\x00"
    (tmp_path / "device.elf").write_bytes(changed_device)
    meta["device_sha256"] = hashlib.sha256(changed_device).hexdigest()
    (tmp_path / "compile.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="embedded device ELF mismatch"):
        verify_isa.verify(tmp_path)
