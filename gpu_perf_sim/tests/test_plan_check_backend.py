"""CPU-only checks for the validation backend. Never execute a device binary."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from gpu_perf_sim.validation.plan_check import backend


def test_shared_limits_and_kernel_block_limit_are_independent():
    limits = {"max_threads_per_block": 1024, "max_shared_bytes_per_block": 65536}
    meta = {"threads": 256, "max_block_size": 256, "static_shared_bytes": 8192, "dynamic_shared_bytes": 57344}
    assert backend._reasons(meta, limits) == []
    assert "combined" in backend._reasons(dict(meta, dynamic_shared_bytes=57345), limits)[0]
    assert "static" in backend._reasons(dict(meta, static_shared_bytes=65537), limits)[0]
    assert "dynamic" in backend._reasons(dict(meta, dynamic_shared_bytes=65537), limits)[0]
    assert "threads" in backend._reasons(dict(meta, threads=512), limits)[0]


def test_rejects_incomplete_and_ineligible_records(tmp_path, monkeypatch):
    monkeypatch.setattr(backend.subprocess, "run", lambda *a, **k: pytest.fail("unexpected launch"))
    with pytest.raises(ValueError, match="ELF"):
        backend._device_elf(b"not a binary", "xcore1000")
    with pytest.raises(ValueError, match="grid"):
        backend.compile_kernel("", tmp_path, grid=(0, 1, 1), threads=128, shared_bytes=0, output_bytes=4)
    with pytest.raises(ValueError, match="rings"):
        backend.run_kernel(tmp_path, b"a", b"b", device=0, rings=0)
    record = tmp_path / "compile.json"
    record.write_text(json.dumps({"runnable": False, "reasons": ["oversized"]}))
    with pytest.raises(ValueError, match="oversized"):
        backend.run_kernel(tmp_path, b"a", b"b", device=0, rings=1)
    record.write_text(json.dumps({"runnable": True, "reasons": [], "output_bytes": 64 * 1024**2}))
    with pytest.raises(ValueError, match="512 MiB"):
        backend.run_kernel(tmp_path, b"a", b"b", device=0, rings=8)


def test_linked_elf_resources_and_balanced_timing_protocol(tmp_path, monkeypatch):
    """Compile without a GPU. Replace only the run subprocess with a recording fake."""
    if not backend.DEFAULT_MXCC_PATH.exists():
        pytest.skip("offline integration requires the MACA toolkit")
    pytest.importorskip("msgpack")
    source = """
    extern "C" __global__ __launch_bounds__(128)
    void plan_kernel(const void* A, const void* B, void* Out) {
        __shared__ float local[128];
        extern __shared__ float other[];
        int i = threadIdx.x;
        local[i] = static_cast<const float*>(A)[i];
        other[i] = static_cast<const float*>(B)[i];
        __syncthreads();
        static_cast<float*>(Out)[i] = local[127-i] + other[127-i];
    }
    """
    meta = backend.compile_kernel(source, tmp_path, grid=(1, 1, 1), threads=128,
                                  shared_bytes=512, output_bytes=512)
    assert meta == json.loads((tmp_path / "compile.json").read_text())
    assert meta["source_sha256"] == hashlib.sha256(source.encode()).hexdigest()
    executable = (tmp_path / "plan").read_bytes()
    assert meta["host_sha256"] == hashlib.sha256(executable).hexdigest()
    assert meta["device_sha256"] == hashlib.sha256((tmp_path / "device.elf").read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="expected one"):
        backend._device_elf(executable, "other")
    assert meta["mt_regs"] > 0 and meta["st_regs"] > 0
    assert meta["max_block_size"] == 128 and meta["private_bytes"] == 0
    assert meta["static_shared_bytes"] == 512 and meta["dynamic_shared_bytes"] == 512
    assert meta["runnable"] and meta["reasons"] == []
    assert meta["isa"]["source"] == "separate_cc1_assembly"
    assert meta["isa"]["instruction_counts"]["barrier"] >= 1

    def record_only(args, *, cwd, capture_output):
        device, rings, repeats, batch = map(int, args[1:])
        assert device == 1 and repeats == 3
        assert 16 <= batch <= 32 and batch % rings == 0
        work = Path(cwd)
        assert (work / "a.bin").read_bytes() == b"a" * 512
        assert (work / "b.bin").read_bytes() == b"b" * 512
        (work / "out.bin").write_bytes(b"c" * 512)
        (work / "timing.json").write_text(json.dumps({
            "samples_us": [3.5, 1.0, 2.25], "threads": 128, "grid": [1, 1, 1],
            "dynamic_shared_bytes": 512,
        }))
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(backend.subprocess, "run", record_only)
    for rings in range(1, 33):
        out, report = backend.run_kernel(tmp_path, b"a" * 512, b"b" * 512, device=1, rings=rings, repeats=3)
        assert out == b"c" * 512 and report["median_us"] == 2.25
        assert report["cache_protocol"] == ("reuse" if rings == 1 else "rotate_all")
        assert report["allocated_bytes"] == rings * 3 * 512
    (tmp_path / "plan").write_bytes(b"changed after compilation")
    with pytest.raises(ValueError, match="changed compilation artifact"):
        backend.run_kernel(tmp_path, b"a", b"b", device=0, rings=1)


def test_harness_pilot_preflight_and_warmup_bounds_on_cpu(tmp_path):
    """Drive the common C++ timing loop with deterministic CPU events only."""
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    fake_runtime = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#define GPU_CHECK(expr) ((void)0)
struct mcDeviceProp_t {};
constexpr size_t output_bytes=1, cap=512*1024*1024;
namespace gpu_probe {
int launches=0;
void set_device(int) {}
enum class MemcpyKind { HostToDevice, DeviceToHost };
void* malloc(size_t n) { return std::malloc(n); }
void free(void* p) { std::free(p); }
void memcpy(void* d, const void* s, size_t n, MemcpyKind) { std::memcpy(d,s,n); }
void memset(void* d, int value, size_t n) { std::memset(d,value,n); }
void device_synchronize() {}
struct Stream { explicit Stream(bool) {} };
struct Event {
    int count=0;
    void record(Stream&) { count=launches; }
    void synchronize() {}
    static double elapsed_us(Event first, Event last) {
        // Model an initially slow kernel ramping up after the pilot batch.
        double rate = first.count==0 ? 40 : 20;
        if (std::getenv("SHORT")) rate=1;
        return rate*(last.count-first.count);
    }
};
}
"""
    harness = backend._HARNESS.substitute(
        setup="", dispatch="        ++gpu_probe::launches;", evidence="",
    )
    (tmp_path / "timing.cpp").write_text(fake_runtime + harness)
    (tmp_path / "a.bin").write_bytes(b"a")
    (tmp_path / "b.bin").write_bytes(b"b")
    subprocess.run([compiler, "timing.cpp", "-o", "timing"], cwd=tmp_path, check=True)
    for repeats, short in ((1, False), (3, False), (3, True)):
        env = dict(os.environ)
        env.pop("SHORT", None)
        if short:
            env["SHORT"] = "1"
        subprocess.run([str(tmp_path / "timing"), "0", "3", str(repeats), "18"],
                       cwd=tmp_path, env=env, check=True)
        timing = json.loads((tmp_path / "timing.json").read_text())
        assert timing["warmup_launches"] % 18 == 0
        assert timing["samples_us"] == [1 if short else 20] * repeats
        if repeats == 1:
            assert timing["warmup_launches"] == 18 and timing["warmup_us"] == 720
        elif short:
            assert timing["warmup_launches"] == timing["warmup_us"] == 256 * 18
        else:
            assert 60000 <= timing["warmup_us"] < 60000 + 20 * 18
