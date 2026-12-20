"""Offline MACA resource check and explicit, opt-in hardware measurement.

The trusted validation kernel must expose the three-pointer plan_kernel ABI.
Compiling never launches a device program. The linked executable's device ELF
is authoritative; a separate assembly compilation is diagnostic only.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import statistics
from string import Template
import struct
import subprocess
import tempfile

from gpu_perf_sim.hw_probe.extensions.introspection.maca_asm_parser import (
    DEFAULT_MXCC_PATH, compile_xcore1000_assembly, get_mxcc_version, parse_xcore1000_asm,
)

_SRC = Path(__file__).resolve().parents[3]
_PROFILE = _SRC.parent / "profiles/metax/c550_hw_profile_v1_3.json"
_MAX_BYTES = 512 * 1024**2
_ADAPTER = _SRC / "gpu_perf_sim/hw_probe/adapters/maca.hpp"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _section(data: bytes, name: bytes) -> bytes:
    """Read a named ELF64 little-endian section, rejecting truncated evidence."""
    if not data.startswith(b"\x7fELF\x02\x01") or len(data) < 64:
        raise ValueError("expected a little-endian ELF64 file")
    table = struct.unpack_from("<Q", data, 40)[0]
    stride, count, strings = struct.unpack_from("<HHH", data, 58)
    if stride < 64 or table + stride * count > len(data) or strings >= count:
        raise ValueError("invalid ELF section table")

    def contents(index):
        offset, length = struct.unpack_from("<QQ", data, table + stride * index + 24)
        if offset + length > len(data):
            raise ValueError("truncated ELF section")
        return data[offset:offset + length]

    names = contents(strings)
    for i in range(count):
        offset = struct.unpack_from("<I", data, table + stride * i)[0]
        if names.startswith(name + b"\0", offset):
            return contents(i)
    raise ValueError(f"missing ELF section {name!r}")


def _device_elf(binary: bytes, architecture: str) -> bytes:
    return _bundle_device_elf(_section(binary, b".mc_fatbin"), architecture)


def _bundle_device_elf(fat: bytes, architecture: str) -> bytes:
    """Extract exactly one target image from a native or mcTriton bundle."""
    if not fat.startswith(b"__CLANG_OFFLOAD_BUNDLE__") or len(fat) < 32:
        raise ValueError("invalid MACA offload bundle")
    cursor = 32
    matches = []
    for _ in range(struct.unpack_from("<Q", fat, 24)[0]):
        if cursor + 24 > len(fat):
            raise ValueError("truncated MACA bundle entry")
        start, length, size = struct.unpack_from("<QQQ", fat, cursor)
        cursor += 24
        if cursor + size > len(fat) or start + length > len(fat):
            raise ValueError("invalid MACA bundle bounds")
        if fat[cursor:cursor + size].endswith(b"--" + architecture.encode("ascii")):
            matches.append(fat[start:start + length])
        cursor += size
    if len(matches) != 1:
        raise ValueError(f"expected one {architecture} image, got {len(matches)}")
    return matches[0]


def _resources(device_elf: bytes, entry: str = "plan_kernel") -> dict:
    try:
        import msgpack
    except ImportError as exc:
        raise RuntimeError("MACA ELF inspection requires the optional msgpack package") from exc

    notes = _section(device_elf, b".note")
    cursor = 0
    rows = []
    while cursor + 12 <= len(notes):
        name_len, desc_len, kind = struct.unpack_from("<III", notes, cursor)
        cursor += 12
        name = notes[cursor:cursor + name_len].rstrip(b"\0")
        cursor += (name_len + 3) & ~3
        if cursor + desc_len > len(notes):
            raise ValueError("truncated device ELF note")
        if kind == 48 and name == b"MetaX":
            desc = msgpack.unpackb(notes[cursor:cursor + desc_len], raw=False)
            rows.extend(r for r in desc["macahca.kernels"] if r[".name"] == entry)
        cursor += (desc_len + 3) & ~3
    if len(rows) != 1:
        raise ValueError(f"expected one {entry} in device metadata, got {len(rows)}")
    keys = {
        "mt_regs": ".mtreg_count", "st_regs": ".streg_count",
        "static_shared_bytes": ".share_memory_size", "private_bytes": ".private_memory_size",
        "max_block_size": ".max_block_size",
    }
    fields = {k: rows[0][v] for k, v in keys.items()}
    if any(type(v) is not int or v < 0 for v in fields.values()):
        raise ValueError("invalid kernel metadata")
    return fields


def _reasons(meta: dict, limits: dict) -> list[str]:
    reasons = []
    if meta["threads"] > min(meta["max_block_size"], limits["max_threads_per_block"]):
        reasons.append("threads exceed kernel or device block limit")
    static, dynamic = meta["static_shared_bytes"], meta["dynamic_shared_bytes"]
    maximum = limits["max_shared_bytes_per_block"]
    if static > maximum:
        reasons.append("static shared memory exceeds device block limit")
    if dynamic > maximum:
        reasons.append("dynamic shared memory exceeds device block limit")
    if static + dynamic > maximum:
        reasons.append("combined static + dynamic shared memory exceeds device block limit")
    return reasons


def _check(value: int, lo: int, hi: int, name: str) -> None:
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")


def _build_executable(directory: Path, source: str, wrapper: str, *, link_flags: tuple[str, ...] = ()) -> dict:
    """Compile the linked host runner without invoking the device runtime."""
    (directory / "kernel.cuh").write_bytes(source.encode())
    (directory / "host.cu").write_bytes(wrapper.encode())
    command = [
        str(DEFAULT_MXCC_PATH), "-gcc-version=11", "-x", "maca", "-std=c++17", "-O3",
        "-resource-usage", "-I/opt/maca/include", f"-I{_SRC}", "host.cu",
        "-L/opt/maca/lib", "-Wl,-rpath,/opt/maca/lib", "-lmcruntime", *link_flags, "-o", "plan",
    ]
    result = subprocess.run(command, cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (directory / "compile.log").write_bytes(result.stdout)
    if result.returncode:
        raise RuntimeError(f"mxcc failed ({result.returncode}): {result.stdout[-3000:].decode(errors='replace')}")
    executable = (directory / "plan").read_bytes()
    return {
        "source_sha256": _sha(source.encode()), "wrapper_sha256": _sha(wrapper.encode()),
        "adapter_sha256": _sha(_ADAPTER.read_bytes()),
        "host_sha256": _sha(executable),
        "compiler": get_mxcc_version(), "compile_command": command,
    }


def compile_kernel(source: str, directory: Path, *, grid: tuple[int, int, int],
                   threads: int, shared_bytes: int, output_bytes: int, emit_isa: bool = True) -> dict:
    """Compile a trusted kernel to a fresh directory and persist the evidence."""
    if len(grid) != 3:
        raise ValueError("grid must have three dimensions")
    for d in grid:
        _check(d, 1, 2**31 - 1, "grid dimension")
    _check(threads, 1, 2**31 - 1, "threads")
    _check(shared_bytes, 0, 2**31 - 1, "shared_bytes")
    _check(output_bytes, 1, _MAX_BYTES, "output_bytes")
    directory = Path(directory).resolve()
    directory.mkdir(exist_ok=True, parents=True)
    if any(directory.iterdir()):
        raise ValueError("compile directory must be empty")
    profile = _PROFILE.read_bytes()
    hw = json.loads(profile)
    architecture = hw["target"]["architecture"]
    limits = {key: hw["core"][key]["value"] for key in ("max_threads_per_block", "max_shared_bytes_per_block")}
    wrapper = (
        '#include "gpu_perf_sim/hw_probe/adapters/maca.hpp"\n'
        '#include "kernel.cuh"\n'
        f"constexpr unsigned gx={grid[0]}, gy={grid[1]}, gz={grid[2]}, threads={threads};\n"
        f"constexpr size_t dynamic_bytes={shared_bytes}, output_bytes={output_bytes}, cap={_MAX_BYTES};\n"
        + _HARNESS.substitute(_KERNEL_HOOKS)
    )
    host_meta = _build_executable(directory, source, wrapper)
    executable = (directory / "plan").read_bytes()
    device = _device_elf(executable, architecture)
    (directory / "device.elf").write_bytes(device)
    meta = {
        **_resources(device),
        **host_meta, "device_sha256": _sha(device),
        "architecture": architecture, "profile_sha256": _sha(profile), "limits": limits,
        "grid": list(grid), "threads": threads, "dynamic_shared_bytes": shared_bytes,
        "output_bytes": output_bytes, "entry": "plan_kernel",
    }
    meta["reasons"] = _reasons(meta, limits)
    meta["runnable"] = not meta["reasons"]
    if emit_isa:
        try:
            path = compile_xcore1000_assembly(directory / "host.cu", directory / "device.s", include_dirs=[_SRC])
            meta["isa"] = {
                "source": "separate_cc1_assembly", "sha256": _sha(path.read_bytes()),
                **parse_xcore1000_asm(path.read_text())["plan_kernel"],
            }
        except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as exc:
            meta["isa_error"] = str(exc)
    (directory / "compile.json").write_text(json.dumps(meta, indent=2))
    return meta


def run_kernel(directory: Path, a: bytes, b: bytes, *, device: int,
               rings: int, repeats: int = 9) -> tuple[bytes, dict]:
    """Run on a visible logical device. repeats=1 is a brief numerical preflight."""
    return _run(directory, a, b, device=device, rings=rings, repeats=repeats, entry="plan_kernel")


def _run(directory: Path, a: bytes, b: bytes, *, device: int, rings: int, repeats: int,
         entry: str) -> tuple[bytes, dict]:
    _check(device, 0, 2**31 - 1, "device")
    _check(rings, 1, 32, "rings")
    _check(repeats, 1, 31, "repeats")
    directory = Path(directory).resolve()
    meta = json.loads((directory / "compile.json").read_text())
    if not meta["runnable"] or meta["reasons"]:
        raise ValueError(f"kernel rejected: {meta['reasons']}")
    total = rings * (len(a) + len(b) + meta["output_bytes"])
    if not a or not b or total > _MAX_BYTES:
        raise ValueError("empty input or ring allocation exceeds 512 MiB")
    if meta["entry"] != entry:
        raise ValueError("wrong measurement entry")
    artifacts = [("plan", "host"), ("kernel.cuh", "source"), ("host.cu", "wrapper")]
    if entry == "plan_kernel":
        artifacts.append(("device.elf", "device"))
    elif (len(a), len(b)) != (meta["a_bytes"], meta["b_bytes"]):
        raise ValueError("input length does not match the compiled matrix dimensions")
    for name, key in artifacts:
        if _sha((directory / name).read_bytes()) != meta[key + "_sha256"]:
            raise ValueError(f"changed compilation artifact: {name}")

    batch = math.ceil(16 / rings) * rings
    args = [str(device), str(rings), str(repeats), str(batch)]
    with tempfile.TemporaryDirectory(dir=directory) as folder:
        work = Path(folder)
        (work / "a.bin").write_bytes(a)
        (work / "b.bin").write_bytes(b)
        proc = subprocess.run([str(directory / "plan"), *args], capture_output=True, cwd=work)
        if proc.returncode:
            raise RuntimeError(f"MACA run failed ({proc.returncode}): {proc.stderr.decode(errors='replace')}")
        output = (work / "out.bin").read_bytes()
        report = json.loads((work / "timing.json").read_text())
    if len(output) != meta["output_bytes"] or len(report["samples_us"]) != repeats:
        raise ValueError("incomplete output or timing distribution")
    if any(not math.isfinite(v) or v <= 0 for v in report["samples_us"]):
        raise ValueError("invalid event timing")
    fields = ("grid", "threads", "dynamic_shared_bytes") if entry == "plan_kernel" else ("m", "n", "k", "nt")
    for k in fields:
        if report[k] != meta[k]:
            raise ValueError(f"launch configuration mismatch: {k}")
    report.update(
        entry=entry, device=device, visible_devices=os.environ.get("MACA_VISIBLE_DEVICES"),
        rings=rings, batch=batch, repeats=repeats, allocated_bytes=total,
        cache_protocol="reuse" if rings == 1 else "rotate_all",
        timing_scope="stream_amortized", median_us=statistics.median(report["samples_us"]),
        host_sha256=meta["host_sha256"], device_sha256=meta["device_sha256"],
        a_sha256=_sha(a), b_sha256=_sha(b), output_sha256=_sha(output),
    )
    return output, report


_HARNESS = Template(r"""
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <vector>
#include <stdexcept>

namespace {
std::vector<char> read_input(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto n = file.tellg();
    if (n <= 0 || size_t(n) > cap) throw std::runtime_error("invalid input size");
    std::vector<char> data(static_cast<size_t>(n));
    file.seekg(0);
    if (!file.read(data.data(), n)) throw std::runtime_error("short input");
    return data;
}
}

int main(int argc, char** argv) try {
    if (argc != 5) throw std::runtime_error("expected device, rings, repeats and batch");
    const int device = std::stoi(argv[1]), rings = std::stoi(argv[2]);
    const int repeats = std::stoi(argv[3]), batch = std::stoi(argv[4]);
    if (device < 0 || rings < 1 || rings > 32 || repeats < 1 || repeats > 31
        || batch < rings || batch > 32 || batch % rings != 0)
        throw std::runtime_error("invalid timing configuration");
    const auto a = read_input("a.bin"), b = read_input("b.bin");
    if ((a.size() + b.size() + output_bytes) * rings > cap)
        throw std::runtime_error("allocation limit exceeded");

    gpu_probe::set_device(device);
    mcDeviceProp_t prop{};
    GPU_CHECK(mcGetDeviceProperties(&prop, device));
    char pci[64]{};
    GPU_CHECK(mcDeviceGetPCIBusId(pci, sizeof(pci), device));
    gpu_probe::Stream stream(true);
$setup

    struct Buffers { void* a; void* b; void* out; };
    std::vector<Buffers> slots(rings);
    for (auto& s : slots) {
        s.a = gpu_probe::malloc(a.size());
        s.b = gpu_probe::malloc(b.size());
        s.out = gpu_probe::malloc(output_bytes);
        gpu_probe::memcpy(s.a, a.data(), a.size(), gpu_probe::MemcpyKind::HostToDevice);
        gpu_probe::memcpy(s.b, b.data(), b.size(), gpu_probe::MemcpyKind::HostToDevice);
        gpu_probe::memset(s.out, 0xff, output_bytes);
    }
    gpu_probe::device_synchronize();
    gpu_probe::Event start, stop;
    auto launch = [&](int i) {
        const auto& s = slots[i % rings];
$dispatch
    };
    auto timed_batches = [&](int count) {
        start.record(stream);
        for (int i = 0; i < count * batch; ++i) launch(i);
        stop.record(stream);
        stop.synchronize();
        const double us = gpu_probe::Event::elapsed_us(start, stop);
        if (!std::isfinite(us) || us <= 0.0) throw std::runtime_error("invalid event interval");
        return us;
    };
    // Warm up only with this invocation. Re-estimate after bounded chunks
    // in case device frequency changes following the first pilot batch.
    constexpr double target_us = 60000.0;
    constexpr int max_batches = 256;
    int warm_batches = 1;
    double warmup_us = timed_batches(1);
    double batch_us = warmup_us;
    while (repeats > 1 && warm_batches < max_batches && warmup_us < target_us) {
        const int limit = std::min(8, max_batches - warm_batches);
        const int count = int(std::min(double(limit), std::ceil((target_us - warmup_us) / batch_us)));
        const double elapsed = timed_batches(count);
        warm_batches += count;
        warmup_us += elapsed;
        batch_us = elapsed / count;
    }

    std::ofstream log("timing.json");
    log << std::setprecision(15)
        << "{\"pci_bus_id\":\"" << pci << '"'
$evidence
        << ",\"warmup_us\":" << warmup_us
        << ",\"warmup_launches\":" << warm_batches * batch
        << ",\"samples_us\":[";
    for (int sample = 0; sample < repeats; ++sample) {
        if (sample) log << ",";
        log << timed_batches(1) / batch;
    }
    log << "]}";
    std::vector<char> output(output_bytes);
    gpu_probe::memcpy(output.data(), slots.front().out, output_bytes, gpu_probe::MemcpyKind::DeviceToHost);
    for (auto& s : slots) {
        gpu_probe::free(s.a);
        gpu_probe::free(s.b);
        gpu_probe::free(s.out);
    }
    std::ofstream out("out.bin", std::ios::binary);
    out.write(output.data(), output.size());
    if (!log.flush() || !out.flush()) throw std::runtime_error("recording output failed");
    return 0;
} catch (const std::exception& err) {
    std::fprintf(stderr, "%s\n", err.what());
    return 1;
}
""")


_KERNEL_HOOKS = {
    "setup": r"""    const auto attrs = gpu_probe::get_kernel_attributes(plan_kernel);
    if (gx > prop.maxGridSize[0] || gy > prop.maxGridSize[1] || gz > prop.maxGridSize[2]
        || threads > prop.maxThreadsDim[0] || threads > prop.maxThreadsPerBlock
        || threads > attrs.max_threads_per_block
        || attrs.shared_bytes + dynamic_bytes > prop.sharedMemPerBlock)
        throw std::runtime_error("requested launch exceeds runtime limits");
    const int occupancy = gpu_probe::occupancy_max_active_blocks(plan_kernel, threads, dynamic_bytes);
    if (occupancy < 1) throw std::runtime_error("kernel cannot reside on this device");""",
    "dispatch": r"""        plan_kernel<<<dim3(gx, gy, gz), dim3(threads), dynamic_bytes, stream.raw()>>>(s.a, s.b, s.out);
        GPU_CHECK(mcGetLastError());""",
    "evidence": r"""        << ",\"grid\":[" << gx << "," << gy << "," << gz << "]"
        << ",\"threads\":" << threads << ",\"dynamic_shared_bytes\":" << dynamic_bytes
        << ",\"runtime_static_shared_bytes\":" << attrs.shared_bytes
        << ",\"runtime_regs\":" << attrs.num_regs << ",\"runtime_local_bytes\":" << attrs.local_bytes
        << ",\"active_blocks_per_cu\":" << occupancy""",
}
