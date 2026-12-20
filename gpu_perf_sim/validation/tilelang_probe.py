"""Two explicit offline checks. See TILELANG.md for scope and commands."""
import argparse
import hashlib
import importlib.metadata as packages
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def inspect_tilelang():
    """Inspect package files without importing TVM or selecting a device."""
    dist = packages.distribution("tilelang")
    root = Path(dist.locate_file("tilelang"))
    lib = root / "lib/libtilelang.so"
    binary = lib.read_bytes()
    symbols = sorted(set(s.decode() for s in re.findall(rb"target\.build\.tilelang[a-z_0-9]+", binary)))
    sources = {p: (root / p).is_file() for p in ("maca/backend.py", "maca/codegen.py", "contrib/mxcc.py")}
    found = "target.build.tilelang_maca_without_compile" in symbols and all(sources.values())
    return {
        "scope": "tilelang_static_inspection", "version": dist.version,
        "library_sha256": hashlib.sha256(binary).hexdigest(),
        "codegen_strings": symbols, "files": sources,
        "status": "present_unverified" if found else "missing_metax_components",
    }


def compile_pair(width, show_ir):
    """Compile two independent fusion controls, without a kernel launch."""
    import cuda.tile as ct
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from gpu_perf_sim.validation.plan_check.backend import _bundle_device_elf, _resources

    @triton.jit
    def reduce_row(X, Y, N: tl.constexpr, BLOCK: tl.constexpr, BEFORE: tl.constexpr):
        row = ct.bid(0)
        cols = tl.arange(0, BLOCK)
        x = tl.load(X + row * N + cols, mask=cols < N, other=0.0)
        y = tl.abs(x)
        if BEFORE:
            z = ct.sum(-y, axis=0)
        else:
            z = -ct.sum(y, axis=0)
        tl.store(Y + row, z)

    target = GPUTarget("maca", 80, 64)
    result = {
        "scope": "offline_compilation_only", "backend": "maca-tile helpers + mcTriton",
        "versions": {p: packages.version(p) for p in ("maca-tile", "triton")},
        "architecture": "xcore1000", "width": width, "placements": {},
    }
    for placement in ("before", "after"):
        args = {"N": width, "BLOCK": 1 << (width - 1).bit_length(), "BEFORE": placement == "before"}
        signature = dict(X="*fp32", Y="*fp32", **dict.fromkeys(args, "constexpr"))
        src = ASTSource(fn=reduce_row, signature=signature, constexprs=args)
        kernel = triton.compile(src, target=target, options={"num_warps": 4})
        device = _bundle_device_elf(kernel.asm["mcfatbin"], result["architecture"])
        ir = kernel.asm["ttir"]
        ops = re.findall(r'\b(?:tt\.load|math\.absf|arith\.subf|tt\.reduce|tt\.store)\b(?!\.)', ir)
        middle = ["arith.subf", "tt.reduce"]
        if placement == "after":
            middle.reverse()
        if ops != ["tt.load", "math.absf", *middle, "tt.store"]:
            raise ValueError(f"unexpected TTIR for {placement}: {ops}")
        result["placements"][placement] = {
            **_resources(device, entry=kernel.metadata.name), "dynamic_shared_bytes": kernel.metadata.shared,
            "waves": kernel.metadata.num_warps, "wave_width": kernel.metadata.warp_size,
            "device_sha256": hashlib.sha256(device).hexdigest(),
            "ttir_sha256": hashlib.sha256(ir.encode()).hexdigest(), "operations": ops,
            **({"ttir": ir} if show_ir else {}),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["tilelang", "mctile"])
    parser.add_argument("--width", type=int, default=515)
    parser.add_argument("--show-ir", action="store_true")
    args = parser.parse_args()
    if args.backend == "tilelang":
        print(json.dumps(inspect_tilelang(), indent=2))
        return
    if not 1 < args.width <= 4096:
        parser.error("this offline probe accepts widths 2 through 4096")
    # All compiler imports, cached artifacts and native temporary files live
    # in a separate process. Give the compiler an explicit target and no devices.
    with tempfile.TemporaryDirectory(prefix="mctile_check_") as tmp:
        env = dict(os.environ, HOME=tmp, TMPDIR=tmp, XDG_CACHE_HOME=tmp,
                   MACA_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="", TRITON_HOME=tmp,
                   TRITON_CACHE_DIR=tmp + "/cache", TRITON_DUMP_DIR=tmp + "/dump",
                   TRITON_OVERRIDE_DIR=tmp + "/override", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                        "_compile", str(args.width), str(int(args.show_ir))],
                       env=env, cwd=tmp, check=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_compile"]:
        print(json.dumps(compile_pair(int(sys.argv[2]), bool(int(sys.argv[3]))), indent=2))
    else:
        main()
