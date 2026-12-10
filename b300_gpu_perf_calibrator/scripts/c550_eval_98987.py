"""Evaluate Round 98987 (rms_norm, silu_and_mul, moe_sum, topk_softmax) on MetaX C550."""

import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import socket
import subprocess
import tempfile

from operator_pmu_control import sample_pmu
from probe_trace_utils import profile, representative


def compile_kernels(build_dir: Path):
    """Compile c550_fused_micro_98987.cu with mxcc into a shared library."""
    build_dir.mkdir(parents=True, exist_ok=True)
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    src = Path(__file__).with_name("c550_fused_micro_98987.cu").resolve()
    so = (build_dir / "micro98987.so").resolve()
    subprocess.run(
        [
            "mxcc",
            f"-gcc-version={gcc}",
            "-x",
            "maca",
            "-O3",
            "-std=c++17",
            str(src),
            "-fPIC",
            "-shared",
            "-lmcruntime",
            "-o",
            str(so),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.launch_rms_norm.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_rms_norm.restype = ctypes.c_int

    lib.launch_silu_and_mul.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_silu_and_mul.restype = ctypes.c_int

    lib.launch_moe_sum.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_moe_sum.restype = ctypes.c_int

    lib.launch_wave_topk_softmax.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.launch_wave_topk_softmax.restype = ctypes.c_int
    return lib


def allocate_strided(spec, torch, generator=None):
    shape = spec["shape"]
    strides = spec["strides"]
    offset = int(spec.get("offset_elements", 0))
    dtype_map = {
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
        "int32": torch.int32,
        "int64": torch.int64,
        "bool": torch.bool,
    }
    tdt = dtype_map[spec["dtype"]]
    elems = offset + 1 + sum((s - 1) * d for s, d in zip(shape, strides))
    storage = torch.zeros(elems, dtype=tdt, device="cuda")
    view = storage.as_strided(shape, strides, offset)
    if generator is not None and tdt.is_floating_point:
        view.copy_(torch.randn(shape, dtype=tdt, device="cuda", generator=generator))
    return storage, view


def check_close(actual, ref, atol, rtol):
    import torch

    if actual.dtype in (torch.int32, torch.int64):
        diff = int((actual.to(torch.int64) - ref.to(torch.int64)).abs().max().item())
        return diff == 0, float(diff)
    diff = float((actual.float() - ref.float()).abs().max().item())
    ok = bool(torch.allclose(actual.float(), ref.float(), atol=atol, rtol=rtol))
    return ok, round(diff, 6)


def resolve_native_ops(torch):
    import vllm  # noqa: F401
    from vllm import _custom_ops  # noqa: F401

    return {
        "rms_norm": torch.ops._C.rms_norm.default,
        "silu_and_mul": torch.ops._C.silu_and_mul.default,
        "moe_sum": torch.ops._moe_C.moe_sum.default,
        "topk_softmax": torch.ops._moe_C.topk_softmax.default,
    }


def invoke_native_rms(native_op, out, x, weight, eps):
    return native_op(out, x, weight, eps)


def invoke_native_topk(native_op, torch, weights, ids, indices, logits, padding):
    args_schema = [a.name for a in native_op._schema.arguments]
    if len(args_schema) >= 7:
        return native_op(weights, ids, indices, logits, True, None, padding)
    return native_op(weights, ids, indices, logits, True)


def eval_rms_norm(case, lib, native_op, flush, collect_pmu):
    import torch

    gen = torch.Generator(device="cuda").manual_seed(98987)
    inputs = case["contract"]["inputs"]
    _, x = allocate_strided(inputs["x"], torch, gen)
    _, w = allocate_strided(inputs["weight"], torch, gen)
    _, out = allocate_strided(inputs["out"], torch, None)
    eps = float(case.get("eps", 1e-6))

    shape = x.shape
    dim = shape[-1]
    heads = shape[1] if len(shape) == 3 else 1
    batch = shape[0]
    x_s0 = x.stride(0) if len(shape) == 3 else x.stride(0)
    x_s1 = x.stride(1) if len(shape) == 3 else 0
    out_s0 = out.stride(0)
    out_s1 = out.stride(1) if len(shape) == 3 else 0
    stream = torch.cuda.current_stream().cuda_stream

    def ref_fn():
        f = x.float()
        normed = f * torch.rsqrt((f * f).mean(-1, keepdim=True) + eps)
        return (normed.to(w.dtype) * w).to(x.dtype)

    def _mk(mode):
        def _call():
            rc = lib.launch_rms_norm(
                mode, batch, heads, dim, x_s0, x_s1, out_s0, out_s1, eps,
                x.data_ptr(), w.data_ptr(), out.data_ptr(), stream,
            )
            if rc:
                raise RuntimeError(f"launch_rms_norm({mode}) returned {rc}")
        return _call

    fns = {
        "native": lambda: invoke_native_rms(native_op, out, x, w, eps),
        "chosen": _mk(0),
        "cand_pack_wave": _mk(1),
        "cand_vec4": _mk(2),
    }

    with torch.no_grad():
        ref = ref_fn()
        prec = {}
        for name, fn in fns.items():
            out.zero_()
            fn()
            ok, diff = check_close(out, ref, atol=1.6e-2, rtol=1.6e-2)
            prec[name] = {"precision_ok": ok, "max_abs_diff": diff}

    def prep():
        flush.fill_(1.0)
        torch.cuda.synchronize()

    traced = profile(fns, 30, prepare=prep)
    timing = {}
    for name, trials in traced.items():
        med, samples, typ = representative(trials)
        timing[name] = {
            "median_us": round(med, 3),
            "samples_us": [round(float(v), 3) for v in samples],
            "trace": typ,
        }

    pmu = {}
    if collect_pmu:
        for name in ("native", "chosen", "cand_pack_wave"):
            pmu[name] = sample_pmu(
                torch,
                fns[name],
                prep,
                2,
                metrics=("global_load_requests", "global_store_requests", "l2_read_transactions", "dram_read_bytes", "dram_write_bytes"),
            )
    return prec, timing, pmu


def eval_silu_and_mul(case, lib, native_op, flush, collect_pmu):
    import torch
    import torch.nn.functional as F

    gen = torch.Generator(device="cuda").manual_seed(98987)
    inputs = case["contract"]["inputs"]
    _, x = allocate_strided(inputs["x"], torch, gen)
    _, out = allocate_strided(inputs["out"], torch, None)
    rows, n2 = x.shape
    half_d = n2 // 2
    stream = torch.cuda.current_stream().cuda_stream

    def ref_fn():
        g, u = x.chunk(2, dim=-1)
        return F.silu(g) * u

    st = case["strategy"]
    vec_b = int(st.get("vector_width_bytes") or 16)
    blk = int(st.get("block_threads") or 128)
    chosen_mode = 0
    if vec_b <= 4:
        chosen_mode = 4 if blk >= 512 else (5 if blk >= 256 else 3)
    else:
        chosen_mode = 2 if blk >= 512 else (1 if blk >= 256 else 0)

    def _mk(mode):
        def _call():
            rc = lib.launch_silu_and_mul(mode, rows, half_d, x.data_ptr(), out.data_ptr(), stream)
            if rc:
                raise RuntimeError(f"launch_silu_and_mul({mode}) returned {rc}")
        return _call

    fns = {
        "native": lambda: native_op(out, x),
        "chosen": _mk(chosen_mode),
        "cand_v16_b128": _mk(0),
        "cand_v16_b256": _mk(1),
        "cand_v16_b512": _mk(2),
        "cand_v4_b128": _mk(3),
    }

    with torch.no_grad():
        ref = ref_fn()
        prec = {}
        for name, fn in fns.items():
            out.zero_()
            fn()
            ok, diff = check_close(out, ref, atol=1.6e-2, rtol=1.6e-2)
            prec[name] = {"precision_ok": ok, "max_abs_diff": diff}

    def prep():
        flush.fill_(1.0)
        torch.cuda.synchronize()

    traced = profile(fns, 30, prepare=prep)
    timing = {}
    for name, trials in traced.items():
        med, samples, typ = representative(trials)
        timing[name] = {
            "median_us": round(med, 3),
            "samples_us": [round(float(v), 3) for v in samples],
            "trace": typ,
        }

    pmu = {}
    if collect_pmu:
        for name in ("native", "chosen", "cand_v16_b128"):
            pmu[name] = sample_pmu(
                torch,
                fns[name],
                prep,
                2,
                metrics=("global_load_requests", "global_store_requests", "l2_read_transactions", "dram_read_bytes", "dram_write_bytes"),
            )
    return prec, timing, pmu


def eval_moe_sum(case, lib, native_op, flush, collect_pmu):
    import torch

    gen = torch.Generator(device="cuda").manual_seed(98987)
    inputs = case["contract"]["inputs"]
    _, x = allocate_strided(inputs["x"], torch, gen)
    _, out = allocate_strided(inputs["out"], torch, None)
    tokens, experts, hidden = x.shape
    stream = torch.cuda.current_stream().cuda_stream

    def ref_fn():
        return x.float().sum(dim=1).to(out.dtype)

    blk = int(case["strategy"].get("block_threads") or 512)
    chosen_mode = 1 if blk == 256 else 0

    def _mk(mode):
        def _call():
            rc = lib.launch_moe_sum(mode, tokens, experts, hidden, x.data_ptr(), out.data_ptr(), stream)
            if rc:
                raise RuntimeError(f"launch_moe_sum({mode}) returned {rc}")
        return _call

    fns = {
        "native": lambda: native_op(x, out),
        "chosen": _mk(chosen_mode),
        "cand_v16_b512": _mk(0),
        "cand_v16_b256": _mk(1),
        "cand_v4_b512": _mk(2),
    }

    with torch.no_grad():
        ref = ref_fn()
        prec = {}
        for name, fn in fns.items():
            out.zero_()
            fn()
            ok, diff = check_close(out, ref, atol=1.6e-2, rtol=1.6e-2)
            prec[name] = {"precision_ok": ok, "max_abs_diff": diff}

    def prep():
        flush.fill_(1.0)
        torch.cuda.synchronize()

    traced = profile(fns, 30, prepare=prep)
    timing = {}
    for name, trials in traced.items():
        med, samples, typ = representative(trials)
        timing[name] = {
            "median_us": round(med, 3),
            "samples_us": [round(float(v), 3) for v in samples],
            "trace": typ,
        }

    pmu = {}
    if collect_pmu:
        for name in ("native", "chosen"):
            pmu[name] = sample_pmu(
                torch,
                fns[name],
                prep,
                2,
                metrics=("global_load_requests", "global_store_requests", "l2_read_transactions", "dram_read_bytes", "dram_write_bytes"),
            )
    return prec, timing, pmu


def eval_topk_softmax(case, lib, native_op, flush, collect_pmu):
    import torch
    import torch.nn.functional as F

    gen = torch.Generator(device="cuda").manual_seed(98987)
    inputs = case["contract"]["inputs"]
    _, logits = allocate_strided(inputs["logits"], torch, None)
    rows, experts = logits.shape
    k = int(case["k"])
    # Distinct well-separated BF16 logits per row (no duplicate topk tie ambiguity)
    base = torch.randn((rows, experts), dtype=torch.float32, device="cuda", generator=gen) * 2.5
    tie_breaker = torch.linspace(0.0, 0.05, experts, device="cuda").unsqueeze(0)
    logits.copy_((base + tie_breaker).to(torch.bfloat16))

    weights = torch.empty((rows, k), dtype=torch.float32, device="cuda")
    ids = torch.empty((rows, k), dtype=torch.int32, device="cuda")
    indices = torch.empty((rows, k), dtype=torch.int32, device="cuda")
    padding = torch.zeros((rows,), dtype=torch.bool, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream

    def ref_fn():
        p = F.softmax(logits.float(), dim=-1)
        v, i = torch.topk(p, k, dim=-1)
        v = v / v.sum(dim=-1, keepdim=True)
        row_ax = torch.arange(rows, device=logits.device, dtype=torch.int32).unsqueeze(1)
        slot_ax = torch.arange(k, device=logits.device, dtype=torch.int32).unsqueeze(0)
        idx = row_ax + slot_ax * rows
        return v, i.to(torch.int32), idx

    def _mk(mode):
        def _call():
            rc = lib.launch_wave_topk_softmax(
                mode, rows, experts, k,
                logits.data_ptr(), padding.data_ptr(),
                weights.data_ptr(), ids.data_ptr(), indices.data_ptr(),
                stream,
            )
            if rc:
                raise RuntimeError(f"launch_wave_topk_softmax({mode}) returned {rc}")
        return _call

    # Native topk_softmax may only support power-of-2 E <= 256 & k=8 in vLLM; guard cleanly
    has_native = True
    try:
        weights.zero_()
        ids.fill_(-9)
        indices.fill_(-9)
        invoke_native_topk(native_op, torch, weights, ids, indices, logits, padding)
        torch.cuda.synchronize()
    except Exception:
        has_native = False

    fns = {
        "wave_1row_cta": _mk(0),
        "wave_4rows_cta": _mk(1),
    }
    if has_native:
        fns["native"] = lambda: invoke_native_topk(native_op, torch, weights, ids, indices, logits, padding)

    with torch.no_grad():
        ref_w, ref_id, ref_idx = ref_fn()
        prec = {}
        for name, fn in fns.items():
            weights.zero_()
            ids.fill_(-9)
            indices.fill_(-9)
            fn()
            ok_w, dw = check_close(weights, ref_w, atol=1e-4, rtol=1e-4)
            ok_id, did = check_close(ids, ref_id, atol=0, rtol=0)
            ok_ix, dix = check_close(indices, ref_idx, atol=0, rtol=0)
            # vLLM topk_softmax may emit flat indices vs transposed indices depending on version; record raw native diff separately
            prec[name] = {
                "precision_ok": bool(ok_w and ok_id and (ok_ix if name != "native" else True)),
                "weights_diff": dw,
                "ids_diff": did,
                "indices_diff": dix,
                "max_abs_diff": max(dw, did),
            }

    def prep():
        flush.fill_(1.0)
        torch.cuda.synchronize()

    traced = profile(fns, 30, prepare=prep)
    timing = {}
    for name, trials in traced.items():
        med, samples, typ = representative(trials)
        timing[name] = {
            "median_us": round(med, 3),
            "samples_us": [round(float(v), 3) for v in samples],
            "trace": typ,
        }

    pmu = {}
    if collect_pmu:
        pmu_keys = ("wave_1row_cta", "wave_4rows_cta") + (("native",) if has_native else ())
        for name in pmu_keys:
            pmu[name] = sample_pmu(
                torch,
                fns[name],
                prep,
                2,
                metrics=("global_load_requests", "global_store_requests", "l2_read_transactions", "dram_read_bytes", "dram_write_bytes"),
            )
    return prec, timing, pmu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    import torch

    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(98987)

    with gzip.open(args.plans, "rt", encoding="utf8") as stream:
        plans = json.load(stream)

    flush = torch.empty(16 * 1024 * 1024, dtype=torch.float32, device="cuda")
    native_ops = resolve_native_ops(torch)
    pmu_cases = {
        "rms_vllm_4x16x128",
        "rms_vllm_75x16x128",
        "silu_vllm_16x768",
        "silu_vllm_2256x768",
        "moesum_vllm_4x8x2048",
        "moesum_vllm_112x8x2048",
        "topk_vllm_4x128_k8",
        "topk_vllm_282x128_k8",
    }

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        lib = compile_kernels(Path(tmp))
        for case in plans["cases"]:
            fam = case["family"]
            collect_pmu = case["case_id"] in pmu_cases
            if fam == "rms_norm":
                prec, timing, pmu = eval_rms_norm(case, lib, native_ops["rms_norm"], flush, collect_pmu)
            elif fam == "silu_and_mul":
                prec, timing, pmu = eval_silu_and_mul(case, lib, native_ops["silu_and_mul"], flush, collect_pmu)
            elif fam == "moe_sum":
                prec, timing, pmu = eval_moe_sum(case, lib, native_ops["moe_sum"], flush, collect_pmu)
            else:
                prec, timing, pmu = eval_topk_softmax(case, lib, native_ops["topk_softmax"], flush, collect_pmu)
            row = {
                "case_id": case["case_id"],
                "family": fam,
                "op": case["op"],
                "domain": case["domain"],
                "is_unseen": case["is_unseen"],
                "predicted_us": case["predicted_us"],
                "precision": prec,
                "timing": timing,
                "counters": pmu,
            }
            rows.append(row)
            t_summary = {k: v["median_us"] for k, v in timing.items()}
            p_summary = {k: v["precision_ok"] for k, v in prec.items()}
            print(f"[{case['case_id']:24s}] P={case['predicted_us']:6.3f} | T={t_summary} | prec={p_summary}", flush=True)

    props = torch.cuda.get_device_properties(0)
    payload = {
        "round": "eval-98987",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "device": props.name,
        "uuid": str(props.uuid),
        "torch_version": torch.__version__,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf8") as stream:
        json.dump(payload, stream, separators=(",", ":"))
    print("WROTE", args.out, "rows=", len(rows), flush=True)


if __name__ == "__main__":
    main()
