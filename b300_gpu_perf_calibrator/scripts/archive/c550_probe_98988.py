"""Run Round 98988 shuffle microprobe, sub-wave topk_softmax, and warm-L2 check on C550."""

import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import socket
import subprocess
import tempfile

from c550_eval_98987 import allocate_strided, check_close, invoke_native_rms, invoke_native_topk, resolve_native_ops
from operator_pmu_control import sample_pmu
from probe_trace_utils import profile, representative


def compile_probe_lib(build_dir: Path):
    build_dir.mkdir(parents=True, exist_ok=True)
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    src_probe = Path(__file__).with_name("c550_probe_shfl_subwave_98988.cu").resolve()
    src_micro = Path(__file__).with_name("c550_fused_micro_98987.cu").resolve()
    so = (build_dir / "probe98988.so").resolve()
    subprocess.run(
        [
            "mxcc",
            f"-gcc-version={gcc}",
            "-x",
            "maca",
            "-O3",
            "-std=c++17",
            str(src_probe),
            str(src_micro),
            "-fPIC",
            "-shared",
            "-lmcruntime",
            "-o",
            str(so),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.launch_shfl_probe.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p]
    lib.launch_shfl_probe.restype = ctypes.c_int

    lib.launch_subwave_topk_softmax.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.launch_subwave_topk_softmax.restype = ctypes.c_int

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
    return lib


def run_shfl_microprobe(lib):
    import torch

    out = torch.empty((64,), dtype=torch.float32, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    labels = [
        "shfl_plain_d1_x256",
        "shfl_plain_d2_x256",
        "shfl_plain_d4_x256",
        "shfl_plain_d8_x256",
        "shfl_plain_d16_x256",
        "shfl_plain_d32_x256",
        "shfl_sync_d1_x256",
        "shfl_sync_d2_x256",
        "shfl_sync_d4_x256",
        "shfl_sync_d8_x256",
        "shfl_sync_d16_x256",
        "shfl_sync_d32_x256",
        "bfly_g64_6hops_x64",
        "bfly_g32_5hops_x64",
        "bfly_g16_4hops_x64",
        "empty_baseline",
    ]
    fns = {}
    for mode, label in enumerate(labels):
        def _mk(m=mode):
            def _call():
                rc = lib.launch_shfl_probe(m, 1.0001, out.data_ptr(), stream)
                if rc:
                    raise RuntimeError(f"launch_shfl_probe({m})={rc}")
            return _call
        fns[label] = _mk()

    traced = profile(fns, 30, prepare=None)
    medians = {k: round(representative(traced[k])[0], 3) for k in labels}
    base = medians["empty_baseline"]
    print("=== PART 1: SHFL PROBE ===")
    derived = {}
    for label in labels:
        t = medians[label]
        if label.startswith("shfl_"):
            hop_ns = (t - base) * 1000.0 / 256.0
            derived[label] = {"median_us": t, "ns_per_hop": round(hop_ns, 2), "ticks_at_1371": round(hop_ns * 1.371, 1)}
        elif label.startswith("bfly_"):
            hops = 6 if "g64" in label else (5 if "g32" in label else 4)
            pass_ns = (t - base) * 1000.0 / 64.0
            derived[label] = {"median_us": t, "ns_per_pass": round(pass_ns, 2), "ns_per_hop": round(pass_ns / hops, 2)}
        else:
            derived[label] = {"median_us": t}
        print(f"  {label:22s}: {derived[label]}")
    return derived


def run_topk_subwave(plans, lib, native_op, flush):
    import torch
    import torch.nn.functional as F

    # Build a pool of >400 strictly distinct BF16 values
    pool = torch.linspace(-6.0, 6.0, 2048, dtype=torch.bfloat16, device="cuda").unique()
    stream = torch.cuda.current_stream().cuda_stream
    gen = torch.Generator(device="cuda").manual_seed(98988)
    results = []

    def prep():
        flush.fill_(1.0)
        torch.cuda.synchronize()

    print("=== PART 2: TOPK SUBWAVE & UNIQUE LOGITS ===")
    for case in plans["cases"]:
        if case["family"] != "topk_softmax":
            continue
        rows = int(case["rows"])
        experts = int(case["experts"])
        k = int(case["k"])
        logits = torch.empty((rows, experts), dtype=torch.bfloat16, device="cuda")
        for r in range(rows):
            perm = torch.randperm(pool.numel(), device="cuda", generator=gen)[:experts]
            logits[r].copy_(pool[perm])
            assert logits[r].unique().numel() == experts

        weights = torch.empty((rows, k), dtype=torch.float32, device="cuda")
        ids = torch.empty((rows, k), dtype=torch.int32, device="cuda")
        indices = torch.empty((rows, k), dtype=torch.int32, device="cuda")
        padding = torch.zeros((rows,), dtype=torch.bool, device="cuda")

        def ref_fn():
            p = F.softmax(logits.float(), dim=-1)
            v, i = torch.topk(p, k, dim=-1)
            v = v / v.sum(dim=-1, keepdim=True)
            row_ax = torch.arange(rows, device=logits.device, dtype=torch.int32).unsqueeze(1)
            slot_ax = torch.arange(k, device=logits.device, dtype=torch.int32).unsqueeze(0)
            idx = row_ax + slot_ax * rows
            return v, i.to(torch.int32), idx

        def _mk(sg, wpc):
            def _call():
                rc = lib.launch_subwave_topk_softmax(
                    sg, wpc, rows, experts, k,
                    logits.data_ptr(), padding.data_ptr(),
                    weights.data_ptr(), ids.data_ptr(), indices.data_ptr(),
                    stream,
                )
                if rc:
                    raise RuntimeError(f"subwave({sg},{wpc}) rc={rc}")
            return _call

        fns = {
            "native": lambda: invoke_native_topk(native_op, torch, weights, ids, indices, logits, padding),
            "wave_g64_plain": _mk(64, 1),
        }
        if experts <= 128:
            fns["subwave_g16_1w"] = _mk(16, 1)
        if k <= 32:
            fns["subwave_g32_1w"] = _mk(32, 1)
            fns["subwave_g32_4w"] = _mk(32, 4)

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
                prec[name] = {
                    "precision_ok": bool(ok_w and ok_id and (ok_ix if name != "native" else True)),
                    "weights_diff": dw,
                    "ids_diff": did,
                    "indices_diff": dix,
                }

        traced = profile(fns, 30, prepare=prep)
        timing = {name: round(representative(traced[name])[0], 3) for name in fns}
        pmu = {}
        if case["case_id"] in ("topk_vllm_4x128_k8", "topk_vllm_282x128_k8"):
            for name in ("native", "subwave_g16_1w", "subwave_g32_1w", "subwave_g32_4w"):
                pmu[name] = sample_pmu(
                    torch,
                    fns[name],
                    prep,
                    2,
                    metrics=("global_load_requests", "global_store_requests", "l2_read_transactions", "dram_read_bytes", "dram_write_bytes"),
                )
        results.append({"case_id": case["case_id"], "precision": prec, "timing": timing, "counters": pmu})
        print(f"  {case['case_id']:24s}: T={timing} | ok={ {k2: v['precision_ok'] for k2, v in prec.items()} }", flush=True)
    return results


def run_warm_decode_check(plans, lib, native_ops):
    import torch

    stream = torch.cuda.current_stream().cuda_stream
    gen = torch.Generator(device="cuda").manual_seed(98988)
    targets = {
        "rms_vllm_4x2x128",
        "rms_vllm_4x16x128",
        "rms_vllm_75x16x128",
        "silu_vllm_8x768",
        "silu_vllm_16x768",
        "moesum_vllm_4x8x2048",
    }
    by_id = {c["case_id"]: c for c in plans["cases"]}
    results = []
    print("=== PART 3: WARM-L2 DECODE TIMINGS (prepare=None) ===")
    for cid in targets:
        case = by_id[cid]
        fam = case["family"]
        inputs = case["contract"]["inputs"]
        if fam == "rms_norm":
            _, x = allocate_strided(inputs["x"], torch, gen)
            _, w = allocate_strided(inputs["weight"], torch, gen)
            _, out = allocate_strided(inputs["out"], torch, None)
            eps = float(case.get("eps", 1e-6))
            b, h, d = x.shape
            fns = {
                "native": lambda: invoke_native_rms(native_ops["rms_norm"], out, x, w, eps),
                "chosen": lambda: lib.launch_rms_norm(0, b, h, d, x.stride(0), x.stride(1), out.stride(0), out.stride(1), eps, x.data_ptr(), w.data_ptr(), out.data_ptr(), stream),
                "cand_pack_wave": lambda: lib.launch_rms_norm(1, b, h, d, x.stride(0), x.stride(1), out.stride(0), out.stride(1), eps, x.data_ptr(), w.data_ptr(), out.data_ptr(), stream),
                "cand_vec4": lambda: lib.launch_rms_norm(2, b, h, d, x.stride(0), x.stride(1), out.stride(0), out.stride(1), eps, x.data_ptr(), w.data_ptr(), out.data_ptr(), stream),
            }
        elif fam == "silu_and_mul":
            _, x = allocate_strided(inputs["x"], torch, gen)
            _, out = allocate_strided(inputs["out"], torch, None)
            r, n2 = x.shape
            fns = {
                "native": lambda: native_ops["silu_and_mul"](out, x),
                "cand_v4_b512": lambda: lib.launch_silu_and_mul(4, r, n2 // 2, x.data_ptr(), out.data_ptr(), stream),
                "cand_v16_b128": lambda: lib.launch_silu_and_mul(0, r, n2 // 2, x.data_ptr(), out.data_ptr(), stream),
            }
        else:
            _, x = allocate_strided(inputs["x"], torch, gen)
            _, out = allocate_strided(inputs["out"], torch, None)
            t, e, h = x.shape
            fns = {
                "native": lambda: native_ops["moe_sum"](x, out),
                "cand_v16_b512": lambda: lib.launch_moe_sum(0, t, e, h, x.data_ptr(), out.data_ptr(), stream),
                "cand_v4_b512": lambda: lib.launch_moe_sum(2, t, e, h, x.data_ptr(), out.data_ptr(), stream),
            }
        traced = profile(fns, 30, prepare=None)
        timing = {k: round(representative(traced[k])[0], 3) for k in fns}
        results.append({"case_id": cid, "predicted_us": case["predicted_us"], "warm_timing": timing})
        print(f"  {cid:22s}: P={case['predicted_us']:6.3f} | warm={timing}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    import torch

    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(98988)

    with gzip.open(args.plans, "rt", encoding="utf8") as stream:
        plans = json.load(stream)

    flush = torch.empty(16 * 1024 * 1024, dtype=torch.float32, device="cuda")
    native_ops = resolve_native_ops(torch)
    with tempfile.TemporaryDirectory() as tmp:
        lib = compile_probe_lib(Path(tmp))
        shfl = run_shfl_microprobe(lib)
        topk = run_topk_subwave(plans, lib, native_ops["topk_softmax"], flush)
        warm = run_warm_decode_check(plans, lib, native_ops)

    props = torch.cuda.get_device_properties(0)
    payload = {
        "round": "probe-98988",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "device": props.name,
        "uuid": str(props.uuid),
        "torch_version": torch.__version__,
        "shfl_probe": shfl,
        "topk_subwave": topk,
        "warm_decode": warm,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf8") as stream:
        json.dump(payload, stream, separators=(",", ":"))
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()
