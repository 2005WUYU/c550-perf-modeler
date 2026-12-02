"""Evaluate Round 98994 on MetaX C550: _moe_C::moe_sum (FP32 acc) and remaining aten::fill_.Scalar bool shapes."""

import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import socket
import subprocess
import tempfile

from probe_trace_utils import profile, representative


def _check_close(actual, expected, *, atol=0.0, rtol=0.0):
    import torch

    if actual.dtype == torch.bool:
        diff = int((actual ^ expected).to(torch.int32).sum().item())
        return diff == 0, float(diff)
    diff_t = (actual.float() - expected.float()).abs()
    tol = float(atol) + float(rtol) * expected.float().abs()
    outside = int((diff_t > tol).sum().item())
    return outside == 0, float(diff_t.max().item()) if diff_t.numel() else 0.0


def build_plan(out_path: Path):
    """Build deterministic Round 98994 plan using updated first-principles predictions."""
    root = Path(__file__).resolve().parents[1]
    from perf_modeler.operator_entry import evaluate_source
    from perf_modeler.schemas.profile_schema import HardwareProfile

    prof = HardwareProfile.load_json(str(root / "profiles/c550_operator_profile.json"))
    cases = []

    moe_code = "def f(x, out):\n    return out.copy_(x.float().sum(dim=1).to(out.dtype))"
    moe_specs = [
        (f"moe_sum_vllm_{m}x8x2048", m, 8, 2048, "llm_inference", False)
        for m in (56, 57, 59, 71, 75, 76, 86, 99, 112, 142, 166, 187, 282)
    ] + [
        ("moe_sum_aigc_128x6x4096", 128, 6, 4096, "aigc_dit", True),
        ("moe_sum_recsys_200x4x1024", 200, 4, 1024, "recsys", True),
    ]
    for cid, m, k, d, domain, is_unseen in moe_specs:
        ins = {"x": {"shape": [m, k, d], "dtype": "bf16"}, "out": {"shape": [m, d], "dtype": "bf16"}}
        rep = evaluate_source(moe_code, ins, outputs={"shape": [m, d], "dtype": "bf16"}, profile=prof, include_kernel_spec=False)
        sel = rep["selected"]
        st = sel["strategy"]
        cases.append({
            "case_id": cid,
            "family": "moe_sum",
            "op": "_moe_C::moe_sum",
            "domain": domain,
            "is_unseen": is_unseen,
            "predicted_us": rep["device_body_us"],
            "selected_dag": sel["dag"],
            "selected_strategy": st,
            "mul_dtype": st["mul_dtype"],
            "acc_dtype": st["acc_dtype"],
            "m": m,
            "k": k,
            "d": d,
        })

    fill_code = "def operator(x0):\n    return x0.fill_(True)"
    fill_specs = [
        (f"fill_bool_{n}", n, "llm_inference", False)
        for n in (1, 2, 3, 4, 56, 57, 59, 71, 75, 86, 112, 142, 187, 282)
    ] + [
        ("fill_bool_unseen_512", 512, "aigc_dit", True),
        ("fill_bool_unseen_2048", 2048, "recsys", True),
    ]
    for cid, n, domain, is_unseen in fill_specs:
        ins = {"x0": {"shape": [n], "dtype": "bool"}}
        rep = evaluate_source(fill_code, ins, profile=prof, include_kernel_spec=False)
        sel = rep["selected"]
        st = sel["strategy"]
        cases.append({
            "case_id": cid,
            "family": "fill_bool",
            "op": "aten::fill_.Scalar",
            "domain": domain,
            "is_unseen": is_unseen,
            "predicted_us": rep["device_body_us"],
            "selected_dag": sel["dag"],
            "selected_strategy": st,
            "n": n,
        })

    idx_code = "def operator(x0, x1):\n    return torch.index_select(x0, 0, torch.where(x1 < 0, x1 + x0.shape[0], x1))"
    idx_specs = [
        ("idx_2d_2x2048_m2", 2, 2048, 2, "llm_inference", False),
        ("idx_2d_57x2048_m2", 57, 2048, 2, "llm_inference", False),
        ("idx_2d_71x2048_m2", 71, 2048, 2, "llm_inference", False),
        ("idx_2d_4x2048_m4", 4, 2048, 4, "llm_inference", False),
        ("idx_2d_187x2048_m4", 187, 2048, 4, "llm_inference", False),
        ("idx_2d_282x2048_m4", 282, 2048, 4, "llm_inference", False),
        ("idx_2d_unseen_512x1024_m4", 512, 1024, 4, "aigc_dit", True),
    ]
    for cid, rows_src, cols, rows_out, domain, is_unseen in idx_specs:
        ins = {"x0": {"shape": [rows_src, cols], "dtype": "bf16"}, "x1": {"shape": [rows_out], "dtype": "int64"}}
        rep = evaluate_source(idx_code, ins, profile=prof, include_kernel_spec=False)
        sel = rep["selected"]
        st = sel["strategy"]
        cases.append({
            "case_id": cid,
            "family": "index_2d",
            "op": "aten::index.Tensor",
            "domain": domain,
            "is_unseen": is_unseen,
            "predicted_us": rep["device_body_us"],
            "selected_dag": sel["dag"],
            "selected_strategy": st,
            "rows_src": rows_src,
            "cols": cols,
            "rows_out": rows_out,
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf8") as fh:
        json.dump({"round": "eval-98994-plan", "cases": cases}, fh, separators=(",", ":"))
    print("WROTE", out_path, "cases=", len(cases))


def _compile_lib(work_dir: Path):
    cu = Path(__file__).with_suffix(".cu")
    so = work_dir / "lib_eval_98994.so"
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    subprocess.run(
        [
            "mxcc", f"-gcc-version={gcc}", "-x", "maca", "-O3", "-std=c++17",
            str(cu), "-fPIC", "-shared", "-lmcruntime", "-o", str(so),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    for sym in ("moe_sum_c128_b128_v16", "moe_sum_c256_b128_v16", "moe_sum_c512_b128_v16", "moe_sum_c256_b256_v16"):
        fn = getattr(lib, f"launch_{sym}")
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        fn.restype = None
    for sym in ("fill_bool_b128_v16", "fill_bool_b128_v4", "fill_bool_b128_v1", "fill_bool_b256_v4", "fill_bool_b256_v16"):
        fn = getattr(lib, f"launch_{sym}")
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        fn.restype = None
    lib.launch_index_2d_bf16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.launch_index_2d_bf16.restype = None
    return lib


def _measure(fns, flush, repeats=25):
    import torch

    def prep():
        flush.fill_(1.0)
        torch.cuda.synchronize()

    traced = profile(fns, repeats, prepare=prep)
    out = {}
    for name, runs in traced.items():
        med, samples, typ = representative(runs)
        out[name] = {
            "median_us": round(med, 3),
            "samples_us": [round(float(v), 3) for v in samples],
            "trace": typ,
        }
    return out


def eval_moe_sum(case, lib, native_moe_sum, flush):
    import torch

    m, k, d = int(case["m"]), int(case["k"]), int(case["d"])
    x = (torch.randn((m, k, d), dtype=torch.float32, device="cuda") * 0.25).to(torch.bfloat16)
    out = torch.empty((m, d), dtype=torch.bfloat16, device="cuda")
    ref_fp32_bf16 = x.float().sum(dim=1).to(torch.bfloat16)
    ref_fp64 = x.double().sum(dim=1).float()

    has_native = (native_moe_sum is not None and k == 8)

    def run_native():
        out.zero_()
        if has_native:
            native_moe_sum(x, out)
        else:
            out.copy_(x.float().sum(dim=1).to(torch.bfloat16))
        return out

    fns = {"native": run_native}
    cands = [
        ("cand_c128_b128_v16", lib.launch_moe_sum_c128_b128_v16),
        ("cand_c256_b128_v16", lib.launch_moe_sum_c256_b128_v16),
        ("cand_c512_b128_v16", lib.launch_moe_sum_c512_b128_v16),
        ("cand_c256_b256_v16", lib.launch_moe_sum_c256_b256_v16),
    ]
    for cname, cfn in cands:
        def _mk(f=cfn):
            def _run():
                f(ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(out.data_ptr()), m, k, d)
                return out
            return _run
        fns[cname] = _mk()

    prec = {}
    with torch.no_grad():
        for name, fn in fns.items():
            res = fn()
            ok_bf16, diff_bf16 = _check_close(res, ref_fp32_bf16, atol=2e-2, rtol=2e-2)
            ok_exact_bf16, _ = _check_close(res, ref_fp32_bf16, atol=0.0, rtol=0.0)
            ok_fp64, diff_fp64 = _check_close(res.float(), ref_fp64, atol=2e-2, rtol=2e-2)
            prec[name] = {
                "precision_ok": bool(ok_bf16 and ok_fp64),
                "max_abs_diff": float(diff_bf16),
                "max_abs_diff_vs_fp64": float(diff_fp64),
                "exact_fp32_acc_bf16": bool(ok_exact_bf16),
            }
    return prec, _measure(fns, flush, repeats=25)


def eval_fill_bool(case, lib, flush):
    import torch

    n = int(case["n"])
    buf = torch.empty((n,), dtype=torch.bool, device="cuda")
    ref = torch.ones((n,), dtype=torch.bool, device="cuda")

    def run_native():
        return buf.fill_(True)

    fns = {"native": run_native}
    cands = [
        ("cand_b128_v16", lib.launch_fill_bool_b128_v16),
        ("cand_b128_v4", lib.launch_fill_bool_b128_v4),
        ("cand_b128_v1", lib.launch_fill_bool_b128_v1),
        ("cand_b256_v4", lib.launch_fill_bool_b256_v4),
        ("cand_b256_v16", lib.launch_fill_bool_b256_v16),
    ]
    for cname, cfn in cands:
        def _mk(f=cfn):
            def _run():
                buf.zero_()
                f(ctypes.c_void_p(buf.data_ptr()), n, 1)
                return buf
            return _run
        fns[cname] = _mk()

    prec = {}
    with torch.no_grad():
        for name, fn in fns.items():
            res = fn()
            ok, diff = _check_close(res, ref, atol=0, rtol=0)
            prec[name] = {"precision_ok": ok, "max_abs_diff": diff}

    # Benchmark kernel-only without zero_() overhead
    bench_fns = {"native": lambda: buf.fill_(True)}
    for cname, cfn in cands:
        bench_fns[cname] = (lambda f=cfn: f(ctypes.c_void_p(buf.data_ptr()), n, 1))
    return prec, _measure(bench_fns, flush, repeats=25)


def eval_index_2d(case, lib, flush):
    import torch

    r, cols, m = int(case["rows_src"]), int(case["cols"]), int(case["rows_out"])
    gen = torch.Generator(device="cuda").manual_seed(98994)
    src = torch.randn((r, cols), dtype=torch.float32, device="cuda", generator=gen).to(torch.bfloat16)
    indices = torch.randint(0, r, (m,), dtype=torch.int64, device="cuda", generator=gen)
    out = torch.empty((m, cols), dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream

    def _mk(blk, vbytes):
        def _call():
            lib.launch_index_2d_bf16(
                ctypes.c_void_p(src.data_ptr()),
                ctypes.c_void_p(indices.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                r,
                cols,
                m,
                blk,
                vbytes,
                ctypes.c_void_p(stream),
            )
            return out
        return _call

    fns = {
        "native": lambda: torch.ops.aten.index.Tensor(src, [indices]),
        "cand_b512_v4": _mk(512, 4),
        "cand_b512_v8": _mk(512, 8),
        "cand_b512_v16": _mk(512, 16),
    }
    prec = {}
    with torch.no_grad():
        ref = torch.index_select(src, 0, indices)
        for name, fn in fns.items():
            out.zero_()
            res = fn()
            ok, diff = _check_close(res, ref, atol=0.0, rtol=0.0)
            prec[name] = {"precision_ok": bool(ok and torch.equal(res, ref)), "max_abs_diff": float(diff)}
    return prec, _measure(fns, flush, repeats=25)


def run_eval(plan_path: Path, out_path: Path):
    import torch

    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(98994)

    try:
        import vllm_metax  # noqa: F401
        native_moe_sum = torch.ops._moe_C.moe_sum.default
    except Exception:
        native_moe_sum = None

    flush = torch.empty(16 * 1024 * 1024, dtype=torch.float32, device="cuda")
    with gzip.open(plan_path, "rt", encoding="utf8") as fh:
        plans = json.load(fh)

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        lib = _compile_lib(Path(tmp))
        for case in plans["cases"]:
            fam = case["family"]
            if fam == "moe_sum":
                prec, timing = eval_moe_sum(case, lib, native_moe_sum, flush)
            elif fam == "fill_bool":
                prec, timing = eval_fill_bool(case, lib, flush)
            elif fam == "index_2d":
                prec, timing = eval_index_2d(case, lib, flush)
            else:
                raise ValueError(f"Unknown family: {fam}")

            rows.append({
                "case_id": case["case_id"],
                "family": fam,
                "op": case["op"],
                "domain": case["domain"],
                "is_unseen": case["is_unseen"],
                "predicted_us": case["predicted_us"],
                "selected_dag": case["selected_dag"],
                "selected_strategy": case["selected_strategy"],
                "precision": prec,
                "timing": timing,
                "meta": {
                    k: v for k, v in case.items()
                    if k not in {"case_id", "family", "op", "domain", "is_unseen", "predicted_us", "selected_dag", "selected_strategy"}
                },
            })
            t_sum = {k: v["median_us"] for k, v in timing.items()}
            ok = all(v["precision_ok"] for v in prec.values())
            print(f"[{case['case_id']:26s}] P={case['predicted_us']:6.3f} ok={ok} | {t_sum}", flush=True)

    props = torch.cuda.get_device_properties(0)
    payload = {
        "round": "eval-98994",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "device": props.name,
        "uuid": str(props.uuid),
        "torch_version": torch.__version__,
        "rows": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf8") as fh:
        json.dump(payload, fh, separators=(",", ":"))
    print("WROTE", out_path, "rows=", len(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_plan = sub.add_parser("plan")
    p_plan.add_argument("out", type=Path)
    p_run = sub.add_parser("run")
    p_run.add_argument("plans", type=Path)
    p_run.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.cmd == "plan":
        build_plan(args.out)
    else:
        run_eval(args.plans, args.out)


if __name__ == "__main__":
    main()
