"""Evaluate Round 98993 on MetaX C550: KV cache M=187, index.Tensor, RMSNorm/FusedAddRMSNorm/SiLU, and tiny elementwise/scan ops."""

import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import socket
import subprocess
import tempfile

from c550_eval_98987 import allocate_strided, check_close, invoke_native_rms, resolve_native_ops
from probe_trace_utils import profile, representative


class KvLayout(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_int)
        for name in (
            "tokens heads width page_size key_token key_head key_column value_token value_head "
            "value_column cache_page cache_head cache_token cache_column"
        ).split()
    ]


KV_SIGNATURES = [
    ("cand_r8_h2_c128_b256_v16", (8, 2, 128, 256, 8)),
    ("cand_r16_h2_c64_b256_v16", (16, 2, 64, 256, 8)),
    ("cand_r1_h2_c128_b256_v16", (1, 2, 128, 256, 8)),
    ("cand_r8_h2_c128_b256_v4", (8, 2, 128, 256, 2)),
    ("cand_r64_h2_c128_b256_v16", (64, 2, 128, 256, 8)),
]


def build_plan(out_path: Path):
    """Build deterministic Phase 1 evaluation plan locally using frozen pre-measurement predictions."""
    root = Path(__file__).resolve().parents[1]
    import zipfile
    from perf_modeler.operator_entry import evaluate_source
    from perf_modeler.schemas.profile_schema import HardwareProfile

    prof = HardwareProfile.load_json(str(root / "profiles/c550_operator_profile.json"))
    cases = []

    # Suite 1: _C_cache_ops::reshape_and_cache_flash M=187 + unseen M=250
    kv_plans = json.loads(gzip.decompress((root / "build/operator_evidence/kv-slot-service-98973-plans.json.gz").read_bytes()))
    m187_slots = next(
        p["slots"] for p in kv_plans["cases"]
        if p["case_id"] == "b9badb7cdfe894d9dcc8c51d13a8957bcb59f8f3a9361dbce11a8e73648d5388"
    )
    kv_code = (
        "def operator(key, value, cache, slots):\n"
        "    return cache.index_copy_(0, slots, key.unsqueeze(2).expand(-1, -1, 16, -1))"
    )
    p92 = json.loads(gzip.decompress((root / "build/operator_evidence/vllm-pool-98992.json.gz").read_bytes()))
    m187_row = next(r for r in p92["rows"] if r["op"] == "_C_cache_ops::reshape_and_cache_flash" and r["category"] == "cat5a_wrong_prediction")
    zf = zipfile.ZipFile(root / "build/operator_evidence/vllm-pool-98992-programs.zip")
    m187_prog = json.loads(zf.read(f"{m187_row['program']}.json"))
    cases.append({
        "case_id": "kv_vllm_m187",
        "family": "kv_cache_write",
        "op": "_C_cache_ops::reshape_and_cache_flash",
        "domain": "llm_inference",
        "is_unseen": False,
        "predicted_us": m187_prog["report"]["device_body_us"],
        "selected_dag": m187_prog["report"]["selected"]["dag"],
        "selected_strategy": m187_prog["report"]["selected"]["strategy"],
        "tokens": 187,
        "pages": 38839,
        "heads": 2,
        "page_size": 16,
        "width": 128,
        "key_strides": [256, 128, 1],
        "value_strides": [2560, 128, 1],
        "cache_strides": [8192, 256, 512, 1],
        "slots": m187_slots,
    })
    # Unseen M=250 KV cache write
    unseen_slots = [((i * 19 + 500) % (38839 * 16)) for i in range(250)]
    if len(set(unseen_slots)) != len(unseen_slots):
        unseen_slots = [2048 + i * 17 for i in range(250)]
    cases.append({
        "case_id": "kv_unseen_m250",
        "family": "kv_cache_write",
        "op": "_C_cache_ops::reshape_and_cache_flash",
        "domain": "long_context_holdout",
        "is_unseen": True,
        "predicted_us": m187_prog["report"]["device_body_us"],
        "selected_dag": m187_prog["report"]["selected"]["dag"],
        "selected_strategy": m187_prog["report"]["selected"]["strategy"],
        "tokens": 250,
        "pages": 4096,
        "heads": 2,
        "page_size": 16,
        "width": 128,
        "key_strides": [256, 128, 1],
        "value_strides": [2560, 128, 1],
        "cache_strides": [8192, 256, 512, 1],
        "slots": [((i * 17 + 128) % (4096 * 16)) for i in range(250)],
    })

    # Suite 2: aten::index.Tensor (all pending 2D & 1D distinct shapes + 2 unseen holdouts)
    idx_code = "def operator(x0, x1):\n    return torch.index_select(x0, 0, torch.where(x1 < 0, x1 + x0.shape[0], x1))"
    idx_2d_specs = [
        (f"idx_2d_{r}x2048_m{m}", r, 2048, m, "llm_inference", False)
        for r, m in ((1, 1), (2, 2), (4, 3), (4, 4), (56, 1), (57, 2), (59, 1), (71, 2), (75, 1), (86, 1), (112, 1), (142, 1), (187, 4), (282, 4))
    ] + [
        ("idx_recsys_1024x256_m16", 1024, 256, 16, "recsys", True),
        ("idx_aigc_512x1024_m8", 512, 1024, 8, "aigc_dit", True),
    ]
    for cid, r, cols, m, domain, is_unseen in idx_2d_specs:
        inputs = {"x0": {"shape": [r, cols], "dtype": "bf16"}, "x1": {"shape": [m], "dtype": "int64"}}
        rep = evaluate_source(idx_code, inputs, profile=prof, include_kernel_spec=False)
        cases.append({
            "case_id": cid,
            "family": "index_2d",
            "op": "aten::index.Tensor",
            "domain": domain,
            "is_unseen": is_unseen,
            "predicted_us": rep["device_body_us"],
            "selected_dag": rep["selected"]["dag"],
            "selected_strategy": rep["selected"]["strategy"],
            "rows_src": r,
            "cols": cols,
            "rows_out": m,
            "dtype": "bf16",
        })

    idx_1d_specs = [
        ("int32", r, m) for r, m in ((56, 1), (57, 2), (71, 2), (75, 1), (86, 1), (112, 1), (142, 1), (187, 4), (282, 4))
    ] + [
        ("int64", r, m) for r, m in ((1, 1), (56, 1), (57, 2), (59, 1), (71, 2), (75, 1), (112, 1), (142, 1), (187, 4), (282, 4))
    ]
    for dt, r, m in idx_1d_specs:
        inputs = {"x0": {"shape": [r], "dtype": dt}, "x1": {"shape": [m], "dtype": "int64"}}
        rep = evaluate_source(idx_code, inputs, profile=prof, include_kernel_spec=False)
        cases.append({
            "case_id": f"idx_1d_{dt}_{r}_m{m}",
            "family": "index_1d",
            "op": "aten::index.Tensor",
            "domain": "llm_inference",
            "is_unseen": False,
            "predicted_us": rep["device_body_us"],
            "selected_dag": rep["selected"]["dag"],
            "selected_strategy": rep["selected"]["strategy"],
            "len_src": r,
            "len_out": m,
            "dtype": dt,
        })

    # Suite 3A: _C::rms_norm (12 remaining Hx128 shapes + 1 unseen holdout)
    rms_code = "def f(x, weight):\n    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * weight"
    rms_specs = [
        (f"rms_vllm_{b}x{h}x128", b, h, 128, [2560, 128, 1], [h * 128, 128, 1], "llm_inference", False)
        for b in (8, 16, 24, 32, 99, 166)
        for h in (2, 16)
    ] + [
        ("rms_recsys_64x8x128", 64, 8, 128, [1024, 128, 1], [1024, 128, 1], "recsys", True),
    ]
    for cid, b, h, d, xs, os_, domain, is_unseen in rms_specs:
        inputs = {
            "x": {"shape": [b, h, d], "dtype": "bf16", "strides": xs, "offset_elements": 0},
            "weight": {"shape": [d], "dtype": "bf16", "strides": [1], "offset_elements": 0},
        }
        out_c = {"shape": [b, h, d], "dtype": "bf16", "strides": os_, "offset_elements": 0}
        rep = evaluate_source(rms_code, inputs, outputs=out_c, profile=prof, include_kernel_spec=False)
        cases.append({
            "case_id": cid,
            "family": "rms_norm_pack4",
            "op": "_C::rms_norm",
            "domain": domain,
            "is_unseen": is_unseen,
            "predicted_us": rep["device_body_us"],
            "selected_dag": rep["selected"]["dag"],
            "selected_strategy": rep["selected"]["strategy"],
            "contract": {"inputs": {**inputs, "out": out_c}},
            "eps": 1e-6,
        })

    # Suite 3B: _C::fused_add_rms_norm 8x2048
    fused_rms_code = (
        "def operator(x, residual, weight):\n"
        "    f = x.float() + residual.float()\n"
        "    saved = f.to(x.dtype)\n"
        "    normalized = f * torch.rsqrt((f*f).mean(-1, keepdim=True) + 1e-06)\n"
        "    normalized = normalized.to(weight.dtype) * weight\n"
        "    x.copy_(normalized.to(x.dtype))\n"
        "    residual.copy_(saved)\n"
        "    return x, residual"
    )
    f_ins = {
        "x": {"shape": [8, 2048], "dtype": "bf16", "strides": [2048, 1], "offset_elements": 0},
        "residual": {"shape": [8, 2048], "dtype": "bf16", "strides": [2048, 1], "offset_elements": 0},
        "weight": {"shape": [2048], "dtype": "bf16", "strides": [1], "offset_elements": 0},
    }
    f_outs = [
        {"shape": [8, 2048], "dtype": "bf16", "strides": [2048, 1], "offset_elements": 0},
        {"shape": [8, 2048], "dtype": "bf16", "strides": [2048, 1], "offset_elements": 0},
    ]
    f_rep = evaluate_source(fused_rms_code, f_ins, outputs=f_outs, profile=prof, include_kernel_spec=False)
    cases.append({
        "case_id": "fused_rms_vllm_8x2048",
        "family": "fused_add_rms_norm",
        "op": "_C::fused_add_rms_norm",
        "domain": "llm_inference",
        "is_unseen": False,
        "predicted_us": f_rep["device_body_us"],
        "selected_dag": f_rep["selected"]["dag"],
        "selected_strategy": f_rep["selected"]["strategy"],
        "rows": 8,
        "cols": 2048,
        "eps": 1e-6,
    })

    # Suite 3C: _C::silu_and_mul (3 pending vLLM shapes + 1 unseen AIGC)
    silu_code = "def f(x):\n    g, u = x.chunk(2, dim=-1)\n    return torch.nn.functional.silu(g) * u"
    for cid, rows, col2, domain, is_unseen in (
        ("silu_vllm_608x768", 608, 768, "llm_inference", False),
        ("silu_vllm_792x768", 792, 768, "llm_inference", False),
        ("silu_vllm_1328x768", 1328, 768, "llm_inference", False),
        ("silu_aigc_512x1536", 512, 1536, "aigc_dit", True),
    ):
        s_ins = {"x": {"shape": [rows, col2], "dtype": "bf16", "strides": [col2, 1], "offset_elements": 0}}
        s_out = {"shape": [rows, col2 // 2], "dtype": "bf16", "strides": [col2 // 2, 1], "offset_elements": 0}
        s_rep = evaluate_source(silu_code, s_ins, outputs=s_out, profile=prof, include_kernel_spec=False)
        cases.append({
            "case_id": cid,
            "family": "silu_and_mul",
            "op": "_C::silu_and_mul",
            "domain": domain,
            "is_unseen": is_unseen,
            "predicted_us": s_rep["device_body_us"],
            "selected_dag": s_rep["selected"]["dag"],
            "selected_strategy": s_rep["selected"]["strategy"],
            "contract": {"inputs": {**s_ins, "out": s_out}},
        })

    # Suite 4: Tiny single-CTA elementwise and wave prefix scan (+ 2 unseen holdouts)
    fill_code = "def operator(x0):\n    return x0.fill_(True)"
    for cid, n, domain, is_unseen in (
        ("fill_bool_1", 1, "llm_inference", False),
        ("fill_bool_2", 2, "llm_inference", False),
        ("fill_bool_3", 3, "llm_inference", False),
        ("fill_bool_4", 4, "llm_inference", False),
        ("fill_unseen_64", 64, "recsys", True),
    ):
        ins = {"x0": {"shape": [n], "dtype": "bool"}}
        rep = evaluate_source(fill_code, ins, profile=prof, include_kernel_spec=False)
        cases.append({
            "case_id": cid,
            "family": "fill_bool",
            "op": "aten::fill_.Scalar",
            "domain": domain,
            "is_unseen": is_unseen,
            "predicted_us": rep["device_body_us"],
            "selected_dag": rep["selected"]["dag"],
            "selected_strategy": rep["selected"]["strategy"],
            "n": n,
        })

    cumsum_code = "def operator(x0, x1):\n    return x1.copy_(torch.cumsum(x0, 0, dtype=torch.int32))"
    for cid, n, domain, is_unseen in (
        ("cumsum_i32_1", 1, "llm_inference", False),
        ("cumsum_i32_3", 3, "llm_inference", False),
        ("cumsum_unseen_64", 64, "recsys", True),
    ):
        ins = {"x0": {"shape": [n], "dtype": "int32"}, "x1": {"shape": [n], "dtype": "int32"}}
        rep = evaluate_source(cumsum_code, ins, profile=prof, include_kernel_spec=False)
        cases.append({
            "case_id": cid,
            "family": "cumsum_i32",
            "op": "aten::cumsum.out",
            "domain": domain,
            "is_unseen": is_unseen,
            "predicted_us": rep["device_body_us"],
            "selected_dag": rep["selected"]["dag"],
            "selected_strategy": rep["selected"]["strategy"],
            "n": n,
        })

    zeros_rep = evaluate_source(
        "def operator():\n    return torch.zeros((2,), dtype=torch.int32, device='cuda')",
        {}, outputs={"shape": [2], "dtype": "int32"}, profile=prof, include_kernel_spec=False,
    )
    cases.append({
        "case_id": "zeros_i32_2",
        "family": "fill_i32",
        "op": "aten::zeros",
        "domain": "llm_inference",
        "is_unseen": False,
        "predicted_us": zeros_rep["device_body_us"],
        "selected_dag": zeros_rep["selected"]["dag"],
        "selected_strategy": zeros_rep["selected"]["strategy"],
        "n": 2,
        "fill_val": 0,
    })

    ones_rep = evaluate_source(
        "def operator(x0):\n    return x0.new_ones([1], dtype=torch.int32)",
        {"x0": {"shape": [1], "dtype": "int32"}}, profile=prof, include_kernel_spec=False,
    )
    cases.append({
        "case_id": "new_ones_i32_1",
        "family": "fill_i32",
        "op": "aten::new_ones",
        "domain": "llm_inference",
        "is_unseen": False,
        "predicted_us": ones_rep["device_body_us"],
        "selected_dag": ones_rep["selected"]["dag"],
        "selected_strategy": ones_rep["selected"]["strategy"],
        "n": 1,
        "fill_val": 1,
    })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf8") as fh:
        json.dump({"round": "eval-98993", "cases": cases}, fh, separators=(",", ":"))
    print("WROTE", out_path, "cases=", len(cases))


def compile_libs(build_dir: Path):
    build_dir.mkdir(parents=True, exist_ok=True)
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    here = Path(__file__).resolve().parent

    # 1. KV cache shared library using vllm_slot_write.cu
    inc_lines = [
        f"case {idx}: return enqueue<{','.join(map(str, sig))}>(key,value,cache,slots,layout,stream);\n"
        for idx, (_, sig) in enumerate(KV_SIGNATURES)
    ]
    (build_dir / "kv_bindings.inc").write_text("".join(inc_lines), encoding="utf8")
    kv_so = (build_dir / "eval98993_kv.so").resolve()
    subprocess.run(
        [
            "mxcc", f"-gcc-version={gcc}", "-x", "maca", "-O3", "-std=c++17",
            "-I", str(build_dir), str(here / "vllm_slot_write.cu"),
            "-fPIC", "-shared", "-lmcruntime", "-o", str(kv_so),
        ],
        check=True,
    )
    kv_lib = ctypes.CDLL(str(kv_so))
    kv_lib.launch_write.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 4 + [KvLayout, ctypes.c_void_p]
    kv_lib.launch_write.restype = ctypes.c_int

    # 2. Compute & elementwise shared library
    main_so = (build_dir / "eval98993.so").resolve()
    subprocess.run(
        [
            "mxcc", f"-gcc-version={gcc}", "-x", "maca", "-O3", "-std=c++17",
            str(here / "c550_eval_98993.cu"),
            str(here / "c550_fused_micro_98987.cu"),
            "-fPIC", "-shared", "-lmcruntime", "-o", str(main_so),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(main_so))
    lib.launch_index_2d_bf16.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_index_2d_bf16.restype = ctypes.c_int

    lib.launch_index_1d.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_index_1d.restype = ctypes.c_int

    lib.launch_rms_norm_pack4_multi.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_rms_norm_pack4_multi.restype = ctypes.c_int

    lib.launch_rms_norm.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_rms_norm.restype = ctypes.c_int

    lib.launch_fused_add_rms_norm_2048.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_fused_add_rms_norm_2048.restype = ctypes.c_int

    lib.launch_silu_and_mul.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_silu_and_mul.restype = ctypes.c_int

    lib.launch_fill_bool.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint8, ctypes.c_void_p, ctypes.c_void_p]
    lib.launch_fill_bool.restype = ctypes.c_int

    lib.launch_fill_i32.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p]
    lib.launch_fill_i32.restype = ctypes.c_int

    lib.launch_cumsum_i32.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.launch_cumsum_i32.restype = ctypes.c_int
    return kv_lib, lib


def _measure(fns, flush, repeats=25, extra_prep=None):
    import torch

    def prep():
        if extra_prep is not None:
            extra_prep()
        flush.fill_(1.0)
        torch.cuda.synchronize()

    traced = profile(fns, repeats, prepare=prep)
    timing = {}
    for name, trials in traced.items():
        med, samples, typ = representative(trials)
        timing[name] = {
            "median_us": round(med, 3),
            "samples_us": [round(float(v), 3) for v in samples],
            "trace": typ,
        }
    return timing


def eval_kv_cache_write(case, kv_lib, flush):
    import torch
    from vllm import _custom_ops as ops

    tokens, pages, heads, page_size, width = (
        int(case["tokens"]), int(case["pages"]), int(case["heads"]), int(case["page_size"]), int(case["width"])
    )
    gen = torch.Generator(device="cuda").manual_seed(98993)

    def _alloc(shape, strides):
        elems = 1 + sum((s - 1) * d for s, d in zip(shape, strides))
        buf = torch.zeros(elems, dtype=torch.bfloat16, device="cuda")
        view = buf.as_strided(shape, strides)
        return buf, view

    _, key = _alloc((tokens, heads, width), case["key_strides"])
    _, value = _alloc((tokens, heads, width), case["value_strides"])
    key.copy_(torch.rand(key.size(), dtype=torch.bfloat16, device="cuda", generator=gen))
    value.copy_(torch.rand(value.size(), dtype=torch.bfloat16, device="cuda", generator=gen))
    storage, cache = _alloc((pages, heads, page_size, width * 2), case["cache_strides"])
    k_cache, v_cache = cache.transpose(1, 2).split(width, dim=-1)
    slots = torch.tensor(case["slots"], dtype=torch.int64, device="cuda")
    live = slots >= 0
    locations = slots[live]
    sel_page = locations // page_size
    sel_idx = locations % page_size
    scale = torch.ones(1, device="cuda", dtype=torch.float32)
    layout = KvLayout(tokens, heads, width, page_size, *key.stride(), *value.stride(), *cache.stride())
    stream = torch.cuda.current_stream().cuda_stream

    def _mk(idx):
        def _call():
            rc = kv_lib.launch_write(idx, key.data_ptr(), value.data_ptr(), cache.data_ptr(), slots.data_ptr(), layout, stream)
            if rc:
                raise RuntimeError(f"launch_write({idx}) returned {rc}")
        return _call

    fns = {"native": lambda: ops.reshape_and_cache_flash(key, value, k_cache, v_cache, slots, "auto", scale, scale)}
    for idx, (cname, _) in enumerate(KV_SIGNATURES):
        fns[cname] = _mk(idx)

    sentinel = 99.0
    expected_updates = int(len(locations) * heads * width * 2)
    prec = {}
    with torch.no_grad():
        for name, fn in fns.items():
            storage.fill_(sentinel)
            fn()
            torch.cuda.synchronize()
            bad_k = int((k_cache[sel_page, sel_idx] != key[live]).count_nonzero().item())
            bad_v = int((v_cache[sel_page, sel_idx] != value[live]).count_nonzero().item())
            changed = sum(int((ch != sentinel).count_nonzero().item()) for ch in storage.split(4 * 1024 * 1024))
            ok = (bad_k == 0 and bad_v == 0 and changed == expected_updates)
            prec[name] = {
                "precision_ok": ok,
                "max_abs_diff": float(bad_k + bad_v),
                "changed_elements": changed,
                "expected_elements": expected_updates,
            }
    timing = _measure(fns, flush, repeats=25)
    return prec, timing


def eval_index_2d(case, lib, flush):
    import torch

    r, cols, m = int(case["rows_src"]), int(case["cols"]), int(case["rows_out"])
    gen = torch.Generator(device="cuda").manual_seed(98993)
    src = torch.randn((r, cols), dtype=torch.float32, device="cuda", generator=gen).to(torch.bfloat16)
    indices = torch.randint(0, r, (m,), dtype=torch.int64, device="cuda", generator=gen)
    out = torch.empty((m, cols), dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream

    def _mk(blk, vbytes):
        def _call():
            rc = lib.launch_index_2d_bf16(blk, vbytes, r, m, cols, src.data_ptr(), indices.data_ptr(), out.data_ptr(), stream)
            if rc:
                raise RuntimeError(f"launch_index_2d_bf16({blk},{vbytes}) returned {rc}")
            return out
        return _call

    fns = {
        "native": lambda: torch.ops.aten.index.Tensor(src, [indices]),
        "cand_b512_v16": _mk(512, 16),
        "cand_b256_v16": _mk(256, 16),
        "cand_b128_v16": _mk(128, 16),
        "cand_b512_v4": _mk(512, 4),
    }
    prec = {}
    with torch.no_grad():
        ref = torch.index_select(src, 0, indices)
        for name, fn in fns.items():
            out.zero_()
            res = fn()
            diff = float((res.float() - ref.float()).abs().max().item())
            prec[name] = {"precision_ok": bool(torch.equal(res, ref)), "max_abs_diff": diff}
    return prec, _measure(fns, flush, repeats=25)


def eval_index_1d(case, lib, flush):
    import torch

    len_src, len_out, dt = int(case["len_src"]), int(case["len_out"]), case["dtype"]
    tdt = torch.int32 if dt == "int32" else torch.int64
    eb = 4 if dt == "int32" else 8
    gen = torch.Generator(device="cuda").manual_seed(98993)
    src = torch.randint(0, 100000, (len_src,), dtype=tdt, device="cuda", generator=gen)
    indices = torch.randint(0, len_src, (len_out,), dtype=torch.int64, device="cuda", generator=gen)
    out = torch.empty((len_out,), dtype=tdt, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream

    def _mk(blk):
        def _call():
            rc = lib.launch_index_1d(eb, blk, len_src, len_out, src.data_ptr(), indices.data_ptr(), out.data_ptr(), stream)
            if rc:
                raise RuntimeError(f"launch_index_1d({eb},{blk}) returned {rc}")
            return out
        return _call

    fns = {
        "native": lambda: torch.ops.aten.index.Tensor(src, [indices]),
        "cand_b512": _mk(512),
        "cand_b256": _mk(256),
        "cand_b128": _mk(128),
        "cand_b64": _mk(64),
    }
    prec = {}
    with torch.no_grad():
        ref = torch.index_select(src, 0, indices)
        for name, fn in fns.items():
            out.zero_()
            res = fn()
            diff = int((res.to(torch.int64) - ref.to(torch.int64)).abs().max().item())
            prec[name] = {"precision_ok": diff == 0, "max_abs_diff": float(diff)}
    return prec, _measure(fns, flush, repeats=25)


def eval_rms_norm_pack4(case, lib, native_op, flush):
    import torch

    gen = torch.Generator(device="cuda").manual_seed(98993)
    ins = case["contract"]["inputs"]
    _, x = allocate_strided(ins["x"], torch, gen)
    _, w = allocate_strided(ins["weight"], torch, gen)
    _, out = allocate_strided(ins["out"], torch, None)
    eps = float(case.get("eps", 1e-6))
    batch, heads, dim = x.shape
    xs0, xs1 = x.stride(0), x.stride(1)
    os0, os1 = out.stride(0), out.stride(1)
    stream = torch.cuda.current_stream().cuda_stream

    def _mk_p4(blk):
        def _call():
            rc = lib.launch_rms_norm_pack4_multi(blk, batch, heads, dim, xs0, xs1, os0, os1, eps, x.data_ptr(), w.data_ptr(), out.data_ptr(), stream)
            if rc:
                raise RuntimeError(f"launch_rms_norm_pack4_multi({blk}) returned {rc}")
        return _call

    def _r1():
        rc = lib.launch_rms_norm(0, batch, heads, dim, xs0, xs1, os0, os1, eps, x.data_ptr(), w.data_ptr(), out.data_ptr(), stream)
        if rc:
            raise RuntimeError(f"launch_rms_norm(0) returned {rc}")

    fns = {
        "native": lambda: invoke_native_rms(native_op, out, x, w, eps),
        "cand_r4_b64": _mk_p4(64),
        "cand_r4_b128": _mk_p4(128),
        "cand_r4_b256": _mk_p4(256),
        "cand_r4_b512": _mk_p4(512),
        "cand_r1_b64": _r1,
    }
    prec = {}
    with torch.no_grad():
        f = x.float()
        ref = ((f * torch.rsqrt((f * f).mean(-1, keepdim=True) + eps)).to(w.dtype) * w).to(x.dtype)
        for name, fn in fns.items():
            out.zero_()
            fn()
            ok, diff = check_close(out, ref, atol=1.6e-2, rtol=1.6e-2)
            prec[name] = {"precision_ok": ok, "max_abs_diff": diff}
    return prec, _measure(fns, flush, repeats=25)


def eval_fused_add_rms_norm(case, lib, native_op, flush):
    import torch

    rows, cols, eps = int(case["rows"]), int(case["cols"]), float(case.get("eps", 1e-6))
    gen = torch.Generator(device="cuda").manual_seed(98993)
    x_init = (torch.randn((rows, cols), dtype=torch.float32, device="cuda", generator=gen) * 0.25).to(torch.bfloat16)
    r_init = (torch.randn((rows, cols), dtype=torch.float32, device="cuda", generator=gen) * 0.25).to(torch.bfloat16)
    w = (torch.randn((cols,), dtype=torch.float32, device="cuda", generator=gen) * 0.25 + 1.0).to(torch.bfloat16)
    x_buf = x_init.clone()
    r_buf = r_init.clone()
    stream = torch.cuda.current_stream().cuda_stream

    def _mk(blk):
        def _call():
            rc = lib.launch_fused_add_rms_norm_2048(blk, rows, eps, x_buf.data_ptr(), r_buf.data_ptr(), w.data_ptr(), stream)
            if rc:
                raise RuntimeError(f"launch_fused_add_rms_norm_2048({blk}) returned {rc}")
        return _call

    fns = {
        "native": lambda: native_op(x_buf, r_buf, w, eps),
        "cand_b512": _mk(512),
        "cand_b256": _mk(256),
        "cand_b128": _mk(128),
    }
    prec = {}
    with torch.no_grad():
        s_f = x_init.float() + r_init.float()
        ref_r = s_f.to(torch.bfloat16)
        rf = ref_r.float()
        ref_x = ((rf * torch.rsqrt((rf * rf).mean(-1, keepdim=True) + eps)).to(w.dtype) * w).to(torch.bfloat16)
        for name, fn in fns.items():
            x_buf.copy_(x_init)
            r_buf.copy_(r_init)
            fn()
            ok_x, dx = check_close(x_buf, ref_x, atol=1.6e-2, rtol=1.6e-2)
            ok_r, dr = check_close(r_buf, ref_r, atol=1.6e-2, rtol=1.6e-2)
            prec[name] = {"precision_ok": ok_x and ok_r, "max_abs_diff": max(dx, dr)}

    def reset_bufs():
        x_buf.copy_(x_init)
        r_buf.copy_(r_init)

    return prec, _measure(fns, flush, repeats=25, extra_prep=reset_bufs)


def eval_silu_and_mul(case, lib, native_op, flush):
    import torch
    import torch.nn.functional as F

    gen = torch.Generator(device="cuda").manual_seed(98993)
    ins = case["contract"]["inputs"]
    _, x = allocate_strided(ins["x"], torch, gen)
    _, out = allocate_strided(ins["out"], torch, None)
    rows, n2 = x.shape
    half_d = n2 // 2
    stream = torch.cuda.current_stream().cuda_stream

    def _mk(mode):
        def _call():
            rc = lib.launch_silu_and_mul(mode, rows, half_d, x.data_ptr(), out.data_ptr(), stream)
            if rc:
                raise RuntimeError(f"launch_silu_and_mul({mode}) returned {rc}")
        return _call

    fns = {
        "native": lambda: native_op(out, x),
        "cand_v16_b128": _mk(0),
        "cand_v16_b256": _mk(1),
        "cand_v16_b512": _mk(2),
        "cand_v4_b128": _mk(3),
        "cand_v4_b512": _mk(4),
        "cand_v4_b256": _mk(5),
    }
    prec = {}
    with torch.no_grad():
        g, u = x.chunk(2, dim=-1)
        ref = F.silu(g) * u
        for name, fn in fns.items():
            out.zero_()
            fn()
            ok, diff = check_close(out, ref, atol=1.6e-2, rtol=1.6e-2)
            prec[name] = {"precision_ok": ok, "max_abs_diff": diff}
    return prec, _measure(fns, flush, repeats=25)


def eval_fill_bool(case, lib, flush):
    import torch

    n = int(case["n"])
    buf = torch.zeros((n,), dtype=torch.bool, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream

    def _mk(blk, vb):
        def _call():
            rc = lib.launch_fill_bool(blk, vb, n, 1, buf.data_ptr(), stream)
            if rc:
                raise RuntimeError(f"launch_fill_bool({blk},{vb}) returned {rc}")
        return _call

    fns = {
        "native": lambda: buf.fill_(True),
        "cand_b128_v1": _mk(128, 1),
        "cand_b128_v16": _mk(128, 16),
        "cand_b256_v4": _mk(256, 4),
    }
    prec = {}
    with torch.no_grad():
        ref = torch.ones((n,), dtype=torch.bool, device="cuda")
        for name, fn in fns.items():
            buf.zero_()
            fn()
            ok = bool(torch.equal(buf, ref))
            prec[name] = {"precision_ok": ok, "max_abs_diff": 0.0 if ok else 1.0}
    return prec, _measure(fns, flush, repeats=25)


def eval_cumsum_i32(case, lib, flush):
    import torch

    n = int(case["n"])
    gen = torch.Generator(device="cuda").manual_seed(98993)
    x = torch.randint(1, 20, (n,), dtype=torch.int32, device="cuda", generator=gen)
    out = torch.empty((n,), dtype=torch.int32, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream

    def _mk(blk):
        def _call():
            rc = lib.launch_cumsum_i32(blk, n, x.data_ptr(), out.data_ptr(), stream)
            if rc:
                raise RuntimeError(f"launch_cumsum_i32({blk}) returned {rc}")
        return _call

    fns = {
        "native": lambda: torch.cumsum(x, 0, out=out),
        "cand_b128": _mk(128),
        "cand_b64": _mk(64),
        "cand_b256": _mk(256),
    }
    prec = {}
    with torch.no_grad():
        ref = torch.cumsum(x, 0)
        for name, fn in fns.items():
            out.zero_()
            fn()
            ok, diff = check_close(out, ref, atol=0, rtol=0)
            prec[name] = {"precision_ok": ok, "max_abs_diff": diff}
    return prec, _measure(fns, flush, repeats=25)


def eval_fill_i32(case, lib, flush):
    import torch

    n = int(case["n"])
    val = int(case["fill_val"])
    out = torch.empty((n,), dtype=torch.int32, device="cuda")
    seed_t = torch.empty((1,), dtype=torch.int32, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream

    def native_fn():
        if val == 0:
            return torch.zeros((n,), dtype=torch.int32, device="cuda")
        return seed_t.new_ones((n,))

    def _mk(blk):
        def _call():
            rc = lib.launch_fill_i32(blk, n, val, out.data_ptr(), stream)
            if rc:
                raise RuntimeError(f"launch_fill_i32({blk}) returned {rc}")
            return out
        return _call

    fns = {
        "native": native_fn,
        "cand_b128": _mk(128),
        "cand_b64": _mk(64),
        "cand_b256": _mk(256),
    }
    prec = {}
    with torch.no_grad():
        ref = torch.full((n,), val, dtype=torch.int32, device="cuda")
        for name, fn in fns.items():
            out.fill_(999)
            res = fn()
            ok, diff = check_close(res, ref, atol=0, rtol=0)
            prec[name] = {"precision_ok": ok, "max_abs_diff": diff}
    return prec, _measure(fns, flush, repeats=25)


def run_eval(plan_path: Path, out_path: Path):
    import torch

    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(98993)

    flush = torch.empty(16 * 1024 * 1024, dtype=torch.float32, device="cuda")
    native_ops = resolve_native_ops(torch)
    native_ops["fused_add_rms_norm"] = torch.ops._C.fused_add_rms_norm.default

    with gzip.open(plan_path, "rt", encoding="utf8") as fh:
        plans = json.load(fh)

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        kv_lib, lib = compile_libs(Path(tmp))
        for case in plans["cases"]:
            fam = case["family"]
            if fam == "kv_cache_write":
                prec, timing = eval_kv_cache_write(case, kv_lib, flush)
            elif fam == "index_2d":
                prec, timing = eval_index_2d(case, lib, flush)
            elif fam == "index_1d":
                prec, timing = eval_index_1d(case, lib, flush)
            elif fam == "rms_norm_pack4":
                prec, timing = eval_rms_norm_pack4(case, lib, native_ops["rms_norm"], flush)
            elif fam == "fused_add_rms_norm":
                prec, timing = eval_fused_add_rms_norm(case, lib, native_ops["fused_add_rms_norm"], flush)
            elif fam == "silu_and_mul":
                prec, timing = eval_silu_and_mul(case, lib, native_ops["silu_and_mul"], flush)
            elif fam == "fill_bool":
                prec, timing = eval_fill_bool(case, lib, flush)
            elif fam == "cumsum_i32":
                prec, timing = eval_cumsum_i32(case, lib, flush)
            elif fam == "fill_i32":
                prec, timing = eval_fill_i32(case, lib, flush)
            else:
                raise ValueError(f"Unknown family: {fam}")

            row = {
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
                    if k not in {"case_id", "family", "op", "domain", "is_unseen", "predicted_us", "selected_dag", "selected_strategy", "slots"}
                },
            }
            rows.append(row)
            t_sum = {k: v["median_us"] for k, v in timing.items()}
            ok = all(v["precision_ok"] for v in prec.values())
            print(f"[{case['case_id']:28s}] P={case['predicted_us']:6.3f} ok={ok} | {t_sum}", flush=True)

    props = torch.cuda.get_device_properties(0)
    payload = {
        "round": "eval-98993",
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
