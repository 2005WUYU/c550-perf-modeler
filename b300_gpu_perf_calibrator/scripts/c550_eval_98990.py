"""Evaluate Round 98990 on MetaX C550: packed paged online GQA, SM copy, hoisted SIMT GEMM, and remaining RMSNorm."""

import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import json
import math
from pathlib import Path
import socket
import subprocess
import tempfile

from c550_eval_98987 import resolve_native_ops
from c550_eval_98989 import eval_rms_norm_ext
from probe_trace_utils import profile, representative


def compile_eval_lib(build_dir: Path):
    build_dir.mkdir(parents=True, exist_ok=True)
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    src990 = Path(__file__).with_name("c550_eval_98990.cu").resolve()
    src989 = Path(__file__).with_name("c550_eval_98989.cu").resolve()
    src987 = Path(__file__).with_name("c550_fused_micro_98987.cu").resolve()
    so = (build_dir / "eval98990.so").resolve()
    subprocess.run(
        [
            "mxcc",
            f"-gcc-version={gcc}",
            "-x",
            "maca",
            "-O3",
            "-std=c++17",
            str(src990),
            str(src989),
            str(src987),
            "-fPIC",
            "-shared",
            "-lmcruntime",
            "-o",
            str(so),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so))

    lib.launch_packed_paged_online.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.launch_packed_paged_online.restype = ctypes.c_int

    lib.launch_sm_copy_vec.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_sm_copy_vec.restype = ctypes.c_int

    lib.launch_hoisted_simt_gemm_bf16.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_hoisted_simt_gemm_bf16.restype = ctypes.c_int

    lib.launch_rms_norm.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_rms_norm.restype = ctypes.c_int

    lib.launch_rms_norm_ext.argtypes = lib.launch_rms_norm.argtypes
    lib.launch_rms_norm_ext.restype = ctypes.c_int
    return lib


def eval_paged_kv(case, lib, flush, fa_mod):
    import torch
    import torch.nn.functional as F

    b = int(case["b"])
    hq = int(case["hq"])
    hkv = int(case["hkv"])
    d = int(case["d"])
    page = int(case["page"])
    seqlen = int(case["seqlen"])
    num_blocks = int(case["num_blocks"])
    bt_stride = 512
    scale = 1.0 / math.sqrt(float(d))

    gen = torch.Generator(device="cuda").manual_seed(98990 + seqlen)
    query = (torch.randn((b, hq, d), dtype=torch.float32, device="cuda", generator=gen) * 0.25).to(torch.bfloat16)
    pages = (torch.randn((num_blocks, page, hkv, 2 * d), dtype=torch.float32, device="cuda", generator=gen) * 0.25).to(torch.bfloat16)
    pool = pages.transpose(1, 2)  # [num_blocks, hkv, page, 2*d], strides [hkv*page*2*d, 2*d, hkv*2*d, 1]
    k_cache = pages[..., :d]
    v_cache = pages[..., d:]

    npages = math.ceil(seqlen / page)
    bt = torch.zeros((b, bt_stride), dtype=torch.int32, device="cuda")
    for bi in range(b):
        perm = torch.randperm(num_blocks, generator=gen, device="cuda", dtype=torch.int32)[:npages]
        bt[bi, :npages].copy_(perm)
    seqlens_t = torch.full((b,), seqlen, dtype=torch.int32, device="cuda")
    out = torch.empty_like(query)
    q_fa = query.unsqueeze(1)
    stream = torch.cuda.current_stream().cuda_stream

    def native_fn():
        res = fa_mod.flash_attn_with_kvcache(
            q_fa, k_cache, v_cache,
            cache_seqlens=seqlens_t, block_table=bt,
            softmax_scale=scale, causal=False,
        )
        return res.squeeze(1)

    def _mk(v_tile, blk):
        def _call():
            rc = lib.launch_packed_paged_online(
                v_tile, blk, b, hq, hkv, d, page, seqlen, bt_stride, scale,
                query.data_ptr(), pool.data_ptr(), bt.data_ptr(), out.data_ptr(), stream,
            )
            if rc:
                raise RuntimeError(f"launch_packed_paged_online({v_tile},{blk},d={d}) returned {rc}")
            return out
        return _call

    if d == 128:
        cands = {
            "cand_v64_b512": _mk(64, 512),
            "cand_v64_b256": _mk(64, 256),
            "cand_v128_b512": _mk(128, 512),
        }
    else:
        cands = {
            "cand_v64_b512": _mk(64, 512),
            "cand_v32_b512": _mk(32, 512),
            "cand_v64_b256": _mk(64, 256),
        }
    fns = {"native": native_fn, **cands}

    with torch.no_grad():
        ref_list = []
        for bi in range(b):
            ids = bt[bi, :npages].long()
            packed = torch.index_select(pages, 0, ids).reshape(-1, hkv, 2 * d)[:seqlen]
            k0, v0 = packed.split(d, dim=-1)
            k0 = k0.float().transpose(0, 1).unsqueeze(0)
            v0 = v0.float().transpose(0, 1).unsqueeze(0)
            q0 = query[bi:bi + 1].float().transpose(0, 1).unsqueeze(0)
            ctx0 = F.scaled_dot_product_attention(q0, k0, v0, attn_mask=None, is_causal=False, scale=scale, enable_gqa=True)
            ref_list.append(ctx0.squeeze(0).transpose(0, 1))
        ref = torch.cat(ref_list, dim=0)
        nat_out = native_fn()
        nat_diff = float((nat_out.float() - ref).abs().max().item())
        prec = {}
        for name, fn in fns.items():
            out.zero_()
            res_t = fn()
            diff_ref = float((res_t.float() - ref).abs().max().item())
            diff_nat = float((res_t.float() - nat_out.float()).abs().max().item())
            ok = bool(torch.allclose(res_t.float(), ref, atol=2e-2, rtol=1.6e-2))
            prec[name] = {
                "precision_ok": ok,
                "max_abs_diff": round(diff_ref, 6),
                "max_diff_vs_native": round(diff_nat, 6),
                "native_max_abs_diff": round(nat_diff, 6),
            }

    def prep():
        flush.fill_(1.0)
        torch.cuda.synchronize()

    traced = profile(fns, 25, prepare=prep)
    timing = {}
    for name, trials in traced.items():
        med, samples, typ = representative(trials)
        timing[name] = {
            "median_us": round(med, 3),
            "samples_us": [round(float(v), 3) for v in samples],
            "trace": typ,
        }
    return prec, timing


def eval_d2d_copy(case, lib, flush):
    import torch

    shape = [int(x) for x in case["shape"]]
    dtype_str = case["dtype"]
    dt = torch.float16 if dtype_str == "fp16" else torch.bfloat16
    gen = torch.Generator(device="cuda").manual_seed(98990)
    src = (torch.randn(shape, dtype=torch.float32, device="cuda", generator=gen) * 0.5).to(dt)
    dst = torch.empty_like(src)
    total_bytes = src.numel() * src.element_size()
    stream = torch.cuda.current_stream().cuda_stream

    def native_fn():
        dst.copy_(src)
        return dst

    def _mk(vbytes, blk):
        def _call():
            rc = lib.launch_sm_copy_vec(vbytes, blk, total_bytes, src.data_ptr(), dst.data_ptr(), stream)
            if rc:
                raise RuntimeError(f"launch_sm_copy_vec({vbytes},{blk}) returned {rc}")
            return dst
        return _call

    fns = {
        "native": native_fn,
        "cand_v4_b128": _mk(4, 128),
        "cand_v16_b128": _mk(16, 128),
        "cand_v16_b256": _mk(16, 256),
    }

    with torch.no_grad():
        prec = {}
        for name, fn in fns.items():
            dst.zero_()
            res_t = fn()
            diff = float((res_t.float() - src.float()).abs().max().item())
            prec[name] = {
                "precision_ok": bool(torch.equal(res_t.view(torch.uint8), src.view(torch.uint8))),
                "max_abs_diff": round(diff, 6),
            }

    def prep():
        flush.fill_(1.0)
        torch.cuda.synchronize()

    traced = profile(fns, 25, prepare=prep)
    timing = {}
    for name, trials in traced.items():
        med, samples, typ = representative(trials)
        timing[name] = {
            "median_us": round(med, 3),
            "samples_us": [round(float(v), 3) for v in samples],
            "trace": typ,
        }
    return prec, timing


def eval_hoisted_gemm(case, lib, flush):
    import torch

    m, k, n = int(case["m"]), int(case["k"]), int(case["n"])
    kind = case["gemm_kind"]
    gen = torch.Generator(device="cuda").manual_seed(98990)
    a = (torch.randn((m, k), dtype=torch.float32, device="cuda", generator=gen) * 0.05).to(torch.bfloat16)
    b_row = (torch.randn((n, k), dtype=torch.float32, device="cuda", generator=gen) * 0.05).to(torch.bfloat16)
    b_col = b_row.t()
    c = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream

    def native_fn():
        if kind == "linear":
            return torch.ops.aten.linear.default(a, b_row)
        return torch.mm(a, b_col, out=c)

    configs = [
        ("cand_n4_b128_sw64_np2", 4, 128, 64, 2),
        ("cand_n4_b256_sw64_np1", 4, 256, 64, 1),
        ("cand_n8_b256_sw64_np2", 8, 256, 64, 2),
        ("cand_n8_b512_sw64_np1", 8, 512, 64, 1),
        ("cand_n16_b256_sw64_np4", 16, 256, 64, 4),
        ("cand_n16_b512_sw64_np2", 16, 512, 64, 2),
        ("cand_n16_b128_sw32_np4", 16, 128, 32, 4),
    ]

    def _mk(n_tile, blk, sw, np_):
        def _call():
            rc = lib.launch_hoisted_simt_gemm_bf16(
                m, n_tile, blk, sw, np_, n, k,
                a.data_ptr(), b_row.data_ptr(), c.data_ptr(), stream,
            )
            if rc:
                raise RuntimeError(f"launch_hoisted_simt_gemm_bf16 returned {rc}")
            return c
        return _call

    fns = {"native": native_fn}
    for cname, nt, blk, sw, np_ in configs:
        fns[cname] = _mk(nt, blk, sw, np_)

    with torch.no_grad():
        ref = torch.matmul(a.float(), b_row.t().float()).to(torch.bfloat16)
        nat_out = native_fn()
        nat_diff = float((nat_out.float() - ref.float()).abs().max().item())
        prec = {}
        for name, fn in fns.items():
            c.zero_()
            res_t = fn()
            diff = float((res_t.float() - ref.float()).abs().max().item())
            ok = bool(torch.allclose(res_t.float(), ref.float(), atol=1.6e-2, rtol=1.6e-2))
            prec[name] = {
                "precision_ok": ok,
                "max_abs_diff": round(diff, 6),
                "native_max_abs_diff": round(nat_diff, 6),
            }

    def prep():
        flush.fill_(1.0)
        torch.cuda.synchronize()

    traced = profile(fns, 25, prepare=prep)
    timing = {}
    for name, trials in traced.items():
        med, samples, typ = representative(trials)
        timing[name] = {
            "median_us": round(med, 3),
            "samples_us": [round(float(v), 3) for v in samples],
            "trace": typ,
        }
    return prec, timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    import flash_attn
    import torch

    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(98990)

    flush = torch.empty(16 * 1024 * 1024, dtype=torch.float32, device="cuda")
    native_ops = resolve_native_ops(torch)

    with gzip.open(args.plans, "rt", encoding="utf8") as stream:
        plans = json.load(stream)

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        lib = compile_eval_lib(Path(tmp))
        for case in plans["cases"]:
            fam = case["family"]
            if fam == "packed_paged_online":
                prec, timing = eval_paged_kv(case, lib, flush, flash_attn)
            elif fam == "d2d_copy":
                prec, timing = eval_d2d_copy(case, lib, flush)
            elif fam == "dense_gemm":
                prec, timing = eval_hoisted_gemm(case, lib, flush)
            elif fam == "rms_norm":
                prec, timing, _, _ = eval_rms_norm_ext(case, lib, native_ops["rms_norm"], flush)
            else:
                raise ValueError(f"Unknown family: {fam}")

            row = {
                "case_id": case["case_id"],
                "family": fam,
                "op": case["op"],
                "domain": case["domain"],
                "is_unseen": case["is_unseen"],
                "predicted_us": case["predicted_us"],
                "precision": prec,
                "timing": timing,
            }
            rows.append(row)
            t_summary = {k: v["median_us"] for k, v in timing.items()}
            p_ok = all(v["precision_ok"] for v in prec.values())
            print(f"[{case['case_id']:32s}] P={case['predicted_us']:6.3f} ok={p_ok} | T={t_summary}", flush=True)

    props = torch.cuda.get_device_properties(0)
    payload = {
        "round": "eval-98990",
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
