#!/usr/bin/env python3
"""Kunlunxin P800 (KL3 / XPU3) Deep C550/C600-Aligned Supplement Suite."""
import argparse
import json
import os
import subprocess
import time
from statistics import median
from typing import Any, Callable, Dict

import torch
import torch_plugin  # noqa: F401
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F


def bench_xpu(fn: Callable[[], Any], prewarm_ms: float = 200.0, rounds: int = 9) -> Dict[str, float]:
    fn()
    torch.cuda.synchronize()
    if prewarm_ms > 0:
        t0 = time.perf_counter()
        while (time.perf_counter() - t0) * 1000.0 < prewarm_ms:
            fn()
            torch.cuda.synchronize()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    p0 = time.perf_counter(); fn(); torch.cuda.synchronize()
    s_ms = max(0.005, (time.perf_counter() - p0) * 1000.0)
    k_b = 1 if s_ms >= 2.5 else min(16, max(4, int(8.0 / s_ms)))
    evs, walls = [], []
    for _ in range(rounds):
        torch.cuda.synchronize()
        w0 = time.perf_counter(); fn(); torch.cuda.synchronize()
        w_us = max(0.05, (time.perf_counter() - w0) * 1e6)
        walls.append(w_us)
        if k_b > 1:
            b0 = time.perf_counter()
            for _ in range(k_b): fn()
            torch.cuda.synchronize()
            bt = (time.perf_counter() - b0) * 1e6
            diff = max(0.05, (bt - w_us) / float(k_b - 1))
            am = max(0.05, bt / float(k_b))
            evs.append(min(am, diff) if diff > 0.2 * am else am)
        else:
            evs.append(w_us)
    s_ev = sorted(evs)
    return {
        "event_us": round(median(evs), 2),
        "p95_us": round(s_ev[min(len(s_ev) - 1, int(0.95 * len(s_ev)))], 2),
        "wall_us": round(median(walls), 2),
    }


def _bkcl_4prim_worker(rank: int, world_size: int, port: int, out_file: str):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    dev = torch.device(f"cuda:{rank}")

    sizes = [1024, 65536, 1048576, 4194304, 16777216, 67108864]
    res: Dict[str, Any] = {"AllReduce": {}, "AllGather": {}, "ReduceScatter": {}, "AllToAll": {}}

    for sz in sizes:
        nel = sz // 4
        # Ensure divisible by world_size (esp for world_size=6!)
        nel_div = (nel // world_size) * world_size
        eff_sz = nel_div * 4
        sl = nel_div // world_size
        buf = torch.full((nel_div,), float(rank + 1), device=dev, dtype=torch.float32)
        inp = torch.full((sl,), float(rank + 1), device=dev, dtype=torch.float32)
        out = torch.empty((nel_div,), device=dev, dtype=torch.float32)

        for op_name, fn, bus_mult in [
            ("AllReduce", lambda: dist.all_reduce(buf), 2.0 * (world_size - 1) / world_size),
            ("AllGather", lambda: dist.all_gather_into_tensor(out, inp), 1.0 * (world_size - 1) / world_size),
            ("ReduceScatter", lambda: dist.reduce_scatter_tensor(inp, out), 1.0 * (world_size - 1) / world_size),
            ("AllToAll", lambda: dist.all_to_all_single(out, buf), 1.0 * (world_size - 1) / world_size),
        ]:
            dist.barrier()
            for _ in range(6): fn()
            torch.cuda.synchronize()
            evs, walls = [], []
            k_ar = 6 if sz <= 4194304 else 2
            for _ in range(7):
                dist.barrier(); torch.cuda.synchronize()
                w0 = time.perf_counter(); fn(); torch.cuda.synchronize()
                walls.append((time.perf_counter() - w0) * 1e6)
                dist.barrier(); torch.cuda.synchronize()
                b0 = time.perf_counter()
                for _ in range(k_ar): fn()
                torch.cuda.synchronize()
                evs.append(max(0.1, (time.perf_counter() - b0) * 1e6 / float(k_ar)))
            if rank == 0:
                eu, wu = median(evs), median(walls)
                alg = eff_sz / (eu * 1e3)
                res[op_name][str(sz)] = {
                    "event_us": round(eu, 2),
                    "wall_us": round(wu, 2),
                    "algbw_gbs": round(alg, 2),
                    "busbw_gbs": round(alg * bus_mult, 2),
                }
        del buf, inp, out

    if world_size in (4, 8):
        ga = torch.randn((4096, 4096), device=dev, dtype=torch.float16)
        gb = torch.randn((4096, 4096), device=dev, dtype=torch.float16)
        gc = torch.empty_like(ga)
        ab = torch.ones((64 * 1024 * 1024) // 4, device=dev, dtype=torch.float32)
        sc = torch.cuda.Stream(device=dev)
        sg = torch.cuda.Stream(device=dev)
        for _ in range(4):
            dist.all_reduce(ab); torch.matmul(ga, gb, out=gc)
        torch.cuda.synchronize()
        gf_l, cf_l, sg_l, sa_l = [], [], [], []
        for _ in range(7):
            dist.barrier(); torch.cuda.synchronize()
            t0 = time.perf_counter(); torch.matmul(ga, gb, out=gc); torch.cuda.synchronize()
            sg_l.append((time.perf_counter() - t0) * 1e6)
            dist.barrier(); torch.cuda.synchronize()
            t0 = time.perf_counter(); dist.all_reduce(ab); torch.cuda.synchronize()
            sa_l.append((time.perf_counter() - t0) * 1e6)
            dist.barrier(); torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.cuda.stream(sg): torch.matmul(ga, gb, out=gc)
            with torch.cuda.stream(sc): dist.all_reduce(ab)
            sg.synchronize(); sc.synchronize()
            gf_l.append((time.perf_counter() - t0) * 1e6)
            dist.barrier(); torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.cuda.stream(sc): dist.all_reduce(ab)
            with torch.cuda.stream(sg): torch.matmul(ga, gb, out=gc)
            sc.synchronize(); sg.synchronize()
            cf_l.append((time.perf_counter() - t0) * 1e6)
        if rank == 0:
            res["overlap_dual_order"] = {
                "solo_gemm_us": round(median(sg_l), 2),
                "solo_ar64m_us": round(median(sa_l), 2),
                "gemm_first_join_us": round(median(gf_l), 2),
                "comm_first_join_us": round(median(cf_l), 2),
            }

    if rank == 0:
        with open(out_file, "w", encoding="utf-8") as fp:
            json.dump(res, fp, indent=2)
    dist.destroy_process_group()


def main():
    import sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/xuzc/reverse_calibrator/p800_deep_align.json")
    ap.add_argument("--bkcl-ws", type=int, default=0)
    ap.add_argument("--bkcl-port", type=int, default=29671)
    ap.add_argument("--bkcl-out", default="")
    args = ap.parse_args()
    if args.bkcl_ws > 0:
        mp.spawn(_bkcl_4prim_worker, args=(args.bkcl_ws, args.bkcl_port, args.bkcl_out), nprocs=args.bkcl_ws, join=True)
        return

    print("[PLAN] Kunlunxin P800 Deep C550/C600 Alignment Suite: ~95 pts, est ~60s", flush=True)
    torch.cuda.set_device(0)
    dev = torch.device("cuda:0")
    out: Dict[str, Any] = {}

    # 1. Full BF16 Square + Decode M + Misaligned Offset Check
    bf_sq, bf_dec = {}, {}
    for n in [512, 1024, 2048, 4096, 8192]:
        a = torch.randn((n, n), device=dev, dtype=torch.bfloat16)
        b = torch.randn((n, n), device=dev, dtype=torch.bfloat16)
        c = torch.empty_like(a)
        st = bench_xpu(lambda: torch.matmul(a, b, out=c), 120.0)
        st["event_tflops"] = round((2.0 * n ** 3) / (st["event_us"] * 1e6), 2)
        bf_sq[str(n)] = st
        del a, b, c
    w_bf = torch.randn((4096, 4096), device=dev, dtype=torch.bfloat16)
    for m in [1, 4, 16, 64, 256, 1024]:
        x_bf = torch.randn((m, 4096), device=dev, dtype=torch.bfloat16)
        y_bf = torch.empty((m, 4096), device=dev, dtype=torch.bfloat16)
        st = bench_xpu(lambda: torch.matmul(x_bf, w_bf, out=y_bf), 120.0)
        st["event_tflops"] = round((2.0 * m * 4096 * 4096) / (st["event_us"] * 1e6), 2)
        bf_dec[str(m)] = st
    del w_bf

    mis_res = {}
    base_buf = torch.randn(1024 * 1024 + 64, device=dev, dtype=torch.float16)
    b_1k = torch.randn((1024, 1024), device=dev, dtype=torch.float16)
    for off in [0, 1, 2, 4, 8]:
        try:
            a_sub = base_buf[off:off + 1024 * 1024].view(1024, 1024)
            st = bench_xpu(lambda a_sub=a_sub: torch.matmul(a_sub, b_1k), 60.0, 7)
            mis_res[str(off)] = {"ok": True, "event_us": st["event_us"], "tflops": round((2.0 * 1024 ** 3) / (st["event_us"] * 1e6), 2)}
        except Exception as exc:
            mis_res[str(off)] = {"ok": False, "error": str(exc)[:140]}
    del base_buf, b_1k
    out["bf16_and_misaligned_gemm"] = {"bf16_square": bf_sq, "bf16_decode_m": bf_dec, "fp16_1024_offset_elems": mis_res}

    # 1C: SFU 4-Domain Accuracy & Throughput (Native XDNN!)
    sfu_doms = []
    n_sfu = 1048576
    x_norm = torch.linspace(-3.0, 3.0, n_sfu, device=dev, dtype=torch.float32)
    x_lrg = torch.linspace(100.0, 100000.0, n_sfu, device=dev, dtype=torch.float32)
    x_sub = torch.full((n_sfu,), 1e-40, device=dev, dtype=torch.float32)
    x_nan = x_norm.clone(); x_nan[::4] = float("nan"); x_nan[1::4] = float("inf")
    for fn_name, torch_fn in [
        ("exp", torch.exp), ("exp2", torch.exp2), ("sin", torch.sin), ("cos", torch.cos),
        ("rsqrt", lambda z: torch.rsqrt(z.abs() + 1e-30)), ("tanh", torch.tanh),
    ]:
        sn = bench_xpu(lambda: torch_fn(x_norm), 30.0, 7)
        sl = bench_xpu(lambda: torch_fn(x_lrg), 30.0, 7)
        ss = bench_xpu(lambda: torch_fn(x_sub), 30.0, 7)
        sx = bench_xpu(lambda: torch_fn(x_nan), 30.0, 7)
        yn_err = float((torch_fn(x_norm).cpu().to(torch.float64) - torch_fn(x_norm.cpu().to(torch.float64))).nan_to_num(0.0).abs().max().item())
        yl_err = float((torch_fn(x_lrg).cpu().to(torch.float64) - torch_fn(x_lrg.cpu().to(torch.float64))).nan_to_num(0.0).abs().max().item()) if fn_name in ("sin", "cos", "tanh") else 0.0
        sfu_doms.append({
            "fn": fn_name,
            "norm_gs": round(n_sfu / (sn["event_us"] * 1e3), 2),
            "norm_err": yn_err,
            "large_gs": round(n_sfu / (sl["event_us"] * 1e3), 2),
            "large_err": yl_err,
            "sub_gs": round(n_sfu / (ss["event_us"] * 1e3), 2),
            "nan_gs": round(n_sfu / (sx["event_us"] * 1e3), 2),
        })
    out["sfu_4domains"] = sfu_doms
    del x_norm, x_lrg, x_sub, x_nan

    # 2.1: Native XDNN 96MiB L3 Cache Working-Set Scan (torch.sum & torch.add via Cluster->L3->HBM!) + Prewarm
    s0_1g = torch.randn((1024 * 1024 * 1024) // 4, device=dev, dtype=torch.float32)
    s1_1g = torch.randn((1024 * 1024 * 1024) // 4, device=dev, dtype=torch.float32)
    sd_1g = torch.empty_like(s0_1g)

    xdnn_l3_scan = []
    for w_kb in [512, 2048, 8192, 16384, 32768, 65536, 81920, 98304, 131072, 262144, 524288]:
        el = (w_kb * 1024) // 4
        sub = s0_1g[:el]
        st_r = bench_xpu(lambda sub=sub: torch.sum(sub), 40.0, 7)
        sub_b = s1_1g[:el]
        sub_o = sd_1g[:el]
        st_tri = bench_xpu(lambda sub=sub, sub_b=sub_b, sub_o=sub_o: torch.add(sub, sub_b, out=sub_o), 40.0, 7)
        xdnn_l3_scan.append({
            "ws_kib": w_kb,
            "sum_read_gbs": round((w_kb * 1024.0) / (st_r["event_us"] * 1e3), 2),
            "add_2r1w_footprint_kib": 3 * w_kb,
            "add_2r1w_gbs": round((3.0 * w_kb * 1024.0) / (st_tri["event_us"] * 1e3), 2),
        })
    out["xdnn_l3_working_set_scan"] = xdnn_l3_scan

    prew = []
    for lbl, b_sz in [("16MiB", 16 * 1024 * 1024), ("256MiB", 256 * 1024 * 1024), ("1GiB", 1024 * 1024 * 1024)]:
        el = b_sz // 4
        sd_1g[:256].copy_(s0_1g[:256]); torch.cuda.synchronize()
        time.sleep(1.5)
        w0 = time.perf_counter(); sd_1g[:el].copy_(s0_1g[:el]); torch.cuda.synchronize()
        c_us = max(0.5, (time.perf_counter() - w0) * 1e6)
        w_st = bench_xpu(lambda el=el: sd_1g[:el].copy_(s0_1g[:el]), 200.0, 7)
        prew.append({
            "size": lbl,
            "cold_0ms_copy_gbs": round((2.0 * b_sz) / (c_us * 1e3), 2),
            "warm_200ms_copy_gbs": round((2.0 * b_sz) / (w_st["event_us"] * 1e3), 2),
        })
    out["prewarm_sensitivity"] = prew

    wo_tbl = {}
    b64m = s0_1g[:(64 * 1024 * 1024) // 4 + 64].view(torch.uint8)
    d64m = sd_1g[:(64 * 1024 * 1024) // 4 + 64].view(torch.uint8)
    sz64 = 64 * 1024 * 1024
    for off_b in [0, 4, 16, 32, 64]:
        st = bench_xpu(lambda off_b=off_b: d64m[off_b:off_b + sz64].copy_(b64m[off_b:off_b + sz64]), 40.0, 7)
        wo_tbl[str(off_b)] = round((2.0 * sz64) / (st["event_us"] * 1e3), 2)
    out["copy_64mib_offset_gbs"] = wo_tbl
    del s0_1g, s1_1g, sd_1g
    torch.cuda.empty_cache()

    # 3A: Multi-Size DMA & Dual-Order Overlap
    max_el = (64 * 1024 * 1024) // 4
    hp0 = torch.empty(max_el, dtype=torch.float32, pin_memory=True)
    hp1 = torch.empty(max_el, dtype=torch.float32, pin_memory=True)
    dx0 = torch.empty(max_el, dtype=torch.float32, device=dev)
    dx1 = torch.empty(max_el, dtype=torch.float32, device=dev)
    ga = torch.randn((4096, 4096), device=dev, dtype=torch.float16)
    gb = torch.randn((4096, 4096), device=dev, dtype=torch.float16)
    gc = torch.empty_like(ga)
    st0, st1 = torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev)
    dma_tbl = {}
    for b_sz in [4096, 1048576, 4194304, 16777216, 67108864]:
        el = b_sz // 4
        h2d = bench_xpu(lambda el=el: dx0[:el].copy_(hp0[:el], non_blocking=False), 30.0, 7)
        d2h = bench_xpu(lambda el=el: hp1[:el].copy_(dx0[:el], non_blocking=False), 30.0, 7)
        d2d = bench_xpu(lambda el=el: dx1[:el].copy_(dx0[:el], non_blocking=False), 30.0, 7)
        bi_a, hg_a, hg_b, dg_a = [], [], [], []
        for _ in range(7):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.cuda.stream(st0): dx0[:el].copy_(hp0[:el], non_blocking=True)
            with torch.cuda.stream(st1): hp1[:el].copy_(dx1[:el], non_blocking=True)
            st0.synchronize(); st1.synchronize()
            bi_a.append((time.perf_counter() - t0) * 1e6)
            if b_sz in (4194304, 67108864):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.cuda.stream(st0): dx0[:el].copy_(hp0[:el], non_blocking=True)
                with torch.cuda.stream(st1): torch.matmul(ga, gb, out=gc)
                st0.synchronize(); st1.synchronize()
                hg_a.append((time.perf_counter() - t0) * 1e6)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.cuda.stream(st1): torch.matmul(ga, gb, out=gc)
                with torch.cuda.stream(st0): dx0[:el].copy_(hp0[:el], non_blocking=True)
                st1.synchronize(); st0.synchronize()
                hg_b.append((time.perf_counter() - t0) * 1e6)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.cuda.stream(st0): dx1[:el].copy_(dx0[:el], non_blocking=True)
                with torch.cuda.stream(st1): torch.matmul(ga, gb, out=gc)
                st0.synchronize(); st1.synchronize()
                dg_a.append((time.perf_counter() - t0) * 1e6)
        entry: Dict[str, Any] = {
            "h2d_ms": round(h2d["wall_us"] / 1000.0, 4),
            "d2h_ms": round(d2h["wall_us"] / 1000.0, 4),
            "d2d_ms": round(d2d["event_us"] / 1000.0, 4),
            "bidir_ms": round(median(bi_a) / 1000.0, 4),
        }
        if hg_a:
            entry["h2d_plus_gemm4096_dma_first_ms"] = round(median(hg_a) / 1000.0, 4)
            entry["h2d_plus_gemm4096_gemm_first_ms"] = round(median(hg_b) / 1000.0, 4)
            entry["d2d_plus_gemm4096_ms"] = round(median(dg_a) / 1000.0, 4)
        dma_tbl[str(b_sz)] = entry
    out["dma_multisize_and_overlap"] = dma_tbl
    del hp0, hp1, dx0, dx1, ga, gb, gc

    # 5.1: Full 13-Step Bucket Ladder (B = 1..4096 via XDNN scatter_add_)
    abins = torch.zeros(65536, device=dev, dtype=torch.float32)
    asrc = torch.ones(1048576, device=dev, dtype=torch.float32)
    at13 = {}
    for p in range(13):
        B = 1 << p
        nel = 262144 if B <= 16 else 1048576
        b_ix = torch.randint(0, B, (nel,), device=dev, dtype=torch.int64)
        st = bench_xpu(lambda b_ix=b_ix, nel=nel: abins.scatter_add_(0, b_ix, asrc[:nel]), 20.0, 5)
        at13[str(B)] = round(nel / (st["event_us"] * 1e3), 4)
        del b_ix
    out["atomic_13bucket_gops"] = at13
    del abins, asrc

    # 6.2 & 6.3: Extra Operators, Row Sum Width Scan, Conv3x3 & Resample
    n4m = 4 * 1048576
    xa = torch.randn(n4m, device=dev, dtype=torch.float32)
    xb = torch.randn(n4m, device=dev, dtype=torch.float32)
    xo = torch.empty_like(xa)
    add_st = bench_xpu(lambda: torch.add(xa, xb, out=xo), 80.0)
    mul_st = bench_xpu(lambda: torch.mul(xa, xb, out=xo), 80.0)
    tp1k = torch.randn((1024, 1024), device=dev, dtype=torch.float32)
    tp1k_o = torch.empty_like(tp1k)
    s_tp1k = bench_xpu(lambda: tp1k_o.copy_(tp1k.t()), 60.0)
    del xa, xb, xo, tp1k, tp1k_o

    w_scan = {}
    for wv in [1023, 1024, 1025, 4095, 4096, 4097, 16384, 65536]:
        rx = torch.randn((128, wv), device=dev, dtype=torch.float32)
        w_scan[str(wv)] = bench_xpu(lambda rx=rx: torch.sum(rx, dim=-1), 30.0, 7)["event_us"]
        del rx

    x_img = torch.randn((1, 8, 128, 128), device=dev, dtype=torch.float32)
    w_cv = torch.randn((8, 8, 3, 3), device=dev, dtype=torch.float32)
    conv_r = {}
    for sv in [1, 2]:
        c_d = bench_xpu(lambda sv=sv: F.conv2d(x_img, w_cv, stride=sv, padding=1), 40.0)
        c_p = bench_xpu(lambda sv=sv: F.unfold(x_img, 3, padding=1, stride=sv), 40.0)
        unf = F.unfold(x_img, 3, padding=1, stride=sv)
        wm = w_cv.view(8, -1)
        c_m = bench_xpu(lambda: torch.matmul(wm, unf), 40.0)
        conv_r[f"stride_{sv}"] = {
            "pack_only_ms": round(c_p["event_us"] / 1000.0, 4),
            "packed_gemm_ms": round(c_m["event_us"] / 1000.0, 4),
            "native_conv2d_ms": round(c_d["event_us"] / 1000.0, 4),
        }
    out["m6_extra"] = {
        "add_4x1m": add_st,
        "mul_4x1m": mul_st,
        "transpose_1024_aten": s_tp1k,
        "row_sum_width_scan_us": w_scan,
        "conv3x3": conv_r,
        "up_nearest_2x_4x_ms": [
            round(bench_xpu(lambda: F.interpolate(x_img, scale_factor=2, mode="nearest"), 30.0)["event_us"] / 1000.0, 4),
            round(bench_xpu(lambda: F.interpolate(x_img, scale_factor=4, mode="nearest"), 30.0)["event_us"] / 1000.0, 4),
        ],
        "up_bilinear_2x_4x_ms": [
            round(bench_xpu(lambda: F.interpolate(x_img, scale_factor=2, mode="bilinear", align_corners=False), 30.0)["event_us"] / 1000.0, 4),
            round(bench_xpu(lambda: F.interpolate(x_img, scale_factor=4, mode="bilinear", align_corners=False), 30.0)["event_us"] / 1000.0, 4),
        ],
    }
    del x_img, w_cv
    torch.cuda.empty_cache()

    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)

    # 4.3: 4-Primitive BKCL Collectives across 4-XPU (all-XL clique!), 6-XPU (cross-SYS!), and 8-XPU (full node!)
    out["bkcl_4primitives"] = {}
    cnt = torch.cuda.device_count()
    for ws, port in [(4, 29671), (6, 29672), (8, 29673)]:
        if cnt >= ws:
            tmp = f"{args.out}.bkcl{ws}.tmp"
            cp = subprocess.run([sys.executable, os.path.abspath(__file__), "--bkcl-ws", str(ws), "--bkcl-port", str(port), "--bkcl-out", tmp], timeout=150)
            if cp.returncode == 0 and os.path.exists(tmp):
                with open(tmp, "r", encoding="utf-8") as fp:
                    out["bkcl_4primitives"][f"{ws}xpu"] = json.load(fp)
                os.remove(tmp)
                with open(args.out, "w", encoding="utf-8") as fp:
                    json.dump(out, fp, indent=2)

    print(f"[DONE] Saved Kunlunxin P800 Deep Alignment -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
