#!/usr/bin/env python3
"""Alibaba T-Head PPU-ZW810E Deep Alignment Python Suite (Dual-Card Power, BF16 Full GEMM, 4-Primitive PCCL, DMA Overlap, Conv/Resample)."""
import argparse
import json
import os
import subprocess
import threading
import time
from statistics import median
from typing import Any, Callable, Dict

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F


def bench_op(fn: Callable[[], Any], prewarm_ms: float = 200.0, rounds: int = 9) -> Dict[str, float]:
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
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    evs, walls = [], []
    for _ in range(rounds):
        torch.cuda.synchronize()
        w0 = time.perf_counter()
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        w1 = time.perf_counter()
        evs.append(e0.elapsed_time(e1) * 1000.0)
        walls.append((w1 - w0) * 1e6)
    s_ev = sorted(evs)
    return {
        "event_us": round(median(evs), 2),
        "p95_us": round(s_ev[min(len(s_ev) - 1, int(0.95 * len(s_ev)))], 2),
        "wall_us": round(median(walls), 2),
    }


def _pccl_4prim_worker(rank: int, world_size: int, port: int, out_file: str):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    dev = torch.device(f"cuda:{rank}")

    sizes = [1024, 65536, 1048576, 4194304, 16777216, 67108864, 268435456]
    res: Dict[str, Any] = {"AllReduce": {}, "AllGather": {}, "ReduceScatter": {}, "AllToAll": {}}

    for sz in sizes:
        nel = sz // 4
        # 1) AllReduce
        buf = torch.full((nel,), float(rank + 1), device=dev, dtype=torch.float32)
        for _ in range(8):
            dist.all_reduce(buf)
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        evs, walls = [], []
        for _ in range(7):
            dist.barrier()
            torch.cuda.synchronize()
            w0 = time.perf_counter()
            e0.record(); dist.all_reduce(buf); e1.record()
            torch.cuda.synchronize()
            walls.append((time.perf_counter() - w0) * 1e6)
            evs.append(e0.elapsed_time(e1) * 1000.0)
        if rank == 0:
            eu, wu = median(evs), median(walls)
            alg = sz / (eu * 1e3)
            res["AllReduce"][str(sz)] = {"event_us": round(eu, 2), "wall_us": round(wu, 2), "algbw_gbs": round(alg, 2), "busbw_gbs": round(alg * 2 * (world_size - 1) / world_size, 2)}
        del buf

        # 2) AllGather (total output per rank = sz)
        sl = nel // world_size
        inp = torch.full((sl,), float(rank + 1), device=dev, dtype=torch.float32)
        out = torch.empty((nel,), device=dev, dtype=torch.float32)
        for _ in range(8):
            dist.all_gather_into_tensor(out, inp)
        torch.cuda.synchronize()
        evs, walls = [], []
        for _ in range(7):
            dist.barrier(); torch.cuda.synchronize()
            w0 = time.perf_counter()
            e0.record(); dist.all_gather_into_tensor(out, inp); e1.record()
            torch.cuda.synchronize()
            walls.append((time.perf_counter() - w0) * 1e6)
            evs.append(e0.elapsed_time(e1) * 1000.0)
        if rank == 0:
            eu = median(evs)
            alg = sz / (eu * 1e3)
            res["AllGather"][str(sz)] = {"event_us": round(eu, 2), "algbw_gbs": round(alg, 2), "busbw_gbs": round(alg * (world_size - 1) / world_size, 2)}

        # 3) ReduceScatter (total input per rank = sz)
        for _ in range(8):
            dist.reduce_scatter_tensor(inp, out)
        torch.cuda.synchronize()
        evs = []
        for _ in range(7):
            dist.barrier(); torch.cuda.synchronize()
            e0.record(); dist.reduce_scatter_tensor(inp, out); e1.record()
            torch.cuda.synchronize()
            evs.append(e0.elapsed_time(e1) * 1000.0)
        if rank == 0:
            eu = median(evs)
            alg = sz / (eu * 1e3)
            res["ReduceScatter"][str(sz)] = {"event_us": round(eu, 2), "algbw_gbs": round(alg, 2), "busbw_gbs": round(alg * (world_size - 1) / world_size, 2)}

        # 4) AllToAll (total per rank = sz)
        a_in = torch.randn((nel,), device=dev, dtype=torch.float32)
        a_out = torch.empty_like(a_in)
        for _ in range(8):
            dist.all_to_all_single(a_out, a_in)
        torch.cuda.synchronize()
        evs = []
        for _ in range(7):
            dist.barrier(); torch.cuda.synchronize()
            e0.record(); dist.all_to_all_single(a_out, a_in); e1.record()
            torch.cuda.synchronize()
            evs.append(e0.elapsed_time(e1) * 1000.0)
        if rank == 0:
            eu = median(evs)
            alg = sz / (eu * 1e3)
            res["AllToAll"][str(sz)] = {"event_us": round(eu, 2), "algbw_gbs": round(alg, 2), "busbw_gbs": round(alg * (world_size - 1) / world_size, 2)}
        del inp, out, a_in, a_out

    # Dual-order GEMM 4096^3 + 64MiB AllReduce overlap (gemm_first vs comm_first)
    ga = torch.randn((4096, 4096), device=dev, dtype=torch.float16)
    gb = torch.randn((4096, 4096), device=dev, dtype=torch.float16)
    gc = torch.empty((4096, 4096), device=dev, dtype=torch.float16)
    abuf = torch.ones((64 * 1024 * 1024) // 4, device=dev, dtype=torch.float32)
    sc = torch.cuda.Stream(device=dev)
    sg = torch.cuda.Stream(device=dev)
    for _ in range(5):
        dist.all_reduce(abuf); torch.matmul(ga, gb, out=gc)
    torch.cuda.synchronize()
    gf_list, cf_list, solo_g, solo_a = [], [], [], []
    for _ in range(7):
        dist.barrier(); torch.cuda.synchronize()
        t0 = time.perf_counter(); torch.matmul(ga, gb, out=gc); torch.cuda.synchronize()
        solo_g.append((time.perf_counter() - t0) * 1e6)
        dist.barrier(); torch.cuda.synchronize()
        t0 = time.perf_counter(); dist.all_reduce(abuf); torch.cuda.synchronize()
        solo_a.append((time.perf_counter() - t0) * 1e6)
        dist.barrier(); torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.cuda.stream(sg): torch.matmul(ga, gb, out=gc)
        with torch.cuda.stream(sc): dist.all_reduce(abuf)
        sg.synchronize(); sc.synchronize()
        gf_list.append((time.perf_counter() - t0) * 1e6)
        dist.barrier(); torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.cuda.stream(sc): dist.all_reduce(abuf)
        with torch.cuda.stream(sg): torch.matmul(ga, gb, out=gc)
        sc.synchronize(); sg.synchronize()
        cf_list.append((time.perf_counter() - t0) * 1e6)
    if rank == 0:
        res["overlap_dual_order"] = {
            "solo_gemm_us": round(median(solo_g), 2),
            "solo_ar64m_us": round(median(solo_a), 2),
            "gemm_first_join_us": round(median(gf_list), 2),
            "comm_first_join_us": round(median(cf_list), 2),
        }
        with open(out_file, "w", encoding="utf-8") as fp:
            json.dump(res, fp, indent=2)
    dist.destroy_process_group()


def main():
    import sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/xuzc/reverse_calibrator/ppu_deep_py_results.json")
    ap.add_argument("--pccl-worker", action="store_true")
    ap.add_argument("--pccl-out", default="")
    args = ap.parse_args()
    if args.pccl_worker:
        mp.spawn(_pccl_4prim_worker, args=(2, 29631, args.pccl_out), nprocs=2, join=True)
        return

    print("[PLAN] PPU Deep Python Alignment Suite: ~55 pts, est ~30s", flush=True)
    torch.cuda.set_device(0)
    dev0 = torch.device("cuda:0")
    out: Dict[str, Any] = {}

    # 0. Serial Numbers & Dual-Card Power Coupling Check
    try:
        sn_out = subprocess.check_output(["ppu-smi", "-q"], text=True, stderr=subprocess.DEVNULL)
        sns = [ln.strip() for ln in sn_out.splitlines() if any(k in ln for k in ["PPU 0000", "Serial Number", "Power Limit"])]
        out["board_serial_check"] = sns[:16]
    except Exception:
        out["board_serial_check"] = []

    if torch.cuda.device_count() >= 2:
        a0 = torch.randn((8192, 8192), device="cuda:0", dtype=torch.float16)
        b0 = torch.randn((8192, 8192), device="cuda:0", dtype=torch.float16)
        c0 = torch.empty_like(a0)
        a1 = torch.randn((8192, 8192), device="cuda:1", dtype=torch.float16)
        b1 = torch.randn((8192, 8192), device="cuda:1", dtype=torch.float16)
        c1 = torch.empty_like(a1)
        pwr_samples = []
        stop = False
        def poll():
            while not stop:
                try:
                    s = subprocess.check_output(["/usr/local/PPU_SDK/CUDA_SDK/bin/nvidia-smi", "--query-gpu=index,power.draw,temperature.gpu,clocks.current.sm", "--format=csv,noheader,nounits"], text=True)
                    pwr_samples.append(s.strip())
                except Exception:
                    pass
                time.sleep(0.35)
        th = threading.Thread(target=poll, daemon=True); th.start()
        t_s = time.perf_counter()
        iters = 0
        while time.perf_counter() - t_s < 3.5:
            torch.matmul(a0, b0, out=c0)
            torch.matmul(a1, b1, out=c1)
            torch.cuda.synchronize("cuda:0"); torch.cuda.synchronize("cuda:1")
            iters += 1
        dur = time.perf_counter() - t_s
        stop = True; th.join()
        out["dual_card_simultaneous_8192_fp16"] = {
            "per_card_wall_tflops": round((iters * 2.0 * 8192 ** 3) / (dur * 1e12), 2),
            "smi_samples": pwr_samples[-4:],
        }
        del a0, b0, c0, a1, b1, c1
        torch.cuda.empty_cache()

    # 1 & 6.1: Full BF16 Square + Decode M Sweep + 3s Steady
    bf16_sq, bf16_dec = {}, {}
    for n in [512, 1024, 2048, 4096, 8192]:
        a = torch.randn((n, n), device=dev0, dtype=torch.bfloat16)
        b = torch.randn((n, n), device=dev0, dtype=torch.bfloat16)
        c = torch.empty_like(a)
        st = bench_op(lambda: torch.matmul(a, b, out=c), prewarm_ms=150.0)
        st["event_tflops"] = round((2.0 * n ** 3) / (st["event_us"] * 1e6), 2)
        bf16_sq[str(n)] = st
        del a, b, c
    w_bf = torch.randn((4096, 4096), device=dev0, dtype=torch.bfloat16)
    for m in [1, 4, 16, 64, 256, 1024]:
        x_bf = torch.randn((m, 4096), device=dev0, dtype=torch.bfloat16)
        y_bf = torch.empty((m, 4096), device=dev0, dtype=torch.bfloat16)
        st = bench_op(lambda: torch.matmul(x_bf, w_bf, out=y_bf), prewarm_ms=150.0)
        st["event_tflops"] = round((2.0 * m * 4096 * 4096) / (st["event_us"] * 1e6), 2)
        bf16_dec[str(m)] = st
    del w_bf
    out["bf16_gemm_full"] = {"square": bf16_sq, "decode_m": bf16_dec}

    # 3A: Multi-Size DMA & Dual-Order Overlap
    max_el = (64 * 1024 * 1024) // 4
    hp0 = torch.empty(max_el, dtype=torch.float32, pin_memory=True)
    hp1 = torch.empty(max_el, dtype=torch.float32, pin_memory=True)
    dx0 = torch.empty(max_el, dtype=torch.float32, device=dev0)
    dx1 = torch.empty(max_el, dtype=torch.float32, device=dev0)
    fma_x = torch.randn(16 * 1048576, device=dev0, dtype=torch.float32)
    s0, s1 = torch.cuda.Stream(device=dev0), torch.cuda.Stream(device=dev0)
    dma_tbl = {}
    for b_sz in [4096, 1048576, 4194304, 16777216, 67108864]:
        el = b_sz // 4
        h2d = bench_op(lambda el=el: dx0[:el].copy_(hp0[:el], non_blocking=False), prewarm_ms=40.0, rounds=7)
        d2h = bench_op(lambda el=el: hp1[:el].copy_(dx0[:el], non_blocking=False), prewarm_ms=40.0, rounds=7)
        d2d = bench_op(lambda el=el: dx1[:el].copy_(dx0[:el], non_blocking=False), prewarm_ms=40.0, rounds=7)
        bi_a, bi_b = [], []
        for _ in range(7):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.cuda.stream(s0): dx0[:el].copy_(hp0[:el], non_blocking=True)
            with torch.cuda.stream(s1): hp1[:el].copy_(dx1[:el], non_blocking=True)
            s0.synchronize(); s1.synchronize()
            bi_a.append((time.perf_counter() - t0) * 1e6)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.cuda.stream(s1): hp1[:el].copy_(dx1[:el], non_blocking=True)
            with torch.cuda.stream(s0): dx0[:el].copy_(hp0[:el], non_blocking=True)
            s0.synchronize(); s1.synchronize()
            bi_b.append((time.perf_counter() - t0) * 1e6)
        dma_tbl[str(b_sz)] = {
            "h2d_ms": round(h2d["wall_us"] / 1000.0, 4),
            "d2h_ms": round(d2h["wall_us"] / 1000.0, 4),
            "d2d_ms": round(d2d["event_us"] / 1000.0, 4),
            "bidir_h2d_first_ms": round(median(bi_a) / 1000.0, 4),
            "bidir_d2h_first_ms": round(median(bi_b) / 1000.0, 4),
        }
    out["dma_multisize_table"] = dma_tbl
    del hp0, hp1, dx0, dx1, fma_x

    # 6.3A: 3x3 Conv (im2col+matmul vs conv2d) & Spatial Resampling
    x_img = torch.randn((1, 8, 128, 128), device=dev0, dtype=torch.float32)
    w_conv = torch.randn((8, 8, 3, 3), device=dev0, dtype=torch.float32)
    conv_res = {}
    for st_v in [1, 2]:
        c_dir = bench_op(lambda st_v=st_v: F.conv2d(x_img, w_conv, stride=st_v, padding=1), prewarm_ms=60.0)
        c_pack = bench_op(lambda st_v=st_v: F.unfold(x_img, 3, padding=1, stride=st_v), prewarm_ms=60.0)
        unf = F.unfold(x_img, 3, padding=1, stride=st_v)
        wm = w_conv.view(8, -1)
        c_mm = bench_op(lambda: torch.matmul(wm, unf), prewarm_ms=60.0)
        c_tot = bench_op(lambda st_v=st_v: torch.matmul(wm, F.unfold(x_img, 3, padding=1, stride=st_v)), prewarm_ms=60.0)
        conv_res[f"stride_{st_v}"] = {
            "pack_only_ms": round(c_pack["event_us"] / 1000.0, 4),
            "packed_gemm_ms": round(c_mm["event_us"] / 1000.0, 4),
            "pack_plus_gemm_ms": round(c_tot["event_us"] / 1000.0, 4),
            "native_conv2d_ms": round(c_dir["event_us"] / 1000.0, 4),
        }
    out["conv3x3_and_resample"] = {
        "conv3x3": conv_res,
        "up_nearest_2x_4x_ms": [
            round(bench_op(lambda: F.interpolate(x_img, scale_factor=2, mode="nearest"), 40.0)["event_us"] / 1000.0, 4),
            round(bench_op(lambda: F.interpolate(x_img, scale_factor=4, mode="nearest"), 40.0)["event_us"] / 1000.0, 4),
        ],
        "up_bilinear_2x_4x_ms": [
            round(bench_op(lambda: F.interpolate(x_img, scale_factor=2, mode="bilinear", align_corners=False), 40.0)["event_us"] / 1000.0, 4),
            round(bench_op(lambda: F.interpolate(x_img, scale_factor=4, mode="bilinear", align_corners=False), 40.0)["event_us"] / 1000.0, 4),
        ],
        "down_avg_2x_4x_ms": [
            round(bench_op(lambda: F.avg_pool2d(x_img, 2), 40.0)["event_us"] / 1000.0, 4),
            round(bench_op(lambda: F.avg_pool2d(x_img, 4), 40.0)["event_us"] / 1000.0, 4),
        ],
        "down_max_2x_4x_ms": [
            round(bench_op(lambda: F.max_pool2d(x_img, 2), 40.0)["event_us"] / 1000.0, 4),
            round(bench_op(lambda: F.max_pool2d(x_img, 4), 40.0)["event_us"] / 1000.0, 4),
        ],
    }

    if torch.cuda.device_count() >= 2:
        tmp_p = f"{args.out}.pccl.tmp"
        cp = subprocess.run([sys.executable, os.path.abspath(__file__), "--pccl-worker", "--pccl-out", tmp_p], timeout=120)
        if cp.returncode == 0 and os.path.exists(tmp_p):
            with open(tmp_p, "r", encoding="utf-8") as fp:
                out["pccl_4primitives_2gpu"] = json.load(fp)
            os.remove(tmp_p)

    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)
    print(f"[DONE] Saved PPU deep Python alignment -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
