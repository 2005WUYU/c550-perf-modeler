"""Independent synthetic C550 microprobes for pull-mode fusion, 2-hop gather, and deterministic split-reduction.

Round 98983: Pure synthetic shapes and kernels (no operator code or target holdout shapes).
Measures Kineto median device duration, MCPTI counters, compiled register/shared usage,
and strict numerical agreement against PyTorch reference results.
"""

import argparse
from datetime import datetime, timezone
import gzip
import json
import math
import socket
from pathlib import Path
from statistics import median

from operator_pmu_control import sample_pmu
from probe_trace_utils import profile, representative


def _setup_triton_kernels():
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def mono_1d_kernel(in_ptr, out_ptr, numel, VEC: tl.constexpr, ALU_DEPTH: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * (BLOCK * VEC) + tl.arange(0, BLOCK * VEC)
        mask = offs < numel
        x = tl.load(in_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = x
        if ALU_DEPTH >= 1:
            y = y * 1.0001 + 0.0002
        if ALU_DEPTH >= 4:
            y = (y * 0.9997 - 0.0003) * 1.0005 + 0.0001
        if ALU_DEPTH >= 12:
            y = (y * 1.0002 + 0.0004) * 0.9998 - 0.0002
            y = (y * 1.0003 - 0.0001) * 0.9999 + 0.0003
            y = (y * 0.9996 + 0.0005) * 1.0004 - 0.0004
        tl.store(out_ptr + offs, y.to(tl.bfloat16), mask=mask)

    @triton.jit
    def combo_2way_kernel(in0_ptr, in1_ptr, out0_ptr, out1_ptr, n0, n1, VEC: tl.constexpr, ALU_DEPTH: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        step = BLOCK * VEC
        g0 = tl.cdiv(n0, step)
        if pid < g0:
            offs = pid * step + tl.arange(0, BLOCK * VEC)
            mask = offs < n0
            x = tl.load(in0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            y = x
            if ALU_DEPTH >= 1:
                y = y * 1.0001 + 0.0002
            if ALU_DEPTH >= 4:
                y = (y * 0.9997 - 0.0003) * 1.0005 + 0.0001
            if ALU_DEPTH >= 12:
                y = (y * 1.0002 + 0.0004) * 0.9998 - 0.0002
                y = (y * 1.0003 - 0.0001) * 0.9999 + 0.0003
                y = (y * 0.9996 + 0.0005) * 1.0004 - 0.0004
            tl.store(out0_ptr + offs, y.to(tl.bfloat16), mask=mask)
        else:
            p1 = pid - g0
            offs = p1 * step + tl.arange(0, BLOCK * VEC)
            mask = offs < n1
            x = tl.load(in1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            y = x
            if ALU_DEPTH >= 1:
                y = y * 1.0001 + 0.0002
            if ALU_DEPTH >= 4:
                y = (y * 0.9997 - 0.0003) * 1.0005 + 0.0001
            if ALU_DEPTH >= 12:
                y = (y * 1.0002 + 0.0004) * 0.9998 - 0.0002
                y = (y * 1.0003 - 0.0001) * 0.9999 + 0.0003
                y = (y * 0.9996 + 0.0005) * 1.0004 - 0.0004
            tl.store(out1_ptr + offs, y.to(tl.bfloat16), mask=mask)

    @triton.jit
    def two_hop_gather_kernel(idx_ptr, table_ptr, out0_ptr, out1_ptr,
                              n_rows, cols, idx_stride0, table_rows, table_stride,
                              HOPS: tl.constexpr, VEC: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * (BLOCK * VEC) + tl.arange(0, BLOCK * VEC)
        total = n_rows * cols
        mask = offs < total
        r = offs // cols
        c = offs % cols
        row0 = tl.load(idx_ptr + r, mask=mask, other=0)
        row0 = tl.where(row0 < 0, row0 + table_rows, row0)
        if HOPS == 1:
            v0 = tl.load(table_ptr + row0 * table_stride + c, mask=mask, other=0.0)
            v1 = tl.load(table_ptr + row0 * table_stride + cols + c, mask=mask, other=0.0)
        else:
            row1 = tl.load(idx_ptr + idx_stride0 + r, mask=mask, other=0)
            row2 = tl.load(idx_ptr + 2 * idx_stride0 + r, mask=mask, other=0)
            row1 = tl.where(row1 < 0, row1 + table_rows, row1)
            row2 = tl.where(row2 < 0, row2 + table_rows, row2)
            mod = c % 3
            front = c < (cols - 4)
            sel = tl.where((mod == 2) & front, row2, tl.where((mod == 1) & front, row1, row0))
            v0 = tl.load(table_ptr + sel * table_stride + c, mask=mask, other=0.0)
            v1 = tl.load(table_ptr + sel * table_stride + cols + c, mask=mask, other=0.0)
        tl.store(out0_ptr + offs, v0, mask=mask)
        tl.store(out1_ptr + offs, v1, mask=mask)

    @triton.jit
    def split_reduce_stage1_kernel(
        x_ptr, partial_val_ptr, partial_idx_ptr,
        R, SPLIT: tl.constexpr, MODE: tl.constexpr, BLOCK: tl.constexpr,
    ):
        # MODE: 0 = sum, 1 = amax, 2 = argmax
        pid = tl.program_id(0)
        b = pid // SPLIT
        s = pid % SPLIT
        chunk = tl.cdiv(R, SPLIT)
        start = s * chunk
        end = tl.minimum(R, start + chunk)
        row_base = b * R

        lane_offs = tl.arange(0, BLOCK)
        if MODE == 0:
            acc = tl.zeros([BLOCK], dtype=tl.float32)
            cur = start
            while cur < end:
                idx = cur + lane_offs
                mask = idx < end
                v = tl.load(x_ptr + row_base + idx, mask=mask, other=0.0).to(tl.float32)
                acc += v
                cur += BLOCK
            out_v = tl.sum(acc, axis=0)
            tl.store(partial_val_ptr + b * SPLIT + s, out_v)
        elif MODE == 1:
            acc = tl.full([BLOCK], -float("inf"), dtype=tl.float32)
            cur = start
            while cur < end:
                idx = cur + lane_offs
                mask = idx < end
                v = tl.load(x_ptr + row_base + idx, mask=mask, other=-float("inf")).to(tl.float32)
                acc = tl.maximum(acc, v)
                cur += BLOCK
            out_v = tl.max(acc, axis=0)
            tl.store(partial_val_ptr + b * SPLIT + s, out_v)
        else:
            best_v = tl.full([BLOCK], -float("inf"), dtype=tl.float32)
            best_i = tl.full([BLOCK], 2147483647, dtype=tl.int32)
            cur = start
            while cur < end:
                idx = cur + lane_offs
                mask = idx < end
                v = tl.load(x_ptr + row_base + idx, mask=mask, other=-float("inf")).to(tl.float32)
                better = mask & ((v > best_v) | ((v == best_v) & (idx < best_i)))
                best_v = tl.where(better, v, best_v)
                best_i = tl.where(better, idx, best_i)
                cur += BLOCK
            win_val = tl.max(best_v, axis=0)
            tie_i = tl.where(best_v == win_val, best_i, 2147483647)
            win_idx = tl.min(tie_i, axis=0)
            tl.store(partial_val_ptr + b * SPLIT + s, win_val)
            tl.store(partial_idx_ptr + b * SPLIT + s, win_idx.to(tl.int64))

    @triton.jit
    def split_reduce_stage2_kernel(
        partial_val_ptr, partial_idx_ptr, out_ptr, R,
        SPLIT: tl.constexpr, MODE: tl.constexpr, IS_MEAN: tl.constexpr,
        OUT_BF16: tl.constexpr, BLOCK2: tl.constexpr,
    ):
        b = tl.program_id(0)
        offs = tl.arange(0, BLOCK2)
        mask = offs < SPLIT
        pv = tl.load(partial_val_ptr + b * SPLIT + offs, mask=mask,
                     other=0.0 if MODE == 0 else -float("inf")).to(tl.float32)
        if MODE == 0:
            res = tl.sum(pv, axis=0)
            if IS_MEAN:
                res = res / R
            tl.store(out_ptr + b, res.to(tl.bfloat16) if OUT_BF16 else res)
        elif MODE == 1:
            res = tl.max(pv, axis=0)
            tl.store(out_ptr + b, res.to(tl.bfloat16) if OUT_BF16 else res)
        else:
            pi = tl.load(partial_idx_ptr + b * SPLIT + offs, mask=mask, other=2147483647)
            win_val = tl.max(pv, axis=0)
            tie_i = tl.where(mask & (pv == win_val), pi, 2147483647)
            win_idx = tl.min(tie_i, axis=0)
            tl.store(out_ptr + b, win_idx.to(tl.int64))

    return {
        "mono_1d": mono_1d_kernel,
        "combo_2way": combo_2way_kernel,
        "two_hop_gather": two_hop_gather_kernel,
        "split_stage1": split_reduce_stage1_kernel,
        "split_stage2": split_reduce_stage2_kernel,
    }


def _compiled_info(compiled):
    try:
        shared = int(getattr(compiled.metadata, "shared", 0))
    except Exception:
        shared = 0
    return {
        "n_regs": int(getattr(compiled, "n_regs", 0) or 0),
        "shared": shared,
    }


def run_probe_1a(kernels):
    import torch
    flush = torch.empty(64 * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")

    def prep():
        flush.fill_(1.0)
        torch.cuda.synchronize()

    rows = []
    # Compare monolithic grid vs 2-way horizontal combo across grid sizes, block_threads, vec, alu_depth
    configs = [
        (g, blk, vec, depth)
        for g in (2, 8, 32, 104, 256, 512)
        for blk, vec, depth in ((512, 2, 4), (256, 4, 4), (512, 1, 1), (512, 2, 12))
    ]
    for g, blk, vec, depth in configs:
        numel = g * blk * vec
        n0 = (max(1, g // 4)) * blk * vec
        n1 = numel - n0
        x_m = torch.randn(numel, dtype=torch.bfloat16, device="cuda")
        y_m = torch.empty_like(x_m)
        x0 = x_m[:n0].contiguous()
        x1 = x_m[n0:].contiguous()
        y0 = torch.empty_like(x0)
        y1 = torch.empty_like(x1)

        def run_mono():
            kernels["mono_1d"][(g,)](x_m, y_m, numel, VEC=vec, ALU_DEPTH=depth, BLOCK=blk, num_warps=blk // 64)

        def run_combo():
            kernels["combo_2way"][(g,)](x0, x1, y0, y1, n0, n1, VEC=vec, ALU_DEPTH=depth, BLOCK=blk, num_warps=blk // 64)

        c_m = run_mono()
        c_c = run_combo()
        torch.cuda.synchronize()
        diff = float((y_m - torch.cat([y0, y1])).abs().max().item())

        tr = profile({"mono": run_mono, "combo": run_combo}, repeats=7, prepare=prep)
        med_m, samps_m, rep_m = representative(tr["mono"])
        med_c, samps_c, rep_c = representative(tr["combo"])

        pmu_c = None
        if g in (8, 104, 512) and depth == 4:
            pmu_c = sample_pmu(
                torch, run_combo, prep, 2,
                ("global_load_requests", "global_store_requests", "l2_read_transactions"),
            )["sdk_counts"]

        rows.append({
            "probe": "1A_combo_pointwise_grid",
            "grid": g,
            "block": blk,
            "vec": vec,
            "alu_depth": depth,
            "numel": numel,
            "max_diff_mono_vs_combo": diff,
            "mono_us": round(med_m, 3),
            "combo_us": round(med_c, 3),
            "delta_combo_minus_mono_us": round(med_c - med_m, 3),
            "mono_compiled": _compiled_info(c_m),
            "combo_compiled": _compiled_info(c_c),
            "mono_kineto_regs": rep_m[0]["details"].get("registers per thread"),
            "combo_kineto_regs": rep_c[0]["details"].get("registers per thread"),
            "combo_pmu": pmu_c,
        })
        print(f"[1A] g={g:3d} blk={blk} vec={vec} alu={depth:2d} | mono={med_m:6.3f} combo={med_c:6.3f} diff={med_c-med_m:+6.3f} | ok={diff==0.0}", flush=True)
    return rows


def run_probe_1b(kernels):
    import torch
    flush = torch.empty(64 * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")

    def prep():
        flush.fill_(1.0)
        torch.cuda.synchronize()

    rows = []
    for table_rows in (4096, 262144):
        table = torch.randn((table_rows, 128), dtype=torch.bfloat16, device="cuda")
        for n_rows, cols, hops in ((1, 64, 2), (8, 64, 2), (64, 64, 2), (256, 64, 2), (64, 64, 1)):
            idx_base = torch.randint(-8, table_rows, (3, 2049), dtype=torch.int64, device="cuda")
            idx = idx_base[:, :n_rows]
            # idx_base has stride [2049, 1], independent of target shapes
            out0 = torch.empty((n_rows, cols), dtype=torch.bfloat16, device="cuda")
            out1 = torch.empty((n_rows, cols), dtype=torch.bfloat16, device="cuda")
            vec = 1
            blk = 256
            grid = math.ceil((n_rows * cols) / (blk * vec))

            def run_g():
                kernels["two_hop_gather"][(grid,)](
                    idx_base, table, out0, out1,
                    n_rows, cols, 2049, table_rows, 128,
                    HOPS=hops, VEC=vec, BLOCK=blk, num_warps=blk // 64,
                )

            c_g = run_g()
            torch.cuda.synchronize()
            pos = torch.where(idx < 0, idx + table_rows, idx)
            em = torch.nn.functional.embedding(pos, table)
            if hops == 1:
                ref0 = em[0, :, :cols]
                ref1 = em[0, :, cols:cols * 2]
            else:
                mod = torch.arange(cols, device="cuda") % 3
                sel = torch.where((mod[None, :] == 2) & (torch.arange(cols, device="cuda")[None, :] < cols - 4), em[2, :, :cols],
                                  torch.where((mod[None, :] == 1) & (torch.arange(cols, device="cuda")[None, :] < cols - 4), em[1, :, :cols], em[0, :, :cols]))
                ref0 = sel
                sel1 = torch.where((mod[None, :] == 2) & (torch.arange(cols, device="cuda")[None, :] < cols - 4), em[2, :, cols:cols * 2],
                                   torch.where((mod[None, :] == 1) & (torch.arange(cols, device="cuda")[None, :] < cols - 4), em[1, :, cols:cols * 2], em[0, :, cols:cols * 2]))
                ref1 = sel1
            ok = bool(torch.equal(out0, ref0) and torch.equal(out1, ref1))

            tr = profile({"gather": run_g}, repeats=7, prepare=prep)
            med_g, _, rep_g = representative(tr["gather"])
            pmu_g = sample_pmu(
                torch, run_g, prep, 2,
                ("global_load_requests", "global_store_requests", "l2_read_transactions"),
            )["sdk_counts"]
            rows.append({
                "probe": "1B_two_hop_gather",
                "table_rows": table_rows,
                "rows": n_rows,
                "cols": cols,
                "hops": hops,
                "grid": grid,
                "block": blk,
                "exact_match": ok,
                "us": round(med_g, 3),
                "regs": rep_g[0]["details"].get("registers per thread"),
                "compiled": _compiled_info(c_g),
                "pmu": pmu_g,
            })
            print(f"[1B] tbl={table_rows:6d} r={n_rows:3d} c={cols} hops={hops} g={grid:3d} | us={med_g:6.3f} ok={ok} ldg={pmu_g.get('global_load_requests')}", flush=True)
    return rows


def run_probe_1c(kernels):
    import torch
    flush = torch.empty(64 * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")

    def prep():
        flush.fill_(1.0)
        torch.cuda.synchronize()

    rows = []
    # Synthetic shapes only (never vLLM exact shapes 151936/200000/etc.)
    suites = [
        ("bf16", torch.bfloat16, "sum", 0, False),
        ("bf16", torch.bfloat16, "argmax", 2, False),
        ("fp32", torch.float32, "argmax", 2, False),
        ("fp32", torch.float32, "amax", 1, False),
    ]
    for dt_name, dt, op_name, mode, is_mean in suites:
        for b in (1, 4):
            for r_dim in (16384, 65536, 131072, 262144):
                x = torch.randn((b, r_dim), dtype=dt, device="cuda")
                if mode == 2:
                    ref = x.argmax(-1)
                elif mode == 1:
                    ref = x.amax(-1)
                else:
                    ref = x.sum(-1)

                def run_native():
                    if mode == 2:
                        return x.argmax(-1)
                    if mode == 1:
                        return x.amax(-1)
                    return x.sum(-1)

                fns = {"native": run_native}
                split_configs = {}
                for sp in (1, 4, 16, 32, 64):
                    pv = torch.empty((b, sp), dtype=torch.float32, device="cuda")
                    pi = torch.empty((b, sp), dtype=torch.int64, device="cuda")
                    out = torch.empty((b,), dtype=torch.int64 if mode == 2 else dt, device="cuda")
                    blk = 256
                    blk2 = max(64, 1 << (sp - 1).bit_length())

                    def _make(sp=sp, pv=pv, pi=pi, out=out, blk=blk, blk2=blk2):
                        def _fn():
                            kernels["split_stage1"][(b * sp,)](
                                x, pv, pi, r_dim, SPLIT=sp, MODE=mode, BLOCK=blk, num_warps=blk // 64
                            )
                            if sp > 1:
                                kernels["split_stage2"][(b,)](
                                    pv, pi, out, r_dim, SPLIT=sp, MODE=mode, IS_MEAN=int(is_mean),
                                    OUT_BF16=int(dt == torch.bfloat16), BLOCK2=blk2,
                                    num_warps=max(1, blk2 // 64),
                                )
                            return out
                        return _fn

                    fn = _make()
                    res = fn()
                    torch.cuda.synchronize()
                    if sp == 1:
                        actual_v = pi[:, 0] if mode == 2 else pv[:, 0].to(dt)
                    else:
                        actual_v = res
                    if mode == 2:
                        ok = bool(torch.equal(actual_v, ref))
                        max_err = 0.0 if ok else float((actual_v != ref).sum().item())
                    else:
                        max_err = float((actual_v.float() - ref.float()).abs().max().item())
                        ok = bool(torch.allclose(actual_v.float(), ref.float(), atol=1e-2 if dt == torch.bfloat16 else 1e-4, rtol=1e-2))
                    split_configs[f"split_{sp}"] = {"ok": ok, "max_err": max_err, "blk": blk, "blk2": blk2}
                    fns[f"split_{sp}"] = fn

                tr = profile(fns, repeats=7, prepare=prep)
                nat_med, _, nat_rep = representative(tr["native"])
                split_res = {}
                for sp in (1, 4, 16, 32, 64):
                    key = f"split_{sp}"
                    med, _, rep = representative(tr[key])
                    s1 = round(rep[0]["duration_us"], 3) if len(rep) >= 1 else None
                    s2 = round(rep[1]["duration_us"], 3) if len(rep) >= 2 else 0.0
                    split_res[key] = {
                        **split_configs[key],
                        "total_us": round(med, 3),
                        "stage1_us": s1,
                        "stage2_us": s2,
                        "stage1_regs": rep[0]["details"].get("registers per thread") if len(rep) >= 1 else None,
                        "stage2_regs": rep[1]["details"].get("registers per thread") if len(rep) >= 2 else None,
                    }
                pmu_nat = None
                pmu_sp32 = None
                if r_dim in (65536, 131072):
                    pmu_nat = sample_pmu(
                        torch, run_native, prep, 2,
                        ("global_load_requests", "global_store_requests", "l2_read_transactions"),
                    )["sdk_counts"]
                    pmu_sp32 = sample_pmu(
                        torch, fns["split_32"], prep, 2,
                        ("global_load_requests", "global_store_requests", "l2_read_transactions"),
                    )["sdk_counts"]
                rows.append({
                    "probe": "1C_deterministic_split_reduce",
                    "dtype": dt_name,
                    "op": op_name,
                    "B": b,
                    "R": r_dim,
                    "native_us": round(nat_med, 3),
                    "native_trace": [{"name": e["name"], "us": e["duration_us"], "grid": e["details"].get("grid"), "block": e["details"].get("block")} for e in nat_rep],
                    "splits": split_res,
                    "pmu_native": pmu_nat,
                    "pmu_split32": pmu_sp32,
                })
                best_k = min(split_res, key=lambda k: split_res[k]["total_us"])
                print(
                    f"[1C] {dt_name} {op_name:6s} B={b} R={r_dim:6d} | native={nat_med:6.3f} "
                    f"| sp1={split_res['split_1']['total_us']:6.3f} sp16={split_res['split_16']['total_us']:6.3f} "
                    f"sp32={split_res['split_32']['total_us']:6.3f} (s2={split_res['split_32']['stage2_us']:.3f}) "
                    f"best={best_k}:{split_res[best_k]['total_us']:.3f} ok={all(v['ok'] for v in split_res.values())}",
                    flush=True,
                )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    import torch

    torch.cuda.set_device(0)
    torch.manual_seed(98983)
    kernels = _setup_triton_kernels()

    p1a = run_probe_1a(kernels)
    p1b = run_probe_1b(kernels)
    p1c = run_probe_1c(kernels)

    props = torch.cuda.get_device_properties(0)
    payload = {
        "round": "pull-split-microprobe-98983",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "device": props.name,
        "uuid": str(props.uuid),
        "torch_version": torch.__version__,
        "probe_1a": p1a,
        "probe_1b": p1b,
        "probe_1c": p1c,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt") as f:
        json.dump(payload, f, separators=(",", ":"))
    print("WROTE", args.out)


if __name__ == "__main__":
    main()
