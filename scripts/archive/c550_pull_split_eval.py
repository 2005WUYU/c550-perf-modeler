"""12-case Cross-Domain Holdout & Beat-Native C550 Evaluation (Round 98984).

Validates the post-change predictions frozen in
`build/operator_evidence/pull-fuse-split-reduce-98984-plans.json` on an idle
MetaX C550 GPU across LLM Inference, AIGC / DiT, and Search & Rec operators:
- Strict numerical verification before timing (exact match for int64, within atol/rtol for BF16/FP32)
- Paired rotating Kineto median device duration (cold L2 via 64 MiB flush buffer)
- Candidate ranking check across alternative block/vector/split schedules
- MCPTI hardware counter sampling where supported
"""

import argparse
from datetime import datetime, timezone
import gzip
import json
import math
from pathlib import Path
import socket
from statistics import median

from operator_pmu_control import sample_pmu
from probe_trace_utils import profile, representative


def _vec_from_plan(plan: dict) -> int:
    st = plan["strategy"]
    if st.get("linear_vector_elements"):
        return int(st["linear_vector_elements"])
    in_dt = next(iter(plan["inputs"].values()))["dtype"]
    out_info = plan["outputs"][0] if isinstance(plan["outputs"], list) else plan["outputs"]
    out_dt = out_info["dtype"]
    eb = 4 if "32" in out_dt else (2 if ("16" in out_dt or "bf16" in out_dt) else 4)
    if plan["category"] == "split_reduce":
        eb = 4 if "32" in in_dt else 2
    return max(1, min(8, int(st["vector_width_bytes"]) // eb))


def _check_precision(actual, ref, spec: dict) -> tuple[bool, float]:
    import torch

    if isinstance(actual, tuple):
        diffs = []
        ok = True
        for a, r in zip(actual, ref):
            cur_ok, cur_diff = _check_precision(a, r, spec)
            ok = ok and cur_ok
            diffs.append(cur_diff)
        return ok, round(max(diffs, default=0.0), 6)

    if ref.dtype == torch.int64:
        diff = int((actual.to(torch.int64) - ref).abs().max().item())
        return diff == 0, float(diff)
    diff = float((actual.float() - ref.float()).abs().max().item())
    atol = float(spec.get("atol", 1e-2))
    rtol = float(spec.get("rtol", 1.6e-2))
    ok = bool(torch.allclose(actual.float(), ref.float(), atol=atol, rtol=rtol))
    return ok, round(diff, 6)


def _setup_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def rope_combo_kernel(
        k_ptr, q_ptr, cos_ptr, sin_ptr, ko_ptr, qo_ptr,
        nk, nq, H_K: tl.constexpr, H_Q: tl.constexpr, D: tl.constexpr, HALF: tl.constexpr,
        VEC: tl.constexpr, BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        step = BLOCK * VEC
        gk = tl.cdiv(nk, step)
        if pid < gk:
            offs = pid * step + tl.arange(0, BLOCK * VEC)
            mask = offs < nk
            tok = offs // (H_K * D)
            d_idx = offs % D
            c_idx = offs % HALF
            is_right = d_idx >= HALF
            partner = tl.where(is_right, offs - HALF, offs + HALF)
            x = tl.load(k_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            xp = tl.load(k_ptr + partner, mask=mask, other=0.0).to(tl.float32)
            cs_off = tok * HALF + c_idx
            c = tl.load(cos_ptr + cs_off, mask=mask, other=0.0).to(tl.float32)
            s = tl.load(sin_ptr + cs_off, mask=mask, other=0.0).to(tl.float32)
            out = tl.where(is_right, x * c + xp * s, x * c - xp * s)
            tl.store(ko_ptr + offs, out.to(tl.bfloat16), mask=mask)
        else:
            p1 = pid - gk
            offs = p1 * step + tl.arange(0, BLOCK * VEC)
            mask = offs < nq
            tok = offs // (H_Q * D)
            d_idx = offs % D
            c_idx = offs % HALF
            is_right = d_idx >= HALF
            partner = tl.where(is_right, offs - HALF, offs + HALF)
            x = tl.load(q_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            xp = tl.load(q_ptr + partner, mask=mask, other=0.0).to(tl.float32)
            cs_off = tok * HALF + c_idx
            c = tl.load(cos_ptr + cs_off, mask=mask, other=0.0).to(tl.float32)
            s = tl.load(sin_ptr + cs_off, mask=mask, other=0.0).to(tl.float32)
            out = tl.where(is_right, x * c + xp * s, x * c - xp * s)
            tl.store(qo_ptr + offs, out.to(tl.bfloat16), mask=mask)

    @triton.jit
    def select_angles_kernel(
        pos_ptr, table_ptr, c_out_ptr, s_out_ptr,
        total, pos_stride0, table_rows, table_stride,
        HALF: tl.constexpr, VEC: tl.constexpr, BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * (BLOCK * VEC) + tl.arange(0, BLOCK * VEC)
        mask = offs < total
        r = offs // HALF
        col = offs % HALF
        mod = col % 3
        front = col < 60
        row_sel = tl.where(front & (mod == 2), 2, tl.where(front & (mod == 1), 1, 0))
        idx = tl.load(pos_ptr + row_sel * pos_stride0 + r, mask=mask, other=0)
        idx = tl.where(idx < 0, idx + table_rows, idx)
        base = idx * table_stride + col
        vc = tl.load(table_ptr + base, mask=mask, other=0.0)
        vs = tl.load(table_ptr + base + HALF, mask=mask, other=0.0)
        tl.store(c_out_ptr + offs, vc, mask=mask)
        tl.store(s_out_ptr + offs, vs, mask=mask)

    @triton.jit
    def adaln_dual_combo_kernel(
        x_ptr, s1_ptr, b1_ptr, r_ptr, g1_ptr, z_ptr, y1_ptr, y2_ptr,
        n_total, SEQ: tl.constexpr, HID: tl.constexpr, VEC: tl.constexpr, BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        step = BLOCK * VEC
        g0 = tl.cdiv(n_total, step)
        if pid < g0:
            offs = pid * step + tl.arange(0, BLOCK * VEC)
            mask = offs < n_total
            b_idx = offs // (SEQ * HID)
            c_idx = offs % HID
            bc = b_idx * HID + c_idx
            xv = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            sv = tl.load(s1_ptr + bc, mask=mask, other=0.0).to(tl.float32)
            bv = tl.load(b1_ptr + bc, mask=mask, other=0.0).to(tl.float32)
            out = xv * (1.0 + sv) + bv
            tl.store(y1_ptr + offs, out.to(tl.bfloat16), mask=mask)
        else:
            p1 = pid - g0
            offs = p1 * step + tl.arange(0, BLOCK * VEC)
            mask = offs < n_total
            b_idx = offs // (SEQ * HID)
            c_idx = offs % HID
            bc = b_idx * HID + c_idx
            rv = tl.load(r_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            gv = tl.load(g1_ptr + bc, mask=mask, other=0.0).to(tl.float32)
            zv = tl.load(z_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            out = rv + gv * zv
            tl.store(y2_ptr + offs, out.to(tl.bfloat16), mask=mask)

    @triton.jit
    def rope_2d_flat_kernel(
        x_ptr, c_ptr, s_ptr, out_ptr,
        n_total, HEADS: tl.constexpr, D: tl.constexpr, HALF: tl.constexpr,
        VEC: tl.constexpr, BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * (BLOCK * VEC) + tl.arange(0, BLOCK * VEC)
        mask = offs < n_total
        tok = offs // (HEADS * D)
        d_idx = offs % D
        c_idx = offs % HALF
        is_right = d_idx >= HALF
        partner = tl.where(is_right, offs - HALF, offs + HALF)
        xv = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        xp = tl.load(x_ptr + partner, mask=mask, other=0.0).to(tl.float32)
        cs_off = tok * HALF + c_idx
        cv = tl.load(c_ptr + cs_off, mask=mask, other=0.0).to(tl.float32)
        sv = tl.load(s_ptr + cs_off, mask=mask, other=0.0).to(tl.float32)
        out = tl.where(is_right, xv * cv + xp * sv, xv * cv - xp * sv)
        tl.store(out_ptr + offs, out.to(tl.bfloat16), mask=mask)

    @triton.jit
    def gather_cat_kernel(
        ids_ptr, table_ptr, out0_ptr, out1_ptr,
        total, N_ROWS, TABLE_MAX, COL_DIM: tl.constexpr, VEC: tl.constexpr, BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * (BLOCK * VEC) + tl.arange(0, BLOCK * VEC)
        mask = offs < total
        row = offs // (2 * COL_DIM)
        col = offs % (2 * COL_DIM)
        hi = col >= COL_DIM
        sub_c = col % COL_DIM
        h0 = tl.where(hi, 1, 0)
        h1 = tl.where(hi, 3, 2)
        i0 = tl.load(ids_ptr + h0 * N_ROWS + row, mask=mask, other=0)
        i1 = tl.load(ids_ptr + h1 * N_ROWS + row, mask=mask, other=0)
        i0 = tl.minimum(TABLE_MAX, tl.maximum(0, i0))
        i1 = tl.minimum(TABLE_MAX, tl.maximum(0, i1))
        v0 = tl.load(table_ptr + i0 * COL_DIM + sub_c, mask=mask, other=0.0).to(tl.float32) * 0.5
        v1 = tl.load(table_ptr + i1 * COL_DIM + sub_c, mask=mask, other=0.0).to(tl.float32) * 0.5
        tl.store(out0_ptr + offs, v0.to(tl.bfloat16), mask=mask)
        tl.store(out1_ptr + offs, v1.to(tl.bfloat16), mask=mask)

    @triton.jit
    def multitask_cal_3way_kernel(
        a_ptr, b_ptr, c_ptr, wa_ptr, wb_ptr, wc_ptr, ya_ptr, yb_ptr, yc_ptr,
        na, nb, nc, CA: tl.constexpr, CB: tl.constexpr, CC: tl.constexpr,
        VEC: tl.constexpr, BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        step = BLOCK * VEC
        ga = tl.cdiv(na, step)
        gb = tl.cdiv(nb, step)
        if pid < ga:
            offs = pid * step + tl.arange(0, BLOCK * VEC)
            mask = offs < na
            x = tl.load(a_ptr + offs, mask=mask, other=0.0)
            w = tl.load(wa_ptr + (offs % CA), mask=mask, other=0.0)
            tl.store(ya_ptr + offs, tl.sigmoid(x * w), mask=mask)
        elif pid < ga + gb:
            p1 = pid - ga
            offs = p1 * step + tl.arange(0, BLOCK * VEC)
            mask = offs < nb
            x = tl.load(b_ptr + offs, mask=mask, other=0.0)
            w = tl.load(wb_ptr + (offs % CB), mask=mask, other=0.0)
            tl.store(yb_ptr + offs, tl.sigmoid(x * w), mask=mask)
        else:
            p2 = pid - ga - gb
            offs = p2 * step + tl.arange(0, BLOCK * VEC)
            mask = offs < nc
            x = tl.load(c_ptr + offs, mask=mask, other=0.0)
            w = tl.load(wc_ptr + (offs % CC), mask=mask, other=0.0)
            tl.store(yc_ptr + offs, tl.sigmoid(x * w), mask=mask)

    @triton.jit
    def split_reduce_stage1_kernel(
        x_ptr, partial_val_ptr, partial_idx_ptr,
        R, SPLIT: tl.constexpr, MODE: tl.constexpr, BLOCK_ELEMS: tl.constexpr,
    ):
        # MODE: 0 = sum/mean, 1 = amax, 2 = argmax
        pid = tl.program_id(0)
        b = pid // SPLIT
        s = pid % SPLIT
        chunk = tl.cdiv(R, SPLIT)
        start = s * chunk
        end = tl.minimum(R, start + chunk)
        row_base = b * R
        lane_offs = tl.arange(0, BLOCK_ELEMS)
        if MODE == 0:
            acc = tl.zeros([BLOCK_ELEMS], dtype=tl.float32)
            cur = start
            while cur < end:
                idx = cur + lane_offs
                mask = idx < end
                v = tl.load(x_ptr + row_base + idx, mask=mask, other=0.0).to(tl.float32)
                acc += v
                cur += BLOCK_ELEMS
            tl.store(partial_val_ptr + b * SPLIT + s, tl.sum(acc, axis=0))
        elif MODE == 1:
            acc = tl.full([BLOCK_ELEMS], -float("inf"), dtype=tl.float32)
            cur = start
            while cur < end:
                idx = cur + lane_offs
                mask = idx < end
                v = tl.load(x_ptr + row_base + idx, mask=mask, other=-float("inf")).to(tl.float32)
                acc = tl.maximum(acc, v)
                cur += BLOCK_ELEMS
            tl.store(partial_val_ptr + b * SPLIT + s, tl.max(acc, axis=0))
        else:
            best_v = tl.full([BLOCK_ELEMS], -float("inf"), dtype=tl.float32)
            best_i = tl.full([BLOCK_ELEMS], 2147483647, dtype=tl.int32)
            cur = start
            while cur < end:
                idx = cur + lane_offs
                mask = idx < end
                v = tl.load(x_ptr + row_base + idx, mask=mask, other=-float("inf")).to(tl.float32)
                better = mask & ((v > best_v) | ((v == best_v) & (idx < best_i)))
                best_v = tl.where(better, v, best_v)
                best_i = tl.where(better, idx, best_i)
                cur += BLOCK_ELEMS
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
        pv = tl.load(
            partial_val_ptr + b * SPLIT + offs,
            mask=mask,
            other=0.0 if MODE == 0 else -float("inf"),
        ).to(tl.float32)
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
        "rope_combo": rope_combo_kernel,
        "select_angles": select_angles_kernel,
        "adaln_dual": adaln_dual_combo_kernel,
        "rope_2d": rope_2d_flat_kernel,
        "gather_cat": gather_cat_kernel,
        "multitask_cal": multitask_cal_3way_kernel,
        "split_stage1": split_reduce_stage1_kernel,
        "split_stage2": split_reduce_stage2_kernel,
    }


def _eval_case(case_plan: dict, kernels: dict, flush) -> dict:
    import torch
    import torch.nn.functional as F

    cid = case_plan["case_id"]
    op = case_plan["op"]
    st = case_plan["strategy"]
    spec_prec = case_plan["precision"]
    chosen_blk = int(st["block_threads"])
    chosen_vec = _vec_from_plan(case_plan)
    chosen_sk = max(1, int(st["split_k"]))

    def prep():
        flush.fill_(1.0)
        torch.cuda.synchronize()

    fns = {}
    out_verify = {}
    ref_fn = None

    if op == "rotate_key_query":
        n, hk, d = case_plan["inputs"]["k"]["shape"]
        hq = case_plan["inputs"]["q"]["shape"][1]
        k = torch.randn((n, hk, d), dtype=torch.bfloat16, device="cuda")
        q = torch.randn((n, hq, d), dtype=torch.bfloat16, device="cuda")
        cos = torch.randn((n, d // 2), dtype=torch.bfloat16, device="cuda")
        sin = torch.randn((n, d // 2), dtype=torch.bfloat16, device="cuda")
        ko = torch.empty_like(k)
        qo = torch.empty_like(q)

        def run_native():
            c = cos.float().unsqueeze(1)
            s = sin.float().unsqueeze(1)
            kl, kr = k.float().chunk(2, dim=-1)
            ql, qr = q.float().chunk(2, dim=-1)
            return torch.cat((kl * c - kr * s, kr * c + kl * s), dim=-1).to(k.dtype), torch.cat((ql * c - qr * s, qr * c + ql * s), dim=-1).to(q.dtype)

        ref_fn = run_native
        variants = [
            ("chosen", chosen_blk, chosen_vec),
            ("cand_b512_v2", 512, 2),
            ("cand_b256_v4", 256, 4),
            ("cand_b512_v1", 512, 1),
        ]
        for label, b, v in variants:
            if label != "chosen" and (b == chosen_blk and v == chosen_vec):
                continue
            step = b * v
            grid = (math.ceil(k.numel() / step) + math.ceil(q.numel() / step),)
            nw = max(1, b // 64)

            def _mk(grid=grid, b=b, v=v, nw=nw):
                def _call():
                    kernels["rope_combo"][grid](
                        k, q, cos, sin, ko, qo,
                        k.numel(), q.numel(), hk, hq, d, d // 2,
                        VEC=v, BLOCK=b, num_warps=nw,
                    )
                    return ko, qo
                return _call

            fns[label] = _mk()

    elif op == "select_angles":
        _, n = case_plan["inputs"]["positions"]["shape"]
        t_rows, t_cols = case_plan["inputs"]["table"]["shape"]
        buf = torch.randint(-64, t_rows, (3, 2049), dtype=torch.int64, device="cuda")
        positions = buf[:, :n]
        table = torch.randn((t_rows, t_cols), dtype=torch.bfloat16, device="cuda")
        co = torch.empty((n, t_cols // 2), dtype=torch.bfloat16, device="cuda")
        so = torch.empty((n, t_cols // 2), dtype=torch.bfloat16, device="cuda")

        def run_native():
            half = table.shape[1] // 2
            ids = torch.where(positions < 0, positions + table.shape[0], positions)
            rows = F.embedding(ids, table)
            c, s = torch.split(rows, half, dim=-1)
            c_front = torch.cat((c[0, :, 0:60:3].unsqueeze(-1), c[1, :, 1:60:3].unsqueeze(-1), c[2, :, 2:60:3].unsqueeze(-1)), dim=-1)
            s_front = torch.cat((s[0, :, 0:60:3].unsqueeze(-1), s[1, :, 1:60:3].unsqueeze(-1), s[2, :, 2:60:3].unsqueeze(-1)), dim=-1)
            return torch.cat((c_front.reshape(n, 60), c[0, :, 60:]), dim=-1), torch.cat((s_front.reshape(n, 60), s[0, :, 60:]), dim=-1)

        ref_fn = run_native
        variants = [
            ("chosen", chosen_blk, chosen_vec),
            ("cand_b256_v4", 256, 4),
            ("cand_b128_v8", 128, 8),
            ("cand_b512_v1", 512, 1),
        ]
        total = n * (t_cols // 2)
        for label, b, v in variants:
            if label != "chosen" and (b == chosen_blk and v == chosen_vec):
                continue
            grid = (math.ceil(total / (b * v)),)
            nw = max(1, b // 64)

            def _mk(grid=grid, b=b, v=v, nw=nw):
                def _call():
                    kernels["select_angles"][grid](
                        positions, table, co, so,
                        total, positions.stride(0), t_rows, table.stride(0),
                        HALF=t_cols // 2, VEC=v, BLOCK=b, num_warps=nw,
                    )
                    return co, so
                return _call

            fns[label] = _mk()

    elif op == "dit_adaln_dual":
        bs, seq, hid = case_plan["inputs"]["x"]["shape"]
        x = torch.randn((bs, seq, hid), dtype=torch.bfloat16, device="cuda")
        s1 = torch.randn((bs, 1, hid), dtype=torch.bfloat16, device="cuda")
        b1 = torch.randn((bs, 1, hid), dtype=torch.bfloat16, device="cuda")
        r = torch.randn((bs, seq, hid), dtype=torch.bfloat16, device="cuda")
        g1 = torch.randn((bs, 1, hid), dtype=torch.bfloat16, device="cuda")
        z = torch.randn((bs, seq, hid), dtype=torch.bfloat16, device="cuda")
        y1 = torch.empty_like(x)
        y2 = torch.empty_like(r)

        def run_native():
            out1 = (x.float() * (1.0 + s1.float()) + b1.float()).to(x.dtype)
            out2 = (r.float() + g1.float() * z.float()).to(r.dtype)
            return out1, out2

        ref_fn = run_native
        ntot = x.numel()
        for label, b, v in [("chosen", chosen_blk, chosen_vec), ("cand_b256_v4", 256, 4), ("cand_b512_v2", 512, 2)]:
            if label != "chosen" and (b == chosen_blk and v == chosen_vec):
                continue
            grid = (2 * math.ceil(ntot / (b * v)),)
            nw = max(1, b // 64)

            def _mk(grid=grid, b=b, v=v, nw=nw):
                def _call():
                    kernels["adaln_dual"][grid](
                        x, s1, b1, r, g1, z, y1, y2,
                        ntot, SEQ=seq, HID=hid, VEC=v, BLOCK=b, num_warps=nw,
                    )
                    return y1, y2
                return _call

            fns[label] = _mk()

    elif op == "rope_2d":
        bs, seq, heads, d = case_plan["inputs"]["x"]["shape"]
        x = torch.randn((bs, seq, heads, d), dtype=torch.bfloat16, device="cuda")
        c = torch.randn((bs, seq, 1, d // 2), dtype=torch.bfloat16, device="cuda")
        s = torch.randn((bs, seq, 1, d // 2), dtype=torch.bfloat16, device="cuda")
        out = torch.empty_like(x)

        def run_native():
            xl, xr = x.float().chunk(2, dim=-1)
            cf, sf = c.float(), s.float()
            return torch.cat((xl * cf - xr * sf, xr * cf + xl * sf), dim=-1).to(x.dtype)

        ref_fn = run_native
        ntot = x.numel()
        for label, b, v in [("chosen", chosen_blk, chosen_vec), ("cand_b256_v4", 256, 4), ("cand_b512_v2", 512, 2)]:
            if label != "chosen" and (b == chosen_blk and v == chosen_vec):
                continue
            grid = (math.ceil(ntot / (b * v)),)
            nw = max(1, b // 64)

            def _mk(grid=grid, b=b, v=v, nw=nw):
                def _call():
                    kernels["rope_2d"][grid](
                        x, c, s, out,
                        ntot, HEADS=heads, D=d, HALF=d // 2, VEC=v, BLOCK=b, num_warps=nw,
                    )
                    return out
                return _call

            fns[label] = _mk()

    elif op == "gather_cat":
        h_dim, n_rows = case_plan["inputs"]["ids"]["shape"]
        t_rows, col_dim = case_plan["inputs"]["table"]["shape"]
        ids = torch.randint(-8, t_rows + 8, (h_dim, n_rows), dtype=torch.int64, device="cuda")
        table = torch.randn((t_rows, col_dim), dtype=torch.bfloat16, device="cuda")
        o0 = torch.empty((n_rows, 2 * col_dim), dtype=torch.bfloat16, device="cuda")
        o1 = torch.empty((n_rows, 2 * col_dim), dtype=torch.bfloat16, device="cuda")

        def run_native():
            idx = ids.clamp(0, table.shape[0] - 1)
            e = F.embedding(idx, table)
            a = torch.cat((e[0], e[1]), dim=-1)
            b = torch.cat((e[2], e[3]), dim=-1)
            return (a * 0.5).to(table.dtype), (b * 0.5).to(table.dtype)

        ref_fn = run_native
        total = o0.numel()
        for label, b, v in [("chosen", chosen_blk, chosen_vec), ("cand_b256_v4", 256, 4), ("cand_b512_v2", 512, 2)]:
            if label != "chosen" and (b == chosen_blk and v == chosen_vec):
                continue
            grid = (math.ceil(total / (b * v)),)
            nw = max(1, b // 64)

            def _mk(grid=grid, b=b, v=v, nw=nw):
                def _call():
                    kernels["gather_cat"][grid](
                        ids, table, o0, o1,
                        total, n_rows, t_rows - 1, COL_DIM=col_dim, VEC=v, BLOCK=b, num_warps=nw,
                    )
                    return o0, o1
                return _call

            fns[label] = _mk()

    elif op == "multitask_cal":
        rows, ca = case_plan["inputs"]["a"]["shape"]
        cb = case_plan["inputs"]["b"]["shape"][1]
        cc = case_plan["inputs"]["c"]["shape"][1]
        a = torch.randn((rows, ca), dtype=torch.float32, device="cuda")
        b = torch.randn((rows, cb), dtype=torch.float32, device="cuda")
        c = torch.randn((rows, cc), dtype=torch.float32, device="cuda")
        wa = torch.randn((1, ca), dtype=torch.float32, device="cuda")
        wb = torch.randn((1, cb), dtype=torch.float32, device="cuda")
        wc = torch.randn((1, cc), dtype=torch.float32, device="cuda")
        ya = torch.empty_like(a)
        yb = torch.empty_like(b)
        yc = torch.empty_like(c)

        def run_native():
            return torch.sigmoid(a * wa), torch.sigmoid(b * wb), torch.sigmoid(c * wc)

        ref_fn = run_native
        for label, blk, v in [("chosen", chosen_blk, chosen_vec), ("cand_b256_v4", 256, 4), ("cand_b512_v1", 512, 1)]:
            if label != "chosen" and (blk == chosen_blk and v == chosen_vec):
                continue
            step = blk * v
            grid = (math.ceil(a.numel() / step) + math.ceil(b.numel() / step) + math.ceil(c.numel() / step),)
            nw = max(1, blk // 64)

            def _mk(grid=grid, blk=blk, v=v, nw=nw):
                def _call():
                    kernels["multitask_cal"][grid](
                        a, b, c, wa, wb, wc, ya, yb, yc,
                        a.numel(), b.numel(), c.numel(), CA=ca, CB=cb, CC=cc,
                        VEC=v, BLOCK=blk, num_warps=nw,
                    )
                    return ya, yb, yc
                return _call

            fns[label] = _mk()

    else:
        # split_reduce: argmax / mean / amax
        in_spec = next(iter(case_plan["inputs"].values()))
        bs, r_dim = in_spec["shape"]
        in_dt = in_spec["dtype"]
        tdt = torch.float32 if in_dt == "fp32" else torch.bfloat16
        x = torch.randn((bs, r_dim), dtype=tdt, device="cuda")
        is_argmax = "argmax" in op or "argmax" in case_plan["code"]
        is_mean = "mean" in op or "mean" in case_plan["code"]
        mode = 2 if is_argmax else (0 if is_mean else 1)
        out_dt = torch.int64 if is_argmax else tdt
        out = torch.empty((bs,), dtype=out_dt, device="cuda")

        def run_native():
            if mode == 2:
                return x.argmax(-1)
            if mode == 0:
                return x.mean(-1)
            return x.amax(-1)

        ref_fn = run_native
        split_variants = [("chosen", chosen_sk, chosen_blk, chosen_vec)]
        for alt_label, alt_sk, alt_blk, alt_vec in [
            ("cand_split1", 1, chosen_blk, 4),
            ("cand_split16", 16, 256, 4),
            ("cand_split32", 32, 256, 4),
        ]:
            if alt_sk != chosen_sk or alt_blk != chosen_blk:
                split_variants.append((alt_label, alt_sk, alt_blk, alt_vec))

        for label, sk, blk, v in split_variants:
            pv = torch.empty((bs, sk), dtype=torch.float32, device="cuda")
            pi = torch.empty((bs, sk), dtype=torch.int64, device="cuda")
            blk2 = max(64, 1 << max(0, sk - 1).bit_length())
            nw1 = max(1, blk // 64)
            nw2 = max(1, blk2 // 64)
            blk_elems = blk * min(4, max(1, v))
            # Avoid oversized register vector allocation when block*vec > 1024
            while blk_elems > 1024:
                blk_elems //= 2

            def _mk(sk=sk, pv=pv, pi=pi, blk2=blk2, nw1=nw1, nw2=nw2, blk_elems=blk_elems):
                def _call():
                    kernels["split_stage1"][(bs * sk,)](
                        x, pv, pi, r_dim, SPLIT=sk, MODE=mode, BLOCK_ELEMS=blk_elems, num_warps=nw1,
                    )
                    if sk > 1:
                        kernels["split_stage2"][(bs,)](
                            pv, pi, out, float(r_dim), SPLIT=sk, MODE=mode,
                            IS_MEAN=is_mean, OUT_BF16=(out_dt == torch.bfloat16), BLOCK2=blk2, num_warps=nw2,
                        )
                        return out
                    if is_argmax:
                        return pi.squeeze(-1)
                    res = pv.squeeze(-1) / r_dim if is_mean else pv.squeeze(-1)
                    return res.to(out_dt)
                return _call

            fns[label] = _mk()

    # Run strict numerical verification before profiling
    with torch.no_grad():
        ref_out = ref_fn()
        for name, fn in fns.items():
            act = fn()
            ok, diff = _check_precision(act, ref_out, spec_prec)
            out_verify[name] = (ok, diff)

    all_fns = {"native": ref_fn, **fns}
    traced = profile(all_fns, 30, prepare=prep)

    nat_med, _, nat_rep = representative(traced["native"])
    chosen_med, chosen_samples, chosen_rep = representative(traced["chosen"])

    pmu_nat = None
    pmu_chosen = None
    try:
        pmu_nat = sample_pmu(
            torch, ref_fn, prep, 2,
            ("global_load_requests", "global_store_requests", "l2_read_transactions"),
        )
        pmu_chosen = sample_pmu(
            torch, fns["chosen"], prep, 2,
            ("global_load_requests", "global_store_requests", "l2_read_transactions"),
        )
    except Exception as exc:
        pmu_chosen = {"error": str(exc)}

    cands_out = []
    for name in fns:
        med, _, _ = representative(traced[name])
        ok, diff = out_verify[name]
        cands_out.append({
            "name": name,
            "us": round(med, 3),
            "precision_ok": ok,
            "max_abs_diff": diff,
        })

    c_ok, c_diff = out_verify["chosen"]
    row = {
        "case_id": cid,
        "native": {
            "name": "native",
            "us": round(nat_med, 3),
            "trace": [
                {
                    "name": e["name"],
                    "start_us": round(e.get("start_us", 0.0), 3),
                    "duration_us": round(e["duration_us"], 3),
                    "details": e.get("details", {}),
                }
                for e in nat_rep
            ],
            "precision_ok": True,
            "max_abs_diff": 0.0,
            "pmu": pmu_nat,
        },
        "chosen": {
            "name": "chosen",
            "us": round(chosen_med, 3),
            "samples_us": [round(float(x), 3) for x in chosen_samples],
            "trace": [
                {
                    "name": e["name"],
                    "start_us": round(e.get("start_us", 0.0), 3),
                    "duration_us": round(e["duration_us"], 3),
                    "details": e.get("details", {}),
                }
                for e in chosen_rep
            ],
            "precision_ok": c_ok,
            "max_abs_diff": c_diff,
            "pmu": pmu_chosen,
        },
        "candidates": cands_out,
    }
    spd = nat_med / chosen_med if chosen_med > 0 else 1.0
    print(
        f"[{cid:28s}] pred={case_plan['predicted_us']:6.3f} | chosen={chosen_med:6.3f} "
        f"| native={nat_med:6.3f} | spd={spd:4.2f}x | prec={c_ok} (diff={c_diff})",
        flush=True,
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    import torch

    torch.cuda.set_device(0)
    torch.manual_seed(98984)
    plans = json.loads(args.plans.read_text(encoding="utf8"))
    kernels = _setup_kernels()
    flush = torch.empty(16 * 1024 * 1024, dtype=torch.float32, device="cuda")

    rows = [_eval_case(p, kernels, flush) for p in plans]
    props = torch.cuda.get_device_properties(0)
    payload = {
        "round": "pull-fuse-split-reduce-98984",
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
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()
