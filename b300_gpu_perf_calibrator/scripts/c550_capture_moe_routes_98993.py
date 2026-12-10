"""Capture real Qwen3-VL-30B-A3B-Instruct MoE routing histograms (decode+prefill) and isolated native timings."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import gzip
import json
import os
from pathlib import Path
import random
import socket
import time
from unittest.mock import patch


def _reconstruct_histograms(raw_events):
    decoded = []
    for ev in raw_events:
        row_block = int(ev["row_block"])
        experts = int(ev["experts"])
        assignments = int(ev["assignments"])
        padded = int(ev["padded"])
        num_blocks = min(len(ev["expert_ids"]), padded // max(1, row_block))
        s_ids = ev["sorted_token_ids"]
        e_ids = ev["expert_ids"]
        hist = [0] * experts
        for b in range(num_blocks):
            exp_id = int(e_ids[b])
            if exp_id < 0 or exp_id >= experts:
                continue
            chunk = s_ids[b * row_block : min(len(s_ids), (b + 1) * row_block)]
            hist[exp_id] += sum(1 for v in chunk if 0 <= int(v) < assignments)
        decoded.append({
            "step_tag": ev["step_tag"],
            "tokens": int(ev["tokens"]),
            "topk": int(ev["topk"]),
            "assignments": assignments,
            "m": int(ev["m"]),
            "n": int(ev["n"]),
            "k": int(ev["k"]),
            "experts": experts,
            "capacity": int(ev["capacity"]),
            "row_block": row_block,
            "padded": padded,
            "block_capacity": max(1, int(ev["capacity"]) // max(1, row_block)),
            "active_blocks": num_blocks,
            "active_experts": sum(1 for c in hist if c > 0),
            "mul_routed_weight": bool(ev["mul_routed_weight"]),
            "filter_expert": bool(ev["filter_expert"]),
            "sorted_len": int(ev.get("sorted_len") or ev["capacity"]),
            "x_rows": int(ev["x_rows"]),
            "out_shape": list(ev["out_shape"]),
            "histogram": hist,
        })
    return decoded


class MoERouteWorkerExtension:
    """Worker RPC extension recording real per-call expert histograms from native MoE GEMM calls."""

    def start_moe_route_capture(self, step_tag: str = "run"):
        import torch
        from vllm.distributed import get_tensor_model_parallel_rank
        from vllm_metax.model_executor.layers.quantization import _python_api_ops as mctlass_ops

        tp_rank = get_tensor_model_parallel_rank()
        self._moe_route_tag = step_tag
        if tp_rank != 0:
            self._moe_route_events = []
            return {"rank": tp_rank, "capturing": False}

        self._moe_route_events = []
        ext = self
        if not hasattr(self, "_moe_orig_cutlass_bf16"):
            self._moe_orig_cutlass_bf16 = mctlass_ops.cutlass_moe_mm_bf16
        orig = self._moe_orig_cutlass_bf16

        def wrapped(
            batch_size,
            N,
            K,
            num_experts,
            EM,
            topk,
            A,
            B,
            C,
            scale_a,
            scale_b,
            bias,
            topk_weights,
            token_ids,
            expert_ids,
            num_tokens_post_padded,
            mul_routed_weight,
            filter_expert=True,
        ):
            try:
                if not torch.cuda.is_current_stream_capturing():
                    sorted_len = int(token_ids.numel())
                    n_eids = max(1, int(expert_ids.numel()))
                    row_block = max(1, (sorted_len + n_eids - 1) // n_eids)
                    tokens = int(topk_weights.shape[0])
                    assignments = int(topk_weights.numel())
                    padded_val = int(num_tokens_post_padded.reshape(-1)[0].item())
                    n_blk = min(n_eids, (padded_val + row_block - 1) // row_block)
                    ext._moe_route_events.append({
                        "step_tag": ext._moe_route_tag,
                        "tokens": tokens,
                        "topk": int(topk),
                        "assignments": assignments,
                        "m": int(batch_size),
                        "n": int(N),
                        "k": int(K),
                        "experts": int(num_experts),
                        "capacity": int(EM),
                        "sorted_len": sorted_len,
                        "row_block": row_block,
                        "padded": padded_val,
                        "mul_routed_weight": bool(mul_routed_weight),
                        "filter_expert": bool(True if filter_expert is None else filter_expert),
                        "x_rows": int(A.shape[0]),
                        "out_shape": [int(d) for d in C.shape],
                        "expert_ids": expert_ids[:n_blk].detach().cpu().tolist(),
                        "sorted_token_ids": token_ids[: min(sorted_len, n_blk * row_block)].detach().cpu().tolist(),
                    })
            except Exception as exc:
                ext._moe_route_events.append({"error": f"{type(exc).__name__}: {exc}"})
            return orig(
                batch_size,
                N,
                K,
                num_experts,
                EM,
                topk,
                A,
                B,
                C,
                scale_a,
                scale_b,
                bias,
                topk_weights,
                token_ids,
                expert_ids,
                num_tokens_post_padded,
                mul_routed_weight,
                filter_expert,
            )

        self._moe_patch = patch.object(mctlass_ops, "cutlass_moe_mm_bf16", wrapped)
        self._moe_patch.__enter__()
        return {"rank": tp_rank, "capturing": True}

    def set_moe_route_tag(self, step_tag: str):
        self._moe_route_tag = step_tag
        return step_tag

    def stop_moe_route_capture(self):
        patcher = getattr(self, "_moe_patch", None)
        if patcher is not None:
            patcher.__exit__(None, None, None)
            self._moe_patch = None
        events = list(getattr(self, "_moe_route_events", ()))
        self._moe_route_events = []
        valid = [e for e in events if "error" not in e]
        errors = [e["error"] for e in events if "error" in e]
        return {
            "count": len(valid),
            "errors": errors[:5],
            "decoded": _reconstruct_histograms(valid),
        }


def _invoke_rpc(engine, method, *args):
    core = engine.engine_core
    if hasattr(core, "collective_rpc"):
        return core.collective_rpc(method, args=args)
    inner = getattr(core, "engine_core", None)
    if inner is not None and hasattr(inner, "model_executor"):
        return inner.model_executor.collective_rpc(method, args=args)
    raise RuntimeError(f"Cannot invoke RPC {method} on {type(engine)}")


def _build_packed_routes(hist, tokens, topk, row_block, seed):
    rng = random.Random(seed)
    pending = {e: int(c) for e, c in enumerate(hist) if int(c) > 0}
    choices = []
    for _ in range(tokens):
        ids = sorted(pending, key=lambda e: (-pending[e], rng.random()))[:topk]
        if len(ids) < topk or any(pending[e] <= 0 for e in ids):
            # Fallback if tie-breaking runs out of distinct experts for trailing token
            avail = [e for e, c in pending.items() for _ in range(c)]
            if len(avail) >= topk:
                ids = avail[:topk]
            else:
                raise ValueError("Cannot pack topk distinct experts")
        for e in ids:
            pending[e] -= 1
            if pending[e] == 0:
                del pending[e]
        rng.shuffle(ids)
        choices.append(ids)
    rng.shuffle(choices)
    flat = [e for row in choices for e in row]
    assignments = len(flat)
    slots, blocks = [], []
    for e, cnt in enumerate(hist):
        cnt = int(cnt)
        if cnt <= 0:
            continue
        members = [i for i, owner in enumerate(flat) if owner == e]
        slots.extend(members)
        slots.extend([assignments] * (-len(members) % row_block))
        blocks.extend([e] * ((len(members) + row_block - 1) // row_block))
    padded = len(slots)
    return slots, blocks, padded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    here = str(Path(__file__).resolve().parent)
    os.environ["PYTHONPATH"] = os.pathsep.join([here, os.environ.get("PYTHONPATH", "")])

    import torch
    from vllm import EngineArgs, LLMEngine, SamplingParams

    eng = LLMEngine.from_engine_args(
        EngineArgs(
            model=str(args.model_dir),
            dtype="bfloat16",
            tensor_parallel_size=2,
            worker_extension_cls="c550_capture_moe_routes_98993.MoERouteWorkerExtension",
            limit_mm_per_prompt={"image": 0, "video": 0},
            enable_prefix_caching=False,
            disable_log_stats=True,
            max_model_len=1024,
            max_num_batched_tokens=1024,
            max_num_seqs=8,
            gpu_memory_utilization=0.75,
            enforce_eager=True,
            distributed_executor_backend="mp",
            disable_custom_all_reduce=True,
        )
    )

    prompts = [
        "小明有12个苹果，给了小红5个，又买了8个，现在有多少个苹果？",
        "一个长方形的长是15厘米，宽是8厘米，它的面积和周长各是多少？",
        "某工厂每天生产240个零件，一周五天共生产多少个零件？",
        "一辆汽车以每小时75公里的速度行驶，4.5小时能行驶多少公里？",
    ]
    sp = SamplingParams(temperature=0.0, max_tokens=5, ignore_eos=False)

    # Warmup one tiny prompt cleanly before capture
    eng.add_request("warmup_0", prompts[0], SamplingParams(temperature=0.0, max_tokens=2))
    while eng.has_unfinished_requests():
        eng.step()

    _invoke_rpc(eng, "start_moe_route_capture", "batch1")
    for bsize in (1, 2, 4):
        _invoke_rpc(eng, "set_moe_route_tag", f"batch{bsize}")
        for idx in range(bsize):
            eng.add_request(f"b{bsize}_r{idx}", prompts[idx % len(prompts)], sp)
        while eng.has_unfinished_requests():
            eng.step()

    rpc_results = _invoke_rpc(eng, "stop_moe_route_capture")
    captured = []
    errors = []
    for item in rpc_results:
        if item and item.get("decoded"):
            captured.extend(item["decoded"])
        if item and item.get("errors"):
            errors.extend(item["errors"])

    print(f"Captured {len(captured)} MoE GEMM calls (errors={len(errors)})", flush=True)
    if errors:
        print("Sample hook error:", errors[0], flush=True)

    # Release LLMEngine cleanly so GPU 0 is completely free for isolated Kineto micro-timings.
    shutdown_fn = getattr(eng.engine_core, "shutdown", None)
    if callable(shutdown_fn):
        shutdown_fn()
    del eng
    gc.collect()
    time.sleep(2)
    torch.cuda.empty_cache()

    # Select diverse representative real calls across (tokens, N, K) -> 16 isolated paired timings
    by_bucket = {}
    for idx, ev in enumerate(captured):
        bucket = (ev["tokens"], ev["n"], ev["k"])
        by_bucket.setdefault(bucket, []).append((idx, ev))

    print("Distinct (tokens, N, K) buckets captured:", sorted(by_bucket), flush=True)
    # Pick sorted by (tokens <= 4 decode first, then prefill) covering both projections (W13 and W2)
    decode_buckets = [b for b in sorted(by_bucket) if b[0] <= 4]
    prefill_buckets = sorted((b for b in by_bucket if b[0] > 4), key=lambda b: (b[0], b[1]))
    target_buckets = decode_buckets[:10] + prefill_buckets[:6]

    from vllm_metax.model_executor.layers.quantization import _python_api_ops  # noqa: F401
    from probe_trace_utils import profile, representative

    torch.cuda.set_device(0)
    torch.manual_seed(98993)
    flush = torch.empty(16 * 1024 * 1024, dtype=torch.float32, device="cuda")
    native_op = torch.ops.vllm.mctlassEx_fused_moe_bf16_gemm.default

    paired_timings = []
    for b_idx, bucket in enumerate(target_buckets):
        items = by_bucket[bucket]
        # Pick the median-active-experts sample inside this bucket
        items_sorted = sorted(items, key=lambda pair: pair[1]["active_experts"])
        _, ev = items_sorted[len(items_sorted) // 2]
        tokens = ev["tokens"]
        topk = ev["topk"]
        experts = ev["experts"]
        n = ev["n"]
        k = ev["k"]
        row_block = ev["row_block"]
        hist = ev["histogram"]
        assignments = sum(int(c) for c in hist)
        real_topk = max(1, assignments // max(1, tokens))
        slots, blocks, padded = _build_packed_routes(hist, tokens, real_topk, row_block, seed=98993 + b_idx)
        buf_cap = ((max(int(ev.get("sorted_len") or ev["capacity"]), padded) + row_block - 1) // row_block) * row_block
        em_arg = min(buf_cap, max(int(ev["capacity"]), padded))
        # Pad slots/blocks to buf_cap length
        slots_p = slots + [assignments] * (buf_cap - len(slots))
        blocks_p = blocks + [-1] * (buf_cap // row_block - len(blocks))

        ids = torch.tensor(slots_p, dtype=torch.int32, device="cuda")
        block_ids = torch.tensor(blocks_p, dtype=torch.int32, device="cuda")
        limit = torch.tensor([padded], dtype=torch.int32, device="cuda")

        # m argument in mctlassEx_fused_moe_bf16_gemm uses exact captured x_rows and out_shape
        x_rows = int(ev.get("x_rows") or (assignments if k != 2048 else tokens))
        out_shape = tuple(ev.get("out_shape") or (assignments, n))
        x = (torch.randn((x_rows, k), dtype=torch.float32, device="cuda") * 0.05).to(torch.bfloat16)
        w = (torch.randn((experts, n, k), dtype=torch.float32, device="cuda") * 0.05).to(torch.bfloat16)
        out = torch.empty(out_shape, dtype=torch.bfloat16, device="cuda")
        weights = torch.full((tokens, real_topk), 1.0 / real_topk, dtype=torch.float32, device="cuda")

        def run_native():
            native_op(
                ev["m"], n, k, experts, em_arg, topk,
                x, w, out, None, None, None, weights, ids, block_ids, limit,
                ev["mul_routed_weight"], ev["filter_expert"],
            )

        def prep():
            flush.fill_(1.0)
            torch.cuda.synchronize()

        traced = profile({"native": run_native}, 15, prepare=prep)
        med, samples, typ = representative(traced["native"])
        paired_timings.append({
            "case_id": f"moe_qwen3vl_t{tokens}_n{n}_k{k}_b{b_idx}",
            "step_tag": ev["step_tag"],
            "tokens": tokens,
            "topk": topk,
            "real_topk": real_topk,
            "assignments": assignments,
            "m": ev["m"],
            "n": n,
            "k": k,
            "experts": experts,
            "row_block": row_block,
            "capacity": em_arg,
            "sorted_len": buf_cap,
            "x_rows": x_rows,
            "padded": padded,
            "active_experts": ev["active_experts"],
            "mul_routed_weight": ev["mul_routed_weight"],
            "filter_expert": ev["filter_expert"],
            "histogram": hist,
            "native_median_us": round(med, 3),
            "native_samples_us": [round(float(v), 3) for v in samples],
            "representative_events": typ,
        })
        print(
            f"  [MOE {b_idx:2d}] T={tokens:3d} N={n:4d} K={k:4d} activeE={ev['active_experts']:3d} -> native={med:6.3f} us",
            flush=True,
        )

    props = torch.cuda.get_device_properties(0)
    payload = {
        "round": "eval-98993-moe-routes",
        "model": "Qwen3-VL-30B-A3B-Instruct",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "device": props.name,
        "uuid": str(props.uuid),
        "torch_version": torch.__version__,
        "hook_errors": errors[:10],
        "captured_calls_count": len(captured),
        "captured_calls_sample": captured[:120],
        "bucket_summary": {f"{t}x{n}x{k}": len(v) for (t, n, k), v in sorted(by_bucket.items())},
        "paired_timings": paired_timings,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf8") as fh:
        json.dump(payload, fh, separators=(",", ":"))
    print("WROTE", args.out, "paired=", len(paired_timings), flush=True)


if __name__ == "__main__":
    main()
