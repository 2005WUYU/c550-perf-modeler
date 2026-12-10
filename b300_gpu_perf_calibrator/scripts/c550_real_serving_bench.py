#!/usr/bin/env python3
"""沐曦 C550 真机 (.110) vLLM-metax 多场景确定性复现与 Kineto 轨迹抓取脚本。

设计要点：
1. 顶层仅依赖 Python 标准库，在 macOS/Linux 无 GPU 环境下可直接导入测试确定性 Token ID 构造器与指标汇总器；
2. 完整兼容 `.110` 机器的 `vLLM-metax` `LLMEngine` + `VLLM_ENABLE_V1_MULTIPROCESSING=0` 进程内运行模式，
   支持 `TP=1 / 2 / 4` 与 `EP=2`；
3. 读取 `build/c550_realistic_serving_suite/workloads/<case_id>.json` 冻结工作负载：
   - 对共享前缀组 (`shared_prefix_group`) 确定性生成完全一致的前 `shared_prefix_tokens` 个非特殊 Token ID，
     保证实卡 vLLM Paged KV Prefix Cache 16-token 块哈希命中率与仿真器严格一致；
   - 对非共享后缀及独立请求生成互异确定性 Token ID 序列，杜绝意外前缀块哈希碰撞；
   - 使用 `SamplingParams(temperature=0.0, max_tokens=output_tokens, ignore_eos=True, detokenize=False)` 锁定输出长度；
4. 同时支持 `open_loop`（按墙钟 `perf_counter_ns` 到达时刻注入）与 `closed_loop`（固定客户端并发，完成即注入后继请求）；
5. 支持 `num_gpu_blocks_override`、`enable_prefix_caching`、`max_num_batched_tokens` 与 `--profile-steps START:END`
   稳态步窗口全 rank Kineto Chrome Trace 导出。
"""

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import struct
import subprocess
import sys
import time
from time import perf_counter_ns
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest.mock import patch


SAFE_MIN_TOKEN_ID = 1024
SAFE_MAX_TOKEN_CAP = 100000


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(float(v) for v in values)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * (float(q) / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _deterministic_token_span(seed_prefix: str, count: int, lo_id: int, hi_id: int) -> List[int]:
    """用 SHA-256 计数器模式确定性生成长度精确为 `count` 的非特殊 Token ID 列表。"""
    if count <= 0:
        return []
    span = max(256, int(hi_id) - int(lo_id))
    out: List[int] = []
    block_idx = 0
    while len(out) < count:
        digest = hashlib.sha256(f"{seed_prefix}::{block_idx}".encode("utf-8")).digest()
        # 每次 SHA-256 32 字节解出 8 个 uint32
        for u32 in struct.unpack("<8I", digest):
            out.append(int(lo_id) + int(u32 % span))
            if len(out) >= count:
                break
        block_idx += 1
    return out


def build_deterministic_prompt_token_ids(
    workload_doc: Mapping[str, Any],
    *,
    vocab_size: int = 151936,
    block_size: int = 16,
) -> Dict[str, List[int]]:
    """根据冻结工作负载 JSON 构造每条请求的确定性 `prompt_token_ids`。

    性质保证：
    - 同一 `shared_prefix_group` 内所有请求的前 `shared_prefix_tokens` 个位置逐元素 100% 相等；
    - 不同 `shared_prefix_group` 之间、以及未共享后缀/独立请求之间，任意 16-token 块均带独立种子，零意外碰撞；
    - 所有 Token ID 严格落在 `[1024, min(vocab_size - 2048, 100000))` 非特殊词元区间内。
    """
    case_id = str(workload_doc.get("case_id") or workload_doc.get("scenario_id") or "default_case")
    lo_id = SAFE_MIN_TOKEN_ID
    hi_id = max(lo_id + 4096, min(int(vocab_size) - 2048, SAFE_MAX_TOKEN_CAP))

    prefix_cache: Dict[Tuple[str, int], List[int]] = {}
    prompts_by_req: Dict[str, List[int]] = {}

    for req in workload_doc["requests"]:
        rid = str(req["request_id"])
        in_toks = int(req["input_tokens"])
        if in_toks < 1:
            raise ValueError(f"Request {rid!r} input_tokens must be >= 1, got {in_toks}")
        grp = req.get("shared_prefix_group")
        shared_toks = int(req.get("shared_prefix_tokens") or 0)
        if grp is not None and shared_toks > 0:
            eff_shared = min(in_toks, (shared_toks // int(block_size)) * int(block_size))
        else:
            eff_shared = 0

        if eff_shared > 0 and grp is not None:
            key = (str(grp), eff_shared)
            if key not in prefix_cache:
                prefix_cache[key] = _deterministic_token_span(
                    f"c550_shared_prefix::{grp}",
                    eff_shared,
                    lo_id,
                    hi_id,
                )
            prefix_part = prefix_cache[key]
            suffix_len = in_toks - eff_shared
            suffix_part = _deterministic_token_span(
                f"c550_unique_suffix::{case_id}::{rid}",
                suffix_len,
                lo_id,
                hi_id,
            )
            full_ids = prefix_part + suffix_part
        else:
            full_ids = _deterministic_token_span(
                f"c550_unique_prompt::{case_id}::{rid}",
                in_toks,
                lo_id,
                hi_id,
            )
        if len(full_ids) != in_toks:
            raise AssertionError(f"Prompt length mismatch for {rid}: {len(full_ids)} != {in_toks}")
        prompts_by_req[rid] = full_ids
    return prompts_by_req


def summarize_measured_run(
    workload_doc: Mapping[str, Any],
    request_records: Sequence[Mapping[str, Any]],
    scheduler_decisions: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """根据逐请求 token 时间戳与调度器每步记录，按与仿真器完全一致的口径汇总端到端与分群指标。"""
    ttfts_ms: List[float] = []
    tpots_ms: List[float] = []
    e2es_ms: List[float] = []
    all_itls_ms: List[float] = []

    cold_ttfts_ms: List[float] = []
    warm_ttfts_ms: List[float] = []
    short_tpots_ms: List[float] = []
    short_itls_ms: List[float] = []
    long_ttfts_ms: List[float] = []

    req_meta_by_id = {str(r["request_id"]): r for r in workload_doc["requests"]}
    arrivals_s: List[float] = []
    finishes_s: List[float] = []
    total_in_toks = 0
    total_out_toks = 0
    per_req_out: Dict[str, Dict[str, Any]] = {}

    for rec in request_records:
        rid = str(rec["request_id"])
        meta = req_meta_by_id[rid]
        in_toks = int(meta["input_tokens"])
        arr_s = float(rec["arrival_s"])
        tok_times = [float(t) for t in rec["token_times_s"]]
        fin_s = float(rec["finish_s"]) if rec.get("finish_s") is not None else (tok_times[-1] if tok_times else arr_s)
        first_s = tok_times[0] if tok_times else fin_s

        ttft_ms = max(0.0, (first_s - arr_s) * 1e3)
        e2e_ms = max(0.0, (fin_s - arr_s) * 1e3)
        itls_ms = [max(0.0, (t1 - t0) * 1e3) for t0, t1 in zip(tok_times[:-1], tok_times[1:])]
        tpot_ms = (
            max(0.0, (fin_s - first_s) * 1e3 / float(len(tok_times) - 1))
            if len(tok_times) > 1
            else 0.0
        )
        req_max_itl_ms = max(itls_ms) if itls_ms else 0.0

        ttfts_ms.append(ttft_ms)
        if len(tok_times) > 1:
            tpots_ms.append(tpot_ms)
        e2es_ms.append(e2e_ms)
        all_itls_ms.extend(itls_ms)

        arrivals_s.append(arr_s)
        finishes_s.append(fin_s)
        total_in_toks += in_toks
        total_out_toks += len(tok_times)

        cohort_tag = str(meta.get("cohort_tag") or "")
        if cohort_tag == "cold_prefix_leader":
            cold_ttfts_ms.append(ttft_ms)
        elif cohort_tag == "warm_prefix_follower":
            warm_ttfts_ms.append(ttft_ms)
        elif cohort_tag == "short_chat":
            if len(tok_times) > 1:
                short_tpots_ms.append(tpot_ms)
            short_itls_ms.extend(itls_ms)
        elif cohort_tag == "long_doc":
            long_ttfts_ms.append(ttft_ms)

        per_req_out[rid] = {
            "request_id": rid,
            "cohort_tag": cohort_tag,
            "input_tokens": in_toks,
            "output_tokens": len(tok_times),
            "arrival_s": round(arr_s, 6),
            "engine_injected_s": round(float(rec.get("engine_injected_s", arr_s)), 6),
            "host_injection_lag_ms": round(max(0.0, (float(rec.get("engine_injected_s", arr_s)) - arr_s) * 1e3), 2),
            "first_token_s": round(first_s, 6),
            "finish_s": round(fin_s, 6),
            "ttft_ms": round(ttft_ms, 2),
            "tpot_ms": round(tpot_ms, 2),
            "max_itl_ms": round(req_max_itl_ms, 2),
            "e2e_ms": round(e2e_ms, 2),
        }

    wall_s = max(1e-6, (max(finishes_s) - min(arrivals_s)) if finishes_s and arrivals_s else 1e-6)

    non_empty_steps = [d for d in scheduler_decisions if int(d.get("total_tokens", 0)) > 0]
    prefill_only_steps = 0
    decode_only_steps = 0
    mixed_steps = 0
    decode_batch_sizes: List[int] = []
    preemption_count = 0

    for d in non_empty_steps:
        preemption_count += len(d.get("preempted_request_ids") or ())
        phase = str(d.get("step_phase") or "")
        dec_cnt = int(d.get("decode_req_count", 0))
        if phase == "prefill_only":
            prefill_only_steps += 1
        elif phase == "decode_only":
            decode_only_steps += 1
            if dec_cnt > 0:
                decode_batch_sizes.append(dec_cnt)
        else:
            mixed_steps += 1
            if dec_cnt > 0:
                decode_batch_sizes.append(dec_cnt)

    n_steps = len(non_empty_steps)
    summary: Dict[str, Any] = {
        "num_requests": len(request_records),
        "num_steps": n_steps,
        "prefill_only_steps": prefill_only_steps,
        "decode_only_steps": decode_only_steps,
        "mixed_steps": mixed_steps,
        "mixed_step_share_pct": round(100.0 * mixed_steps / max(1, n_steps), 2),
        "mean_decode_batch_size": round(sum(decode_batch_sizes) / max(1, len(decode_batch_sizes)), 2) if decode_batch_sizes else 0.0,
        "preemption_count": preemption_count,
        "ttft_mean_ms": round(sum(ttfts_ms) / max(1, len(ttfts_ms)), 2),
        "ttft_p50_ms": round(median(ttfts_ms), 2) if ttfts_ms else 0.0,
        "ttft_p90_ms": round(percentile(ttfts_ms, 90.0), 2),
        "tpot_mean_ms": round(sum(tpots_ms) / max(1, len(tpots_ms)), 2) if tpots_ms else 0.0,
        "tpot_p50_ms": round(median(tpots_ms), 2) if tpots_ms else 0.0,
        "tpot_p90_ms": round(percentile(tpots_ms, 90.0), 2) if tpots_ms else 0.0,
        "max_itl_ms": round(max(all_itls_ms), 2) if all_itls_ms else 0.0,
        "itl_p90_ms": round(percentile(all_itls_ms, 90.0), 2) if all_itls_ms else 0.0,
        "e2e_mean_ms": round(sum(e2es_ms) / max(1, len(e2es_ms)), 2),
        "e2e_p50_ms": round(median(e2es_ms), 2) if e2es_ms else 0.0,
        "e2e_p90_ms": round(percentile(e2es_ms, 90.0), 2),
        "e2e_max_ms": round(max(e2es_ms), 2) if e2es_ms else 0.0,
        "wall_time_s": round(wall_s, 4),
        "output_tok_per_s": round(total_out_toks / wall_s, 2),
        "total_tok_per_s": round((total_in_toks + total_out_toks) / wall_s, 2),
        "req_per_s": round(len(request_records) / wall_s, 3),
    }
    if cold_ttfts_ms or warm_ttfts_ms:
        summary["subcohorts"] = {
            "cold_prefix_leader_ttft_mean_ms": round(sum(cold_ttfts_ms) / max(1, len(cold_ttfts_ms)), 2) if cold_ttfts_ms else 0.0,
            "warm_prefix_follower_ttft_mean_ms": round(sum(warm_ttfts_ms) / max(1, len(warm_ttfts_ms)), 2) if warm_ttfts_ms else 0.0,
            "warm_prefix_follower_ttft_p90_ms": round(percentile(warm_ttfts_ms, 90.0), 2) if warm_ttfts_ms else 0.0,
        }
    if short_tpots_ms or long_ttfts_ms:
        summary.setdefault("subcohorts", {}).update(
            {
                "short_chat_tpot_mean_ms": round(sum(short_tpots_ms) / max(1, len(short_tpots_ms)), 2) if short_tpots_ms else 0.0,
                "short_chat_tpot_p90_ms": round(percentile(short_tpots_ms, 90.0), 2) if short_tpots_ms else 0.0,
                "short_chat_max_itl_ms": round(max(short_itls_ms), 2) if short_itls_ms else 0.0,
                "long_doc_ttft_mean_ms": round(sum(long_ttfts_ms) / max(1, len(long_ttfts_ms)), 2) if long_ttfts_ms else 0.0,
            }
        )
    return {
        "summary": summary,
        "requests": per_req_out,
    }


def parse_profile_step_window(spec: Optional[str]) -> Optional[Tuple[int, int]]:
    if not spec:
        return None
    parts = str(spec).strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"--profile-steps must have format START:END, got {spec!r}")
    start_step = int(parts[0])
    end_step = int(parts[1])
    if start_step < 0 or end_step <= start_step:
        raise ValueError(f"--profile-steps requires 0 <= START < END, got {spec!r}")
    return start_step, end_step


class C550TraceWorkerExtension:
    """注入每个 vLLM Worker 进程的 Kineto 轨迹抓取扩展（兼容 TP=1/2/4 与 `.110` qwen32_tp2_capture 规范）。"""

    def c550_rank_info(self) -> Dict[str, Any]:
        import torch
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

        device = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device)
        return {
            "rank": get_tensor_model_parallel_rank(),
            "world_size": get_tensor_model_parallel_world_size(),
            "local_rank": getattr(self, "local_rank", 0),
            "pid": os.getpid(),
            "current_device": int(device),
            "gpu_name": str(props.name),
            "gpu_uuid": str(getattr(props, "uuid", "")),
            "cuda_visible": os.getenv("CUDA_VISIBLE_DEVICES"),
            "maca_visible": os.getenv("MACA_VISIBLE_DEVICES"),
            "runner": type(self.model_runner).__qualname__ if hasattr(self, "model_runner") else None,
        }

    def c550_profile_start(self, directory: str) -> Dict[str, Any]:
        import torch

        torch.cuda.synchronize()
        info = self.c550_rank_info()
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        info["trace"] = str(root / f"rank{info['rank']}.trace.json.gz")
        params: Dict[str, Any] = {
            "activities": [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            "record_shapes": True,
        }
        exp = getattr(torch._C._profiler, "_ExperimentalConfig", None)
        if exp is not None and "capture_overload_names" in (exp.__init__.__doc__ or ""):
            params["experimental_config"] = exp(capture_overload_names=True)
        prof = torch.profiler.profile(**params)
        prof.__enter__()
        self._c550_step_number = 0
        self._c550_latest_step = -1
        self._c550_worker_steps: List[Dict[str, Any]] = []
        patches = ExitStack()
        for method_name in ("execute_model", "sample_tokens"):
            original = getattr(self, method_name, None)
            if original is None:
                continue

            def measured(*args: Any, _name: str = method_name, _method: Any = original, **kwargs: Any) -> Any:
                if _name == "execute_model":
                    step = self._c550_step_number
                    self._c550_step_number += 1
                    self._c550_latest_step = step
                else:
                    step = self._c550_latest_step
                started_ns = perf_counter_ns()
                with torch.profiler.record_function(f"c550_worker_step/{step}/{_name}"):
                    result = _method(*args, **kwargs)
                self._c550_worker_steps.append(
                    {
                        "step": step,
                        "method": _name,
                        "started_ns": started_ns,
                        "returned_ns": perf_counter_ns(),
                    }
                )
                return result

            patches.enter_context(patch.object(self, method_name, measured))
        self._c550_capture = (prof, info, patches)
        return info

    def c550_profile_stop(self) -> Dict[str, Any]:
        import torch

        prof, info, patches = self._c550_capture
        torch.cuda.synchronize()
        patches.close()
        prof.__exit__(None, None, None)
        prof.export_chrome_trace(info["trace"])
        del self._c550_capture
        info["worker_calls"] = self._c550_worker_steps
        return info


def invoke_worker_rpc(engine: Any, method: str, *args: Any) -> Any:
    core = engine.engine_core
    if hasattr(core, "collective_rpc"):
        return core.collective_rpc(method, args=args)
    inner = getattr(core, "engine_core", None)
    if inner is not None and hasattr(inner, "model_executor"):
        return inner.model_executor.collective_rpc(method, args=args)
    raise RuntimeError(f"Unable to dispatch worker RPC {method!r} on engine {type(engine)}")


def _resolve_vllm_scheduler(engine: Any) -> Any:
    ec = getattr(engine, "engine_core", None)
    if ec is not None:
        if hasattr(ec, "scheduler"):
            return ec.scheduler
        inner = getattr(ec, "engine_core", None)
        if inner is not None and hasattr(inner, "scheduler"):
            return inner.scheduler
    if hasattr(engine, "scheduler"):
        sched_attr = engine.scheduler
        return sched_attr[0] if isinstance(sched_attr, list) and sched_attr else sched_attr
    raise RuntimeError(f"Unable to locate vLLM V1 scheduler on engine {type(engine)}")


@contextmanager
def instrument_vllm_scheduler(
    engine: Any,
    prompt_lens_by_req: Mapping[str, int],
    decisions_out: List[Dict[str, Any]],
):
    """非侵入式拦截 vLLM V1 `scheduler.schedule`，精确统计混批步、Decode 批大小与 LIFO 抢占事件。"""
    scheduler = _resolve_vllm_scheduler(engine)
    original_schedule = scheduler.schedule
    computed_so_far: Dict[str, int] = {}

    def _id_set(queue_obj: Any) -> set[str]:
        ids: set[str] = set()
        for item in queue_obj or ():
            rid = getattr(item, "req_id", getattr(item, "request_id", None))
            if rid is not None:
                ids.add(str(rid))
        return ids

    def wrapped_schedule(*args: Any, **kwargs: Any) -> Any:
        pre_running = _id_set(getattr(scheduler, "running", ()))
        req_dict = getattr(scheduler, "requests", None)
        pre_req_computed: Dict[str, int] = {}
        if isinstance(req_dict, Mapping):
            for r_key, r_obj in req_dict.items():
                nc = getattr(r_obj, "num_computed_tokens", None)
                if nc is not None:
                    pre_req_computed[str(r_key)] = int(nc)

        result = original_schedule(*args, **kwargs)
        post_running = _id_set(getattr(scheduler, "running", ()))
        post_waiting = _id_set(getattr(scheduler, "waiting", ()))

        # 在任意 vLLM V1 版本下，本步从 running 退回 waiting 的请求即为被抢占驱逐请求
        preempted_ids = sorted((pre_running - post_running) & post_waiting)
        for p_id in preempted_ids:
            computed_so_far[p_id] = 0

        for nr in getattr(result, "scheduled_new_reqs", ()) or ():
            nr_id = str(getattr(nr, "req_id", ""))
            if nr_id:
                computed_so_far[nr_id] = int(getattr(nr, "num_computed_tokens", 0) or 0)

        sched_tok_map = {str(k): int(v) for k, v in dict(result.num_scheduled_tokens).items() if int(v) > 0}
        has_prefill = False
        has_decode = False
        decode_cnt = 0
        for rid, n_tok in sched_tok_map.items():
            prev_c = pre_req_computed.get(rid, computed_so_far.get(rid, 0))
            p_len = int(prompt_lens_by_req.get(rid, 0))
            if prev_c < p_len or n_tok > 1:
                has_prefill = True
            else:
                has_decode = True
                decode_cnt += 1
            computed_so_far[rid] = prev_c + n_tok

        if has_prefill and has_decode:
            step_phase = "mixed"
        elif has_prefill:
            step_phase = "prefill_only"
        else:
            step_phase = "decode_only"

        cached_obj = getattr(result, "scheduled_cached_reqs", None)
        cached_ids = list(getattr(cached_obj, "req_ids", ()) if cached_obj is not None else ())
        decisions_out.append(
            {
                "step_index": len(decisions_out),
                "total_tokens": int(result.total_num_scheduled_tokens),
                "num_scheduled_tokens": sched_tok_map,
                "new_request_ids": [str(r.req_id) for r in (getattr(result, "scheduled_new_reqs", ()) or ())],
                "cached_request_ids": [str(x) for x in cached_ids],
                "preempted_request_ids": preempted_ids,
                "step_phase": step_phase,
                "decode_req_count": decode_cnt,
            }
        )
        return result

    with patch.object(scheduler, "schedule", wrapped_schedule):
        yield


def _engine_key_for_workload(wdoc: Mapping[str, Any], enforce_eager: bool) -> Tuple[Any, ...]:
    eng = wdoc["engine"]
    return (
        str(eng.get("model_id", "")),
        int(eng["tp_size"]),
        int(eng.get("ep_size", 1)),
        int(eng["max_model_len"]),
        int(eng["max_num_batched_tokens"]),
        bool(eng["enable_prefix_caching"]),
        eng.get("num_gpu_blocks_override"),
        bool(enforce_eager),
    )


def _run_warmup_and_reset_cache(engine: Any, vocab_size: int) -> None:
    from vllm import SamplingParams

    warm_ids = _deterministic_token_span("__c550_engine_warmup_isolated__", 128, SAFE_MIN_TOKEN_ID, min(vocab_size - 2048, SAFE_MAX_TOKEN_CAP))
    sp = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True, detokenize=False)
    engine.add_request("__warmup_req_0__", {"prompt_token_ids": warm_ids}, sp)
    while engine.has_unfinished_requests():
        engine.step()
    reset_ok = False
    if hasattr(engine, "reset_prefix_cache"):
        reset_ok = bool(engine.reset_prefix_cache())
    if not reset_ok:
        ec = getattr(engine, "engine_core", None)
        if ec is not None and hasattr(ec, "reset_prefix_cache"):
            ec.reset_prefix_cache()


def execute_workload_on_engine(
    engine: Any,
    workload_doc: Mapping[str, Any],
    *,
    vocab_size: int,
    out_dir: Path,
    profile_window: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    from vllm import SamplingParams

    case_id = str(workload_doc["case_id"])
    reqs = list(workload_doc["requests"])
    prompts_by_req = build_deterministic_prompt_token_ids(workload_doc, vocab_size=vocab_size)
    prompt_lens_by_req = {rid: len(pids) for rid, pids in prompts_by_req.items()}
    sampling_by_req = {
        str(r["request_id"]): SamplingParams(
            temperature=0.0,
            max_tokens=int(r["output_tokens"]),
            ignore_eos=True,
            detokenize=False,
        )
        for r in reqs
    }

    _run_warmup_and_reset_cache(engine, vocab_size)

    arrival_mode = str(workload_doc.get("arrival_mode", "open_loop"))
    emitted_count: Dict[str, int] = {str(r["request_id"]): 0 for r in reqs}
    token_times_s: Dict[str, List[float]] = {str(r["request_id"]): [] for r in reqs}
    logical_arrival_s: Dict[str, float] = {}
    engine_injected_s: Dict[str, float] = {}
    finish_s: Dict[str, float] = {}
    scheduler_decisions: List[Dict[str, Any]] = []
    step_wall_records: List[Dict[str, Any]] = []

    profile_active = False
    rank_trace_infos: List[Dict[str, Any]] = []
    trace_dir = out_dir / "traces" / case_id

    with instrument_vllm_scheduler(engine, prompt_lens_by_req, scheduler_decisions):
        t0_ns = perf_counter_ns()
        step_idx = 0

        try:
            if arrival_mode == "closed_loop":
                concurrency = int(workload_doc["closed_loop_concurrency"])
                chains: List[List[Mapping[str, Any]]] = [reqs[c::concurrency] for c in range(concurrency)]
                next_pos = [1] * concurrency
                client_of: Dict[str, int] = {
                    str(r["request_id"]): c for c, ch in enumerate(chains) for r in ch
                }
                for c, ch in enumerate(chains):
                    if not ch:
                        continue
                    r0 = ch[0]
                    rid0 = str(r0["request_id"])
                    inj0_s = (perf_counter_ns() - t0_ns) / 1e9
                    logical_arrival_s[rid0] = float(r0.get("arrival_time_s", 0.0))
                    engine_injected_s[rid0] = inj0_s
                    engine.add_request(rid0, {"prompt_token_ids": prompts_by_req[rid0]}, sampling_by_req[rid0])

                while engine.has_unfinished_requests():
                    if profile_window is not None and not profile_active and step_idx == profile_window[0]:
                        invoke_worker_rpc(engine, "c550_profile_start", str(trace_dir))
                        profile_active = True

                    s_start_ns = perf_counter_ns()
                    outputs = engine.step()
                    s_end_ns = perf_counter_ns()
                    now_s = (s_end_ns - t0_ns) / 1e9
                    step_wall_records.append(
                        {
                            "step_index": step_idx,
                            "start_s": round((s_start_ns - t0_ns) / 1e9, 6),
                            "end_s": round(now_s, 6),
                            "duration_ms": round((s_end_ns - s_start_ns) / 1e6, 3),
                        }
                    )
                    step_idx += 1

                    if profile_window is not None and profile_active and step_idx == profile_window[1]:
                        rank_trace_infos = invoke_worker_rpc(engine, "c550_profile_stop")
                        profile_active = False

                    for seq_out in outputs:
                        rid = str(seq_out.request_id)
                        cur_toks = len(seq_out.outputs[0].token_ids)
                        delta = cur_toks - emitted_count[rid]
                        if delta > 0:
                            token_times_s[rid].extend([now_s] * delta)
                            emitted_count[rid] = cur_toks
                        if seq_out.finished and rid not in finish_s:
                            finish_s[rid] = now_s
                            c_id = client_of[rid]
                            pos = next_pos[c_id]
                            if pos < len(chains[c_id]):
                                nxt_req = chains[c_id][pos]
                                next_pos[c_id] += 1
                                nxt_id = str(nxt_req["request_id"])
                                logical_arrival_s[nxt_id] = now_s
                                engine_injected_s[nxt_id] = (perf_counter_ns() - t0_ns) / 1e9
                                engine.add_request(
                                    nxt_id,
                                    {"prompt_token_ids": prompts_by_req[nxt_id]},
                                    sampling_by_req[nxt_id],
                                )
            else:
                ordered_reqs = sorted(reqs, key=lambda r: float(r["arrival_time_s"]))
                next_idx = 0
                n_total = len(ordered_reqs)
                while next_idx < n_total or engine.has_unfinished_requests():
                    now_s = (perf_counter_ns() - t0_ns) / 1e9
                    while next_idx < n_total and float(ordered_reqs[next_idx]["arrival_time_s"]) <= now_s:
                        rq = ordered_reqs[next_idx]
                        rid = str(rq["request_id"])
                        # Open-loop 请求的客户端到达时刻必须保留规范逻辑到达时间戳，使同步阻塞 engine.step() 期间的真实排队等待完整计入 TTFT/E2E
                        logical_arrival_s[rid] = float(rq["arrival_time_s"])
                        engine_injected_s[rid] = (perf_counter_ns() - t0_ns) / 1e9
                        engine.add_request(rid, {"prompt_token_ids": prompts_by_req[rid]}, sampling_by_req[rid])
                        next_idx += 1

                    if not engine.has_unfinished_requests():
                        if next_idx < n_total:
                            wait_s = float(ordered_reqs[next_idx]["arrival_time_s"]) - ((perf_counter_ns() - t0_ns) / 1e9)
                            if wait_s > 0.001:
                                time.sleep(min(0.002, wait_s * 0.5))
                        continue

                    if profile_window is not None and not profile_active and step_idx == profile_window[0]:
                        invoke_worker_rpc(engine, "c550_profile_start", str(trace_dir))
                        profile_active = True

                    s_start_ns = perf_counter_ns()
                    outputs = engine.step()
                    s_end_ns = perf_counter_ns()
                    done_s = (s_end_ns - t0_ns) / 1e9
                    step_wall_records.append(
                        {
                            "step_index": step_idx,
                            "start_s": round((s_start_ns - t0_ns) / 1e9, 6),
                            "end_s": round(done_s, 6),
                            "duration_ms": round((s_end_ns - s_start_ns) / 1e6, 3),
                        }
                    )
                    step_idx += 1

                    if profile_window is not None and profile_active and step_idx == profile_window[1]:
                        rank_trace_infos = invoke_worker_rpc(engine, "c550_profile_stop")
                        profile_active = False

                    for seq_out in outputs:
                        rid = str(seq_out.request_id)
                        cur_toks = len(seq_out.outputs[0].token_ids)
                        delta = cur_toks - emitted_count[rid]
                        if delta > 0:
                            token_times_s[rid].extend([done_s] * delta)
                            emitted_count[rid] = cur_toks
                        if seq_out.finished and rid not in finish_s:
                            finish_s[rid] = done_s
        finally:
            if profile_active:
                rank_trace_infos = invoke_worker_rpc(engine, "c550_profile_stop")

    req_records = [
        {
            "request_id": str(r["request_id"]),
            "arrival_s": logical_arrival_s[str(r["request_id"])],
            "engine_injected_s": engine_injected_s[str(r["request_id"])],
            "finish_s": finish_s.get(str(r["request_id"])),
            "token_times_s": token_times_s[str(r["request_id"])],
        }
        for r in reqs
    ]
    aggregated = summarize_measured_run(workload_doc, req_records, scheduler_decisions)
    return {
        "schema_version": 1,
        "case_id": case_id,
        "scenario_id": workload_doc.get("scenario_id"),
        "measured_utc": utc_now_iso(),
        "engine_config": workload_doc["engine"],
        "summary": aggregated["summary"],
        "requests": aggregated["requests"],
        "scheduler_decisions": scheduler_decisions,
        "step_wall_records": step_wall_records,
        "kineto_traces": rank_trace_infos,
    }


def build_group_subprocess_cmd(
    *,
    python_exe: str,
    script_path: Path,
    model_dir: Path,
    out_dir: Path,
    gpu_memory_utilization: float,
    profile_steps: Optional[str],
    enforce_eager: bool,
    group_workload_paths: Sequence[Path],
) -> List[str]:
    cmd = [
        python_exe,
        str(script_path),
        "--_single-engine-group",
        "--model",
        str(model_dir),
        "--out-dir",
        str(out_dir),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
    ]
    if profile_steps:
        cmd.extend(["--profile-steps", str(profile_steps)])
    if enforce_eager:
        cmd.append("--enforce-eager")
    cmd.append("--workload")
    cmd.extend(str(wp) for wp in group_workload_paths)
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workload",
        nargs="+",
        required=True,
        help="一个或多个冻结工作负载 JSON 文件路径（或包含 *.json 的目录）",
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="实卡模型权重目录，如 /workspace/c550-perf-modeler/models/Qwen3-32B",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="实卡评测 JSON 与 Kineto Trace 输出目录",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.80,
        help="默认对齐 Uni3Sim 运行时策略 (0.80)；若工作负载指定 num_gpu_blocks_override 则以块数覆盖为准",
    )
    parser.add_argument(
        "--profile-steps",
        type=str,
        default=None,
        help="可选稳态 Kineto 抓包步区间 START:END（如 20:35），避免全过程抓包撑满磁盘",
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="可选开启 --enforce-eager 对照未融合无图路径",
    )
    parser.add_argument(
        "--_single-engine-group",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()

    profile_window = parse_profile_step_window(args.profile_steps)

    workload_paths: List[Path] = []
    for raw_w in args.workload:
        p = Path(raw_w)
        if p.is_dir():
            workload_paths.extend(sorted(p.glob("*.json")))
        else:
            workload_paths.append(p)
    if not workload_paths:
        raise ValueError("No workload JSON files found")

    model_dir = args.model.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 按引擎静态参数分组：同参数工作负载共享同一个驻留 LLMEngine 实例；跨参数引擎组采用独立子进程隔离以 100% 释放显存与 MCCL 通信域
    grouped_workloads: Dict[Tuple[Any, ...], List[Tuple[Path, Dict[str, Any]]]] = {}
    for wp in workload_paths:
        wdoc = json.loads(wp.read_text(encoding="utf-8"))
        key = _engine_key_for_workload(wdoc, args.enforce_eager)
        grouped_workloads.setdefault(key, []).append((wp.resolve(), wdoc))

    if len(grouped_workloads) > 1 and not args._single_engine_group:
        script_path = Path(__file__).resolve()
        total_groups = len(grouped_workloads)
        for g_idx, (eng_key, items) in enumerate(grouped_workloads.items(), start=1):
            case_names = [str(wd["case_id"]) for _, wd in items]
            print(
                f"[C550-Bench] Launching isolated subprocess for engine group {g_idx}/{total_groups} "
                f"{eng_key}: cases={case_names}",
                flush=True,
            )
            sub_cmd = build_group_subprocess_cmd(
                python_exe=sys.executable,
                script_path=script_path,
                model_dir=model_dir,
                out_dir=out_dir,
                gpu_memory_utilization=float(args.gpu_memory_utilization),
                profile_steps=args.profile_steps,
                enforce_eager=bool(args.enforce_eager),
                group_workload_paths=[wp for wp, _ in items],
            )
            subprocess.run(sub_cmd, check=True)
        return

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    script_dir = str(Path(__file__).resolve().parent)
    os.environ["PYTHONPATH"] = os.pathsep.join([script_dir, os.environ.get("PYTHONPATH", "")])
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    import torch
    from vllm import EngineArgs, LLMEngine

    model_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    vocab_size = int(model_cfg.get("vocab_size", 151936))

    for eng_key, items in grouped_workloads.items():
        sample_eng = items[0][1]["engine"]
        tp_size = int(sample_eng["tp_size"])
        ep_size = int(sample_eng.get("ep_size", 1))
        eng_kwargs: Dict[str, Any] = {
            "model": str(model_dir),
            "dtype": "bfloat16",
            "tensor_parallel_size": tp_size,
            "worker_extension_cls": "c550_real_serving_bench.C550TraceWorkerExtension",
            "enable_prefix_caching": bool(sample_eng["enable_prefix_caching"]),
            "disable_log_stats": True,
            "max_model_len": int(sample_eng["max_model_len"]),
            "max_num_batched_tokens": int(sample_eng["max_num_batched_tokens"]),
            "max_num_seqs": int(sample_eng.get("max_num_seqs", 256)),
            "gpu_memory_utilization": float(args.gpu_memory_utilization),
            "enforce_eager": bool(args.enforce_eager),
        }
        if tp_size > 1:
            eng_kwargs["distributed_executor_backend"] = "mp"
            eng_kwargs["disable_custom_all_reduce"] = True
        if ep_size > 1:
            eng_kwargs["enable_expert_parallel"] = True
        if sample_eng.get("num_gpu_blocks_override") is not None:
            eng_kwargs["num_gpu_blocks_override"] = int(sample_eng["num_gpu_blocks_override"])

        print(f"[C550-Bench] Initializing LLMEngine for group {eng_key}: {eng_kwargs}", flush=True)
        engine = LLMEngine.from_engine_args(EngineArgs(**eng_kwargs))
        rank_infos = invoke_worker_rpc(engine, "c550_rank_info")

        for wp, wdoc in items:
            cid = str(wdoc["case_id"])
            print(f"[C550-Bench] Running case {cid} from {wp.name} ...", flush=True)
            result_doc = execute_workload_on_engine(
                engine,
                wdoc,
                vocab_size=vocab_size,
                out_dir=out_dir,
                profile_window=profile_window,
            )
            result_doc["torch_version"] = torch.__version__
            result_doc["ranks"] = rank_infos
            out_file = out_dir / f"{cid}.real.json"
            atomic_write_json(out_file, result_doc)
            s = result_doc["summary"]
            print(
                f"[C550-Bench] Completed {cid}: TTFT_P50={s['ttft_p50_ms']:.2f}ms, "
                f"TPOT_P50={s['tpot_p50_ms']:.2f}ms, Max_ITL={s['max_itl_ms']:.2f}ms, "
                f"Out_tok/s={s['output_tok_per_s']:.2f}, Preemptions={s['preemption_count']} -> {out_file}",
                flush=True,
            )

        shutdown_fn = getattr(engine.engine_core, "shutdown", None)
        if callable(shutdown_fn):
            shutdown_fn()
        del engine
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
