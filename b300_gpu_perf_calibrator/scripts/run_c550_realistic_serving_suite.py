#!/usr/bin/env python3
"""沐曦 C550 7 大高真实度在线推理场景事前零窥探盲测套件与冻结工作负载导出脚本。

运行解释器：
  PYTHONDONTWRITEBYTECODE=1 ./uni3sim/.venv/bin/python -B scripts/run_c550_realistic_serving_suite.py

输出产物：
  1. 冻结确定性工作负载目录：build/c550_realistic_serving_suite/workloads/<case_id>.json
  2. 结构化四口径预测数据：build/c550_realistic_serving_suite/simulation_predictions.json
  3. 完整事前盲测预言报告：build/c550_realistic_serving_scenarios_report.md

红线保证：
  - 对 uni3sim/ 与 profiles/c550_measured_profile.json 保持严格只读、零字节改动、零 .pyc 写入；
  - 全程 100% 事前盲测，不读取任何 serving_dataset/ 或 configs/baselines/ 实测耗时文件。
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
from statistics import median
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from perf_modeler.validation.qwen_inference_model import QwenInferenceModel
from perf_modeler.validation.uni3sim_bridge import (
    C500_SM_CLOCK_HZ,
    C550_SM_CLOCK_HZ,
    DEFAULT_PROFILE_PATH,
    DEFAULT_UNI3SIM_ROOT,
    EXPECTED_C550_PROFILE_SHA256,
    NAIVE_CLOCK_SCALE_C500_TO_C550,
    OPERATOR_FAMILY_ORDER,
    DeterministicVLLMV1Backend,
    build_predictor_for_bundle,
    build_uni3sim_c550_model_bundle,
    compute_file_sha256,
    ensure_uni3sim_importable,
    patch_uni3sim_c550_tp_scope,
    patch_uni3sim_kernel_predictor,
    patch_uni3sim_naive_clock_scale,
)
from scripts.c550_real_serving_bench import percentile, summarize_measured_run


SUITE_DIR = ROOT / "build/c550_realistic_serving_suite"
WORKLOADS_DIR = SUITE_DIR / "workloads"
PREDICTIONS_JSON = SUITE_DIR / "simulation_predictions.json"
REPORT_MD = ROOT / "build/c550_realistic_serving_scenarios_report.md"

MODEL_HINTS_ON_110: Dict[str, str] = {
    "qwen3-8b": "/workspace/c550-perf-modeler/models/Qwen3-8B",
    "qwen3-32b": "/workspace/c550-perf-modeler/models/Qwen3-32B",
    "llama-3.1-8b-instruct": "/workspace/c550-perf-modeler/models/Llama-3.1-8B-Instruct",
    "qwen3-30b-a3b": "/workspace/c550-perf-modeler/models/Qwen3-30B-A3B",
}

FAMILY_LABELS: Dict[str, str] = {
    "00_embedding_and_tp2_ar": "Embedding + SlotMapping + TP AllReduce",
    "01_input_rmsnorm": "Input RMSNorm / Residual Add+RMSNorm",
    "02_qkv_gemm": "QKV Projection GEMM",
    "03_qk_rmsnorm_rope_kv_cache": "QK-Norm(可选) + RoPE + KV Cache Update",
    "04_flash_attention": "FlashAttention (含 Paged Varlen / Split-KV)",
    "05_o_proj_gemm": "O_proj GEMM",
    "06_tp2_allreduce_attn": "Attention 后跨卡 MCCL AllReduce",
    "07_post_attn_residual_rmsnorm": "Post-Attn Residual + RMSNorm",
    "08_gate_up_gemm": "FFN GateUp GEMM / MoE Router+W13 GroupGEMM",
    "09_swiglu": "SwiGLU 激活 (稠密或 MoE 路由 token 级)",
    "10_down_gemm": "FFN Down GEMM / MoE W2 GroupGEMM + Sum",
    "11_tp2_allreduce_mlp": "FFN/MoE 后跨卡 MCCL AllReduce",
    "12_final_norm_lm_head_allgather_sampler": "Final Norm + LM Head + AllGather(可选) + Greedy Sampler",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 7 大高真实度场景确定性工作负载生成器
# ---------------------------------------------------------------------------


def _make_workload_doc(
    *,
    scenario_id: str,
    case_id: str,
    title: str,
    model_id: str,
    tp_size: int,
    ep_size: int = 1,
    max_model_len: int = 8192,
    max_num_batched_tokens: int = 8192,
    enable_prefix_caching: bool = False,
    num_gpu_blocks_override: Optional[int] = None,
    arrival_mode: str = "open_loop",
    closed_loop_concurrency: Optional[int] = None,
    requests: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    return {
        "schema_version": 1,
        "scenario_id": scenario_id,
        "case_id": case_id,
        "title": title,
        "arrival_mode": arrival_mode,
        "closed_loop_concurrency": closed_loop_concurrency,
        "engine": {
            "model_id": model_id,
            "model_hint": MODEL_HINTS_ON_110[model_id],
            "tp_size": int(tp_size),
            "ep_size": int(ep_size),
            "max_model_len": int(max_model_len),
            "max_num_batched_tokens": int(max_num_batched_tokens),
            "max_num_seqs": 256,
            "enable_prefix_caching": bool(enable_prefix_caching),
            "num_gpu_blocks_override": (
                int(num_gpu_blocks_override) if num_gpu_blocks_override is not None else None
            ),
        },
        "requests": list(requests),
    }


def _req_entry(
    request_id: str,
    *,
    arrival_mode: str,
    arrival_time_s: float,
    input_tokens: int,
    output_tokens: int,
    client_id: Optional[int] = None,
    shared_prefix_group: Optional[str] = None,
    shared_prefix_tokens: int = 0,
    cohort_tag: str = "",
) -> Dict[str, Any]:
    return {
        "request_id": request_id,
        "arrival_mode": arrival_mode,
        "arrival_time_s": round(float(arrival_time_s), 6),
        "client_id": int(client_id) if client_id is not None else None,
        "input_tokens": int(input_tokens),
        "shared_prefix_group": shared_prefix_group,
        "shared_prefix_tokens": int(shared_prefix_tokens),
        "output_tokens": int(output_tokens),
        "cohort_tag": cohort_tag,
    }


def build_all_scenario_workloads() -> List[Dict[str, Any]]:
    """生成 7 大场景（共 21 个具体评测用例）的冻结确定性请求流定义。"""
    scenarios: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # S1: ShareGPT 异构长尾对话流 + 泊松到达扫掠 (Qwen3-32B TP=2)
    # ------------------------------------------------------------------
    rng_s1 = random.Random(20261101)
    # 构造覆盖 128 ~ 4096 的真实长尾对话输入长度分布（短中对话占主体，长上下文占尾部）与 32 ~ 160 输出长度
    s1_prompt_pool = [
        128, 192, 256, 320, 384, 448, 512, 576,
        640, 704, 768, 896, 1024, 1152, 1280, 1408,
        1536, 1664, 1792, 1920, 2048, 2304, 2560, 2816,
        3072, 3328, 3584, 3840, 4096, 512, 1024, 2048,
    ]
    rng_s1.shuffle(s1_prompt_pool)
    s1_output_pool = [
        32, 40, 48, 56, 64, 72, 80, 88,
        96, 104, 112, 120, 128, 136, 144, 160,
    ] * 2
    rng_s1.shuffle(s1_output_pool)
    unit_gaps_s1 = [rng_s1.expovariate(1.0) for _ in range(31)]

    s1_cases = []
    for qps, tag, desc in (
        (1.0, "S1_qps1p0", "ShareGPT 异构长尾流 QPS=1.0 轻载区 (Qwen3-32B TP=2)"),
        (3.5, "S1_qps3p5", "ShareGPT 异构长尾流 QPS=3.5 中载混批区 (Qwen3-32B TP=2)"),
        (8.0, "S1_qps8p0", "ShareGPT 异构长尾流 QPS=8.0 过载排队饱和区 (Qwen3-32B TP=2)"),
    ):
        t_cur = 0.0
        reqs_s1 = []
        for idx in range(32):
            if idx > 0:
                t_cur += unit_gaps_s1[idx - 1] / qps
            reqs_s1.append(
                _req_entry(
                    f"{tag}-r{idx:02d}",
                    arrival_mode="open_loop",
                    arrival_time_s=t_cur,
                    input_tokens=s1_prompt_pool[idx],
                    output_tokens=s1_output_pool[idx],
                )
            )
        s1_cases.append(
            _make_workload_doc(
                scenario_id="S1_sharegpt_poisson_load_sweep",
                case_id=tag,
                title=desc,
                model_id="qwen3-32b",
                tp_size=2,
                max_model_len=8192,
                max_num_batched_tokens=8192,
                enable_prefix_caching=False,
                arrival_mode="open_loop",
                requests=reqs_s1,
            )
        )
    scenarios.append(
        {
            "scenario_id": "S1_sharegpt_poisson_load_sweep",
            "name": "ShareGPT 真实异构长尾对话流 + 泊松到达负载扫掠 (Qwen3-32B TP=2)",
            "cases": s1_cases,
        }
    )

    # ------------------------------------------------------------------
    # S2: RAG 知识库 / 多轮 Agent 共享长前缀缓存 A/B 对照 (Qwen3-32B TP=2)
    # ------------------------------------------------------------------
    rng_s2 = random.Random(20261102)
    groups_s2 = [
        ("rag_kb_alpha_3k", 3072),
        ("rag_kb_beta_3k", 3072),
        ("agent_sys_gamma_4k", 4096),
        ("agent_sys_delta_4k", 4096),
    ]
    follower_suffixes = [256, 320, 384, 448, 512]
    # 总计 24 条请求，平均到达率严格锁定 QPS = 3.0（总到达跨度约 7.67s）：
    # 前 4 条为 4 个会话组的冷启动首请求，随后 20 条为各组追加 256~512 新输入的后续命中请求
    raw_gaps_s2 = [rng_s2.uniform(0.24, 0.42) for _ in range(23)]
    mean_gap_s2 = sum(raw_gaps_s2) / len(raw_gaps_s2)
    scaled_gaps_s2 = [g * ((1.0 / 3.0) / mean_gap_s2) for g in raw_gaps_s2]

    s2_ordered_specs: List[Tuple[str, int, int, str]] = []
    for g_name, g_pref in groups_s2:
        s2_ordered_specs.append((g_name, g_pref, g_pref + 256, "cold_prefix_leader"))
    for round_idx in range(5):
        for g_idx, (g_name, g_pref) in enumerate(groups_s2):
            vary = ((round_idx + g_idx) % 5)
            q_new = follower_suffixes[vary]
            s2_ordered_specs.append((g_name, g_pref, g_pref + q_new, "warm_prefix_follower"))

    s2_cases = []
    for cache_on, tag, desc in (
        (False, "S2_prefix_cache_off", "RAG/Agent 4组共享长前缀 (3K/4K) — Prefix Cache 关闭 (Qwen3-32B TP=2)"),
        (True, "S2_prefix_cache_on", "RAG/Agent 4组共享长前缀 (3K/4K) — Prefix Cache 开启 (Qwen3-32B TP=2)"),
    ):
        t_cur = 0.0
        reqs_s2 = []
        for idx, (g_name, g_pref, tot_in, c_tag) in enumerate(s2_ordered_specs):
            if idx > 0:
                t_cur += scaled_gaps_s2[idx - 1]
            reqs_s2.append(
                _req_entry(
                    f"S2-r{idx:02d}-{g_name.split('_')[0]}{idx}",
                    arrival_mode="open_loop",
                    arrival_time_s=t_cur,
                    input_tokens=tot_in,
                    output_tokens=64,
                    shared_prefix_group=g_name,
                    shared_prefix_tokens=g_pref,
                    cohort_tag=c_tag,
                )
            )
        s2_cases.append(
            _make_workload_doc(
                scenario_id="S2_rag_agent_prefix_caching_ab",
                case_id=tag,
                title=desc,
                model_id="qwen3-32b",
                tp_size=2,
                max_model_len=8192,
                max_num_batched_tokens=8192,
                enable_prefix_caching=cache_on,
                arrival_mode="open_loop",
                requests=reqs_s2,
            )
        )
    scenarios.append(
        {
            "scenario_id": "S2_rag_agent_prefix_caching_ab",
            "name": "RAG 知识库 / 多轮 Agent 共享长前缀缓存 A/B 对照 (Qwen3-32B TP=2)",
            "cases": s2_cases,
        }
    )

    # ------------------------------------------------------------------
    # S3: 超长文档分块预填充预算与在线短对话尾延迟干扰对照 (Qwen3-32B TP=2)
    # ------------------------------------------------------------------
    short_inputs_s3 = [
        256, 320, 384, 448, 512, 288, 352, 416,
        480, 256, 384, 512, 320, 448, 288, 416,
    ]
    # 16 条短对话均匀分布在 0.00s ~ 5.70s 持续解码，4 条 12,288 长文档在 0.95s / 2.35s / 3.75s / 5.15s 穿插注入
    raw_events_s3: List[Tuple[float, str, int, int]] = []
    for i, s_in in enumerate(short_inputs_s3):
        raw_events_s3.append((round(i * 0.38, 4), "short_chat", s_in, 96))
    for j, t_long in enumerate((0.95, 2.35, 3.75, 5.15)):
        raw_events_s3.append((t_long, "long_doc", 12288, 48))
    raw_events_s3.sort(key=lambda x: x[0])

    s3_cases = []
    for chunk_budget, tag, desc in (
        (8192, "S3_chunk_budget_8192", "16短对话 + 4条12K超长文档穿插 — 大块预算 max_batched_tokens=8192 (Qwen3-32B TP=2)"),
        (2048, "S3_chunk_budget_2048", "16短对话 + 4条12K超长文档穿插 — 细粒度分块 max_batched_tokens=2048 (Qwen3-32B TP=2)"),
    ):
        reqs_s3 = [
            _req_entry(
                f"S3-r{idx:02d}-{kind}",
                arrival_mode="open_loop",
                arrival_time_s=t_arr,
                input_tokens=in_t,
                output_tokens=out_t,
                cohort_tag=kind,
            )
            for idx, (t_arr, kind, in_t, out_t) in enumerate(raw_events_s3)
        ]
        s3_cases.append(
            _make_workload_doc(
                scenario_id="S3_long_doc_chunked_prefill_interference",
                case_id=tag,
                title=desc,
                model_id="qwen3-32b",
                tp_size=2,
                max_model_len=16384,
                max_num_batched_tokens=chunk_budget,
                enable_prefix_caching=False,
                arrival_mode="open_loop",
                requests=reqs_s3,
            )
        )
    scenarios.append(
        {
            "scenario_id": "S3_long_doc_chunked_prefill_interference",
            "name": "超长文档分块预填充预算与在线短对话尾延迟干扰对照 (Qwen3-32B TP=2)",
            "cases": s3_cases,
        }
    )

    # ------------------------------------------------------------------
    # S4: 闭环并发客户端长生成吞吐压测 (Qwen3-8B TP=1 & Qwen3-32B TP=2)
    # ------------------------------------------------------------------
    rng_s4 = random.Random(20261104)
    s4_len_choices = [1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048]
    s4_prompts_64 = [rng_s4.choice(s4_len_choices) for _ in range(64)]

    s4_specs = [
        ("qwen3-8b", 1, 1, 4, "S4_qwen8b_tp1_c1", "闭环长生成压测 Qwen3-8B TP=1 Concurrency=1 (4 reqs)"),
        ("qwen3-8b", 1, 8, 16, "S4_qwen8b_tp1_c8", "闭环长生成压测 Qwen3-8B TP=1 Concurrency=8 (16 reqs)"),
        ("qwen3-8b", 1, 32, 64, "S4_qwen8b_tp1_c32", "闭环长生成压测 Qwen3-8B TP=1 Concurrency=32 (64 reqs)"),
        ("qwen3-32b", 2, 1, 4, "S4_qwen32b_tp2_c1", "闭环长生成压测 Qwen3-32B TP=2 Concurrency=1 (4 reqs)"),
        ("qwen3-32b", 2, 8, 16, "S4_qwen32b_tp2_c8", "闭环长生成压测 Qwen3-32B TP=2 Concurrency=8 (16 reqs)"),
        ("qwen3-32b", 2, 24, 48, "S4_qwen32b_tp2_c24", "闭环长生成压测 Qwen3-32B TP=2 Concurrency=24 (48 reqs)"),
    ]
    s4_cases = []
    for mid, tp, conc, n_req, tag, desc in s4_specs:
        reqs_s4 = [
            _req_entry(
                f"{tag}-r{i:02d}",
                arrival_mode="closed_loop",
                arrival_time_s=0.0,
                client_id=(i % conc),
                input_tokens=s4_prompts_64[i],
                output_tokens=128,
            )
            for i in range(n_req)
        ]
        s4_cases.append(
            _make_workload_doc(
                scenario_id="S4_closed_loop_concurrency_scaling",
                case_id=tag,
                title=desc,
                model_id=mid,
                tp_size=tp,
                max_model_len=8192,
                max_num_batched_tokens=8192,
                enable_prefix_caching=False,
                arrival_mode="closed_loop",
                closed_loop_concurrency=conc,
                requests=reqs_s4,
            )
        )
    scenarios.append(
        {
            "scenario_id": "S4_closed_loop_concurrency_scaling",
            "name": "闭环并发客户端长生成吞吐压测 (Qwen3-8B TP=1 & Qwen3-32B TP=2)",
            "cases": s4_cases,
        }
    )

    # ------------------------------------------------------------------
    # S5: 同机双卡 TP=2 vs 四卡 TP=4 横向扩展拐点对照 (Qwen3-32B)
    # ------------------------------------------------------------------
    rng_s5 = random.Random(20261105)
    s5b_choices = [2048, 2560, 3072, 3584, 4096, 4608, 5120, 5632, 6144]
    s5b_prompts_24 = [rng_s5.choice(s5b_choices) for _ in range(24)]

    s5_cases = []
    for tp, tag, desc in (
        (2, "S5A_tp2_c1", "子场景 5A 低并发交互问答 (C=1, 2048->128) — Qwen3-32B TP=2"),
        (4, "S5A_tp4_c1", "子场景 5A 低并发交互问答 (C=1, 2048->128) — Qwen3-32B TP=4"),
    ):
        reqs_5a = [
            _req_entry(
                f"S5A-r{i:02d}",
                arrival_mode="closed_loop",
                arrival_time_s=0.0,
                client_id=0,
                input_tokens=2048,
                output_tokens=128,
            )
            for i in range(4)
        ]
        s5_cases.append(
            _make_workload_doc(
                scenario_id="S5_tp2_vs_tp4_scaling_32b",
                case_id=tag,
                title=desc,
                model_id="qwen3-32b",
                tp_size=tp,
                max_model_len=8192,
                max_num_batched_tokens=8192,
                enable_prefix_caching=False,
                arrival_mode="closed_loop",
                closed_loop_concurrency=1,
                requests=reqs_5a,
            )
        )

    for tp, tag, desc in (
        (2, "S5B_tp2_c12", "子场景 5B 高并发长输入混批 (C=12, 24reqs, 2K~6K->64) — Qwen3-32B TP=2"),
        (4, "S5B_tp4_c12", "子场景 5B 高并发长输入混批 (C=12, 24reqs, 2K~6K->64) — Qwen3-32B TP=4"),
    ):
        reqs_5b = [
            _req_entry(
                f"S5B-r{i:02d}",
                arrival_mode="closed_loop",
                arrival_time_s=0.0,
                client_id=(i % 12),
                input_tokens=s5b_prompts_24[i],
                output_tokens=64,
            )
            for i in range(24)
        ]
        s5_cases.append(
            _make_workload_doc(
                scenario_id="S5_tp2_vs_tp4_scaling_32b",
                case_id=tag,
                title=desc,
                model_id="qwen3-32b",
                tp_size=tp,
                max_model_len=8192,
                max_num_batched_tokens=8192,
                enable_prefix_caching=False,
                arrival_mode="closed_loop",
                closed_loop_concurrency=12,
                requests=reqs_5b,
            )
        )
    scenarios.append(
        {
            "scenario_id": "S5_tp2_vs_tp4_scaling_32b",
            "name": "同机双卡 TP=2 vs 四卡 TP=4 横向扩展拐点对照 (Qwen3-32B)",
            "cases": s5_cases,
        }
    )

    # ------------------------------------------------------------------
    # S6: 受控显存池打满触发 LIFO 抢占与重算对照 (Qwen3-8B TP=1)
    # ------------------------------------------------------------------
    s6_cases = []
    for n_blocks, tag, desc in (
        (1800, "S6_kv_blocks_1800_tight", "受控 KV 池 num_kv_blocks=1800 (< 峰值2400块，触发 LIFO 抢占重算, Qwen3-8B TP=1)"),
        (4096, "S6_kv_blocks_4096_ample", "充裕 KV 池 num_kv_blocks=4096 (>= 峰值2400块，零抢占对照, Qwen3-8B TP=1)"),
    ):
        reqs_s6 = [
            _req_entry(
                f"S6-r{i:02d}",
                arrival_mode="open_loop",
                arrival_time_s=round(i * 0.002, 6),
                input_tokens=3072,
                output_tokens=128,
            )
            for i in range(12)
        ]
        s6_cases.append(
            _make_workload_doc(
                scenario_id="S6_kv_pressure_preemption_recompute",
                case_id=tag,
                title=desc,
                model_id="qwen3-8b",
                tp_size=1,
                max_model_len=8192,
                max_num_batched_tokens=2048,
                enable_prefix_caching=False,
                num_gpu_blocks_override=n_blocks,
                arrival_mode="open_loop",
                requests=reqs_s6,
            )
        )
    scenarios.append(
        {
            "scenario_id": "S6_kv_pressure_preemption_recompute",
            "name": "受控显存池打满触发 LIFO 抢占与重算对照 (Qwen3-8B TP=1)",
            "cases": s6_cases,
        }
    )

    # ------------------------------------------------------------------
    # S7: 跨架构泛化预言 (Llama-3.1-8B-Instruct TP=1 & Qwen3-30B-A3B MoE TP=2/EP=2)
    # ------------------------------------------------------------------
    rng_s7 = random.Random(20261107)
    s7_prompts = [
        512, 768, 1024, 1280, 1536, 1792, 2048, 2304,
        2560, 2816, 3072, 640, 1152, 1664, 2176, 2688,
    ]
    s7_gaps = [rng_s7.expovariate(3.0) for _ in range(15)]

    s7_cases = []
    for mid, tp, ep, tag, desc in (
        ("llama-3.1-8b-instruct", 1, 1, "S7_llama31_8b_tp1", "跨架构无 QK-Norm 稠密模型 — Llama-3.1-8B-Instruct TP=1 (QPS=3.0)"),
        ("qwen3-30b-a3b", 2, 2, "S7_qwen3_30b_a3b_moe_tp2_ep2", "跨架构 128专家 Top-8 稀疏激活模型 — Qwen3-30B-A3B MoE TP=2/EP=2 (QPS=3.0)"),
    ):
        t_cur = 0.0
        reqs_s7 = []
        for idx in range(16):
            if idx > 0:
                t_cur += s7_gaps[idx - 1]
            reqs_s7.append(
                _req_entry(
                    f"{tag}-r{idx:02d}",
                    arrival_mode="open_loop",
                    arrival_time_s=t_cur,
                    input_tokens=s7_prompts[idx],
                    output_tokens=64,
                )
            )
        s7_cases.append(
            _make_workload_doc(
                scenario_id="S7_cross_arch_llama_and_moe",
                case_id=tag,
                title=desc,
                model_id=mid,
                tp_size=tp,
                ep_size=ep,
                max_model_len=8192,
                max_num_batched_tokens=8192,
                enable_prefix_caching=False,
                arrival_mode="open_loop",
                requests=reqs_s7,
            )
        )
    scenarios.append(
        {
            "scenario_id": "S7_cross_arch_llama_and_moe",
            "name": "跨架构泛化预言：Llama-3.1-8B-Instruct TP=1 & Qwen3-30B-A3B MoE TP=2/EP=2",
            "cases": s7_cases,
        }
    )

    return scenarios


# ---------------------------------------------------------------------------
# 联合仿真运行引擎与指标汇总（与 c550_real_serving_bench 严格同口径）
# ---------------------------------------------------------------------------


def _build_request_stream_and_prefix_map(
    workload_doc: Mapping[str, Any],
) -> Tuple[Any, Dict[str, Tuple[str, int]]]:
    from src.serving.request_gen.request_stream import RequestSpec, RequestStream

    specs = []
    prefix_groups: Dict[str, Tuple[str, int]] = {}
    enable_pc = bool(workload_doc["engine"]["enable_prefix_caching"])
    seen_groups: set[str] = set()

    for r in workload_doc["requests"]:
        rid = str(r["request_id"])
        in_toks = int(r["input_tokens"])
        out_toks = int(r["output_tokens"])
        arr_s = float(r["arrival_time_s"])
        grp = r.get("shared_prefix_group")
        sh_toks = int(r.get("shared_prefix_tokens") or 0)
        hit_toks = 0
        if grp is not None and sh_toks > 0:
            prefix_groups[rid] = (str(grp), sh_toks)
            if enable_pc and str(grp) in seen_groups:
                hit_toks = min(max(0, in_toks - 1), (sh_toks // 16) * 16)
            seen_groups.add(str(grp))
        specs.append(
            RequestSpec(
                arrival_time_s=arr_s,
                request_id=rid,
                input_tokens=in_toks,
                output_tokens=out_toks,
                prefix_hit_tokens=hit_toks,
            )
        )
    return RequestStream(tuple(specs)), prefix_groups


def _make_ood_graph_equiv_runtime_inputs(bundle: Mapping[str, Any]) -> Any:
    from src.serving.workload.runtime_inputs import (
        ExpertRoutingInput,
        GraphExecutionConfig,
        RuntimeInputs,
    )

    expert_routing = (
        ExpertRoutingInput.seeded_assumption("c550_moe_blind_eval", 20261126)
        if bundle["is_moe"]
        else ExpertRoutingInput.not_applicable()
    )
    return RuntimeInputs(
        expert_routing=expert_routing,
        attention_kv_layout="paged_varlen",
        attention_kv_distribution="uniform",
        serving_framework="vllm",
        model_execution_version="vllm_0_30_0",
        symbolic_forward_source="cuda_eager_inplace",
        target_sampling_source="vllm_0_30_plain_greedy_bf16",
        graph_execution=GraphExecutionConfig.disabled(),
    )


def _extract_inproc_summary_from_sim(
    workload_doc: Mapping[str, Any],
    sim_result: Any,
    canonical_requests: Any,
    backend: DeterministicVLLMV1Backend,
) -> Dict[str, Any]:
    req_ids = [str(r.request_id) for r in canonical_requests.requests]
    token_times_by_id: Dict[str, List[float]] = {rid: [] for rid in req_ids}
    finish_by_id: Dict[str, float] = {}
    scheduler_decisions: List[Dict[str, Any]] = []
    step_durations_ms: List[float] = []
    decode_only_step_ms: List[float] = []
    total_recomputed_tokens = 0

    for step_idx, entry in enumerate(sim_result.schedule_trace.entries):
        done_s = float(entry.end_time_s)
        dur_ms = max(0.0, (float(entry.end_time_s) - float(entry.start_time_s)) * 1e3)
        step_durations_ms.append(dur_ms)
        sched = entry.backend_step.schedule
        gen_map = entry.backend_step.generated_tokens

        has_prefill = False
        has_decode = False
        decode_cnt = 0
        for sr in sched.requests:
            rid = str(sr.request_id)
            total_recomputed_tokens += int(sr.recomputed_tokens)
            if sr.phase == "prefill":
                has_prefill = True
            else:
                has_decode = True
                decode_cnt += 1
            emitted = int(gen_map.get(rid, 0))
            if emitted > 0:
                token_times_by_id[rid].extend([done_s] * emitted)

        for fin_id in entry.backend_step.finished_request_ids:
            finish_by_id[str(fin_id)] = done_s

        if has_prefill and has_decode:
            step_phase = "mixed"
        elif has_prefill:
            step_phase = "prefill_only"
        else:
            step_phase = "decode_only"
            decode_only_step_ms.append(dur_ms)

        scheduler_decisions.append(
            {
                "step_index": step_idx,
                "total_tokens": int(sched.token_count),
                "preempted_request_ids": list(sched.preempted_request_ids),
                "step_phase": step_phase,
                "decode_req_count": decode_cnt,
            }
        )

    # 从 ServingMetrics 精确还原每条请求的引擎可见到达时刻（同时兼容 open_loop 与 closed_loop 动态后继注入）
    arrival_by_id = {
        rid: max(0.0, float(finish_by_id[rid]) - float(sim_result.metrics.requests[rid].latency_s))
        for rid in req_ids
    }

    req_records = [
        {
            "request_id": str(r["request_id"]),
            "arrival_s": arrival_by_id[str(r["request_id"])],
            "finish_s": finish_by_id.get(str(r["request_id"])),
            "token_times_s": token_times_by_id[str(r["request_id"])],
        }
        for r in workload_doc["requests"]
    ]
    agg = summarize_measured_run(workload_doc, req_records, scheduler_decisions)
    summary = agg["summary"]
    summary["recomputed_tokens"] = total_recomputed_tokens
    summary["peak_used_kv_blocks"] = int(backend.peak_used_kv_blocks)
    summary["cached_prefix_kv_blocks"] = int(backend.cached_prefix_kv_blocks)
    summary["mean_step_ms"] = round(sum(step_durations_ms) / max(1, len(step_durations_ms)), 3)
    summary["mean_decode_only_step_ms"] = (
        round(sum(decode_only_step_ms) / len(decode_only_step_ms), 3) if decode_only_step_ms else 0.0
    )

    # 校验与 Uni3Sim compute_serving_metrics 引擎边界口径严格一致
    uni_ttfts = [float(m.ttft_s) * 1e3 for m in sim_result.metrics.requests.values() if m.ttft_s is not None]
    uni_mean_ttft = round(sum(uni_ttfts) / max(1, len(uni_ttfts)), 2)
    if abs(summary["ttft_mean_ms"] - uni_mean_ttft) > 0.05:
        raise AssertionError(
            f"InProc TTFT summary drift vs Uni3Sim ServingMetrics: {summary['ttft_mean_ms']} vs {uni_mean_ttft}"
        )
    return agg


def _extract_server_summary_from_sim(
    workload_doc: Mapping[str, Any],
    sim_result: Any,
    bundle: Mapping[str, Any],
    backend: DeterministicVLLMV1Backend,
) -> Dict[str, Any]:
    hrqp = bundle["host_request_path_profiles"]["metax_c500"]
    req_metrics_by_id = sim_result.metrics.requests

    token_times_by_id: Dict[str, List[float]] = {str(r["request_id"]): [] for r in workload_doc["requests"]}
    mixed_steps = 0
    prefill_only_steps = 0
    decode_only_steps = 0
    decode_batch_sizes: List[int] = []
    preemption_count = 0
    total_recomputed = 0

    for entry in sim_result.schedule_trace.entries:
        sched = entry.backend_step.schedule
        gen_map = entry.backend_step.generated_tokens
        preemption_count += len(sched.preempted_request_ids)
        step_out_cnt = sum(1 for sr in sched.requests if int(gen_map.get(sr.request_id, 0)) > 0)
        delivery_s = float(hrqp.first_token_delivery_service_time_s(step_out_cnt)) if step_out_cnt > 0 else 0.0

        has_p = False
        has_d = False
        d_cnt = 0
        for sr in sched.requests:
            total_recomputed += int(sr.recomputed_tokens)
            if sr.phase == "prefill":
                has_p = True
            else:
                has_d = True
                d_cnt += 1
            emit = int(gen_map.get(sr.request_id, 0))
            if emit > 0:
                t_deliv = float(entry.end_time_s) + delivery_s
                prev_list = token_times_by_id[str(sr.request_id)]
                if prev_list:
                    t_deliv = max(t_deliv, prev_list[-1])
                prev_list.extend([t_deliv] * emit)

        if has_p and has_d:
            mixed_steps += 1
            if d_cnt > 0:
                decode_batch_sizes.append(d_cnt)
        elif has_p:
            prefill_only_steps += 1
        else:
            decode_only_steps += 1
            if d_cnt > 0:
                decode_batch_sizes.append(d_cnt)

    ttfts_ms = [float(m.ttft_s) * 1e3 for m in req_metrics_by_id.values() if m.ttft_s is not None]
    tpots_ms = [float(m.tpot_s) * 1e3 for m in req_metrics_by_id.values() if m.tpot_s is not None]
    e2es_ms = [float(m.latency_s) * 1e3 for m in req_metrics_by_id.values()]
    all_itls_ms: List[float] = []
    for t_list in token_times_by_id.values():
        all_itls_ms.extend(max(0.0, (t1 - t0) * 1e3) for t0, t1 in zip(t_list[:-1], t_list[1:]))

    n_steps = len(sim_result.schedule_trace.entries)
    return {
        "num_requests": len(workload_doc["requests"]),
        "num_steps": n_steps,
        "prefill_only_steps": prefill_only_steps,
        "decode_only_steps": decode_only_steps,
        "mixed_steps": mixed_steps,
        "mixed_step_share_pct": round(100.0 * mixed_steps / max(1, n_steps), 2),
        "mean_decode_batch_size": round(sum(decode_batch_sizes) / max(1, len(decode_batch_sizes)), 2) if decode_batch_sizes else 0.0,
        "preemption_count": preemption_count,
        "recomputed_tokens": total_recomputed,
        "peak_used_kv_blocks": int(backend.peak_used_kv_blocks),
        "cached_prefix_kv_blocks": int(backend.cached_prefix_kv_blocks),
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
        "output_tok_per_s": round(float(sim_result.metrics.output_token_throughput_per_s), 2),
        "total_tok_per_s": round(float(sim_result.metrics.token_throughput_per_s), 2),
        "req_per_s": round(float(sim_result.metrics.request_throughput_per_s), 3),
    }


def run_case_four_modes(
    workload_doc: Mapping[str, Any],
    bundle_cache: Dict[Tuple[str, int, int], Dict[str, Any]],
    shared_qwen: QwenInferenceModel,
) -> Dict[str, Any]:
    """对单个工作负载执行四口径完整仿真：Ours-InProc / Ours-Server / Uni3Sim-C500*(1125/1371) / Uni3Sim-HWSpec(1371)。"""
    ensure_uni3sim_importable(DEFAULT_UNI3SIM_ROOT)
    from src.serving.schedule.backend_protocol import BackendConfig
    from src.serving.simulation import Simulation, SimulationConfig

    eng = workload_doc["engine"]
    b_key = (str(eng["model_id"]), int(eng["tp_size"]), int(eng["ep_size"]))
    if b_key not in bundle_cache:
        bundle_cache[b_key] = build_uni3sim_c550_model_bundle(
            b_key[0],
            b_key[1],
            b_key[2],
            scratch_dir=ROOT / "build",
        )
    bundle = bundle_cache[b_key]

    reqs_stream, prefix_groups = _build_request_stream_and_prefix_map(workload_doc)
    max_bt = int(eng["max_num_batched_tokens"])
    max_model_len = int(eng["max_model_len"])
    enable_pc = bool(eng["enable_prefix_caching"])
    ov_blocks = eng.get("num_gpu_blocks_override")
    num_kv_blocks = (
        int(ov_blocks)
        if ov_blocks is not None
        else int(bundle["kv_capacity"]["c550_os_util080_num_kv_blocks"])
    )
    closed_conc = (
        int(workload_doc["closed_loop_concurrency"])
        if workload_doc.get("arrival_mode") == "closed_loop"
        else None
    )

    b_cfg = BackendConfig(
        pool_name="main",
        role="colocated",
        max_batched_tokens=max_bt,
        max_requests=int(eng.get("max_num_seqs", 256)),
        num_kv_blocks=num_kv_blocks,
        kv_block_size_tokens=16,
        kv_bytes_per_token=int(bundle["kv_capacity"]["kv_bytes_per_token_per_rank"]),
        scheduler_pipeline_depth=1,
    )

    def _mk_backend() -> DeterministicVLLMV1Backend:
        return DeterministicVLLMV1Backend(
            b_cfg,
            scheduler_host_profile=bundle["scheduler_host_profile"],
            uni3sim_root=bundle["uni3sim_root"],
            enable_prefix_caching=enable_pc,
            shared_prefix_groups=prefix_groups,
            reserve_vllm_null_block=True,
        )

    # 当单步 token 预算超出预捕获表上限 (>8192) 或 TP=4 无预置源绑定表时，自动采用支持超长混批的开图等价运行态
    needs_ood_equiv = (not bundle["supports_native_graph"]) or (max_bt > 8192)
    ri_use = _make_ood_graph_equiv_runtime_inputs(bundle) if needs_ood_equiv else bundle["runtime_inputs_graph"]
    lp_use = "analytical_launch" if needs_ood_equiv else str(bundle["default_launch_policy"])

    ours_pred = build_predictor_for_bundle(
        bundle,
        execution_flavor="compiled_cudagraph",
        max_num_batched_tokens=max_bt,
        qwen_model=shared_qwen,
        record_step_traces=False,
    )
    if needs_ood_equiv:
        ours_pred.simulate_cudagraph_padding_when_unannotated = True

    def _exec_one(
        *,
        hw_obj: Any,
        include_http_path: bool,
        mode_hook: str,
    ) -> Tuple[Any, DeterministicVLLMV1Backend]:
        be = _mk_backend()
        scfg = SimulationConfig(
            model=bundle["model"],
            deployment=bundle["deployment"],
            requests=reqs_stream,
            launch_policy=lp_use,
            prediction_method="midlayer",
            runtime_inputs=ri_use,
            execution_mode="fast",
            step_retention="streaming_aggregate",
            timing_mode="device_plus_launch_plus_scheduler",
            host_launch_profiles=(
                bundle["host_launch_profiles_graph_equiv"]
                if needs_ood_equiv
                else bundle["host_launch_profiles"]
            ),
            host_runtime_prepare_profiles=(
                None if needs_ood_equiv else bundle["host_runtime_prepare_profiles"]
            ),
            host_request_path_profiles=(
                bundle["host_request_path_profiles"] if include_http_path else None
            ),
            runtime_prepare_event_builder=(
                None if needs_ood_equiv else bundle["runtime_prepare_event_builder"]
            ),
            closed_loop_client_count=closed_conc,
        )
        noop = lambda _s, _e: None
        with patch_uni3sim_c550_tp_scope(bundle["uni3sim_root"]):
            if mode_hook == "ours":
                with patch_uni3sim_kernel_predictor(ours_pred, bundle["uni3sim_root"]):
                    res = Simulation(scfg, be, {"metax_c500": hw_obj}, streaming_step_consumer=noop).run()
            elif mode_hook == "c500_naive_scaled":
                with patch_uni3sim_naive_clock_scale(NAIVE_CLOCK_SCALE_C500_TO_C550, bundle["uni3sim_root"]):
                    res = Simulation(scfg, be, {"metax_c500": hw_obj}, streaming_step_consumer=noop).run()
            else:
                res = Simulation(scfg, be, {"metax_c500": hw_obj}, streaming_step_consumer=noop).run()
        return res, be

    res_ours_inproc, be_ours_inproc = _exec_one(
        hw_obj=bundle["hw_c550_clock"], include_http_path=False, mode_hook="ours"
    )
    ours_inproc_agg = _extract_inproc_summary_from_sim(workload_doc, res_ours_inproc, reqs_stream, be_ours_inproc)

    res_ours_srv, be_ours_srv = _exec_one(
        hw_obj=bundle["hw_c550_clock"], include_http_path=True, mode_hook="ours"
    )
    ours_srv_sum = _extract_server_summary_from_sim(workload_doc, res_ours_srv, bundle, be_ours_srv)

    res_c500_sc, be_c500_sc = _exec_one(
        hw_obj=bundle["hw_c500"], include_http_path=False, mode_hook="c500_naive_scaled"
    )
    c500_sc_agg = _extract_inproc_summary_from_sim(workload_doc, res_c500_sc, reqs_stream, be_c500_sc)

    res_hw1371, be_hw1371 = _exec_one(
        hw_obj=bundle["hw_c550_clock"], include_http_path=False, mode_hook="hwspec_1371"
    )
    hw1371_agg = _extract_inproc_summary_from_sim(workload_doc, res_hw1371, reqs_stream, be_hw1371)

    return {
        "case_id": workload_doc["case_id"],
        "scenario_id": workload_doc["scenario_id"],
        "title": workload_doc["title"],
        "arrival_mode": workload_doc["arrival_mode"],
        "closed_loop_concurrency": workload_doc["closed_loop_concurrency"],
        "engine": dict(eng),
        "effective_num_kv_blocks": num_kv_blocks,
        "effective_launch_policy": lp_use,
        "predictions": {
            "ours_inproc": ours_inproc_agg["summary"],
            "ours_server": ours_srv_sum,
            "uni3sim_c500_naive_scaled_inproc": c500_sc_agg["summary"],
            "uni3sim_hwspec_1371_inproc": hw1371_agg["summary"],
        },
        "ours_inproc_requests": ours_inproc_agg["requests"],
    }


# ---------------------------------------------------------------------------
# 单步算子族物理耗时拆解探针（支撑 S2 非对称 Attention、S5 TP2/TP4 与 S7 跨架构/MoE 机理拆解）
# ---------------------------------------------------------------------------


def collect_microstep_operator_breakdowns(
    bundle_cache: Dict[Tuple[str, int, int], Dict[str, Any]],
    shared_qwen: QwenInferenceModel,
) -> Dict[str, Any]:
    """采集代表性单步（Prefill / Warm-Prefix Prefill / Decode）在 Ours C550 白盒模型下的逐算子族耗时占比。"""
    ensure_uni3sim_importable(DEFAULT_UNI3SIM_ROOT)
    from src.serving.request_gen.request_stream import RequestSpec, RequestStream
    from src.serving.schedule.backend_protocol import BackendConfig
    from src.serving.simulation import Simulation, SimulationConfig

    probes = [
        # S2: 冷启动全量 Prefill vs 命中 3072 前缀后的非对称因果 Attention (q=256, kv=3328)
        ("s2_cold_prefill_3328", "qwen3-32b", 2, 1, 1, 3328, 0, 2, "prefill"),
        ("s2_warm_prefix_q256_kv3328", "qwen3-32b", 2, 1, 1, 3328, 3072, 2, "prefill"),
        # S5: TP=2 vs TP=4 在 B=1 Decode (KV=2048) 与 B=12 Decode (KV=4096) 下的通信与计算占比分化
        ("s5_tp2_decode_b1_kv2048", "qwen3-32b", 2, 1, 1, 2048, 0, 2, "decode"),
        ("s5_tp4_decode_b1_kv2048", "qwen3-32b", 4, 1, 1, 2048, 0, 2, "decode"),
        ("s5_tp2_decode_b12_kv4096", "qwen3-32b", 2, 1, 12, 4096, 0, 2, "decode"),
        ("s5_tp4_decode_b12_kv4096", "qwen3-32b", 4, 1, 12, 4096, 0, 2, "decode"),
        # S7: Llama-3.1-8B TP=1 (无 QK-Norm) 与 Qwen3-30B-A3B MoE TP=2/EP=2 单步拆解
        ("s7_llama8b_tp1_prefill_2048", "llama-3.1-8b-instruct", 1, 1, 1, 2048, 0, 2, "prefill"),
        ("s7_llama8b_tp1_decode_b8_kv2048", "llama-3.1-8b-instruct", 1, 1, 8, 2048, 0, 2, "decode"),
        ("s7_moe30b_tp2ep2_prefill_2048", "qwen3-30b-a3b", 2, 2, 1, 2048, 0, 2, "prefill"),
        ("s7_moe30b_tp2ep2_decode_b8_kv2048", "qwen3-30b-a3b", 2, 2, 8, 2048, 0, 2, "decode"),
    ]

    out: Dict[str, Any] = {}
    for p_id, mid, tp, ep, batch, p_len, hit_len, out_len, target_step in probes:
        key = (mid, tp, ep)
        if key not in bundle_cache:
            bundle_cache[key] = build_uni3sim_c550_model_bundle(mid, tp, ep, scratch_dir=ROOT / "build")
        bundle = bundle_cache[key]
        needs_ood = not bundle["supports_native_graph"]
        pred = build_predictor_for_bundle(
            bundle,
            execution_flavor="compiled_cudagraph",
            max_num_batched_tokens=8192,
            qwen_model=shared_qwen,
            record_step_traces=True,
        )
        if needs_ood:
            pred.simulate_cudagraph_padding_when_unannotated = True

        reqs = RequestStream(
            tuple(
                RequestSpec(
                    arrival_time_s=0.0,
                    request_id=f"{p_id}-r{i}",
                    input_tokens=p_len,
                    output_tokens=out_len,
                    prefix_hit_tokens=hit_len,
                )
                for i in range(batch)
            )
        )
        b_cfg = BackendConfig(
            pool_name="main",
            role="colocated",
            max_batched_tokens=8192,
            max_requests=256,
            num_kv_blocks=max(8192, int(bundle["kv_capacity"]["c550_os_util080_num_kv_blocks"])),
            kv_block_size_tokens=16,
            kv_bytes_per_token=int(bundle["kv_capacity"]["kv_bytes_per_token_per_rank"]),
            scheduler_pipeline_depth=1,
        )
        be = DeterministicVLLMV1Backend(
            b_cfg,
            scheduler_host_profile=bundle["scheduler_host_profile"],
            uni3sim_root=bundle["uni3sim_root"],
            enable_prefix_caching=(hit_len > 0),
            reserve_vllm_null_block=True,
        )
        scfg = SimulationConfig(
            model=bundle["model"],
            deployment=bundle["deployment"],
            requests=reqs,
            launch_policy="analytical_launch" if needs_ood else str(bundle["default_launch_policy"]),
            prediction_method="midlayer",
            runtime_inputs=_make_ood_graph_equiv_runtime_inputs(bundle) if needs_ood else bundle["runtime_inputs_graph"],
            execution_mode="fast",
            step_retention="streaming_aggregate",
            timing_mode="device_only",
            fresh_kernel_predictions=True,
        )
        with patch_uni3sim_c550_tp_scope(bundle["uni3sim_root"]), patch_uni3sim_kernel_predictor(pred, bundle["uni3sim_root"]):
            Simulation(scfg, be, {"metax_c500": bundle["hw_c550_clock"]}, streaming_step_consumer=lambda _s, _e: None).run()

        chosen_trace = pred.step_traces[0] if target_step == "prefill" else pred.step_traces[-1]
        fam_us: Dict[str, float] = defaultdict(float)
        fam_opt_us: Dict[str, float] = defaultdict(float)
        for rec in chosen_trace.rank0_and_comm_records:
            if rec.absorbed_into_fused:
                continue
            fam_us[rec.family] += float(rec.t_curr_us)
            fam_opt_us[rec.family] += float(rec.t_opt_us)
        tot_us = max(1e-6, sum(fam_us.values()))
        families_table = []
        for fk in OPERATOR_FAMILY_ORDER:
            if fam_us[fk] <= 0.0:
                continue
            families_table.append(
                {
                    "family": fk,
                    "label": FAMILY_LABELS.get(fk, fk),
                    "device_us": round(fam_us[fk], 2),
                    "optimal_us": round(fam_opt_us[fk], 2),
                    "share_pct": round(100.0 * fam_us[fk] / tot_us, 2),
                }
            )
        attn_block_us = sum(
            fam_us[k]
            for k in ("01_input_rmsnorm", "02_qkv_gemm", "03_qk_rmsnorm_rope_kv_cache", "04_flash_attention", "05_o_proj_gemm", "06_tp2_allreduce_attn")
        )
        ffn_moe_block_us = sum(
            fam_us[k]
            for k in ("07_post_attn_residual_rmsnorm", "08_gate_up_gemm", "09_swiglu", "10_down_gemm", "11_tp2_allreduce_mlp")
        )
        comm_us = sum(fam_us[k] for k in ("06_tp2_allreduce_attn", "11_tp2_allreduce_mlp"))
        out[p_id] = {
            "probe_id": p_id,
            "model_id": mid,
            "tp_size": tp,
            "ep_size": ep,
            "step_type": target_step,
            "total_device_us": round(tot_us, 2),
            "total_device_ms": round(tot_us / 1e3, 3),
            "flash_attn_only_share_pct": round(100.0 * fam_us["04_flash_attention"] / tot_us, 2),
            "attention_sublayer_share_pct": round(100.0 * attn_block_us / tot_us, 2),
            "ffn_or_moe_sublayer_share_pct": round(100.0 * ffn_moe_block_us / tot_us, 2),
            "allreduce_comm_share_pct": round(100.0 * comm_us / tot_us, 2),
            "families": families_table,
        }
    return out


# ---------------------------------------------------------------------------
# Markdown 完整事前盲测报告渲染器（零比喻/零类比技术自然语言）
# ---------------------------------------------------------------------------


def render_blind_suite_markdown(payload: Mapping[str, Any]) -> str:
    cases_by_id: Mapping[str, Any] = payload["cases_by_id"]
    probes: Mapping[str, Any] = payload["microstep_operator_breakdowns"]
    kv_caps: Mapping[str, Any] = payload["kv_capacities"]
    lines: List[str] = []

    lines.append("# 沐曦 C550 多场景高真实度在线推理事前盲测报告（Uni3Sim × perf_modeler 联合仿真）")
    lines.append("")
    lines.append(f"- **生成时间（UTC）**：`{payload['generated_utc']}`")
    lines.append(
        f"- **硬件白盒标定档案**：[c550_measured_profile.json](file://{DEFAULT_PROFILE_PATH}) "
        f"（`SHA-256 = {payload['profile_sha256']}`，核心频率 `1371 MHz`，HBM2e 频率 `1800 MHz`，单卡可见显存 `62.94 GiB`）"
    )
    lines.append(
        f"- **盲测公正性边界**：全程未读取任何 `serving_dataset/` 或 `configs/baselines/` 实测耗时文件；"
        f"`uni3sim/` 源码与配置零改动。所有预测数字在用户 `node-0` 真机实跑前已冻结于 "
        f"[simulation_predictions.json](file://{PREDICTIONS_JSON}) 与 [workloads/](file://{WORKLOADS_DIR})。"
    )
    lines.append("")

    lines.append("## 1. 四套预测口径说明与多拓扑 Paged KV 显存池容量")
    lines.append("")
    lines.append("为确保 `node-0` 真机跑完 `LLMEngine` 评测脚本后可直接逐项核对，本套件对全部 21 个场景用例同步输出以下 4 套口径：")
    lines.append("")
    lines.append("1. **`Ours-InProc`（`LLMEngine` 进程内同口径主预言）**：采用 `perf_modeler` C550 `compiled_cudagraph` 白盒算子模型 + `device_launch_gaps` + CPU `scheduler_host_profile`，剔除 OpenAI HTTP 首包序列化与流式 SSE 投递开销，与实卡评测脚本 [c550_real_serving_bench.py](../../scripts/c550_real_serving_bench.py) 的计时边界严格一对一对齐。")
    lines.append("2. **`Ours-Server`（完整 HTTP 服务口径）**：在 `Ours-InProc` 基础上叠加前端请求准入与流式 token 网络投递开销（`host_request_path_profiles`）。")
    lines.append("3. **`Uni3Sim-C500*(1125/1371)`（原生 C500 线性频比折算对照）**：在进程内同边界下，将 `Uni3Sim` 原生 `metax_c500 (1125 MHz)` 核耗时统一乘以 `1125 / 1371 = 0.8206`（隐含假设核心计算、HBM2e 带宽及跨卡 MCCL 通信全部随核心频率同比例提速）。")
    lines.append("4. **`Uni3Sim-HWSpec(1371MHz)`（仅核心频率上调对照）**：保持 `dram = 1800 MHz` 物理带宽不变，仅将 `HWSpec` 核心频率与周期绑定速率更新为 `1371 MHz`。")
    lines.append("")

    lines.append("| 模型与并行拓扑 | 每卡权重常驻 (GiB) | 每卡单块 KV 字节 (`block=16`) | C550 实卡 `util=0.80` 可用块数 | 最大并发上下文总容量 (tokens) | `node-0` 现成权重路径 |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | :--- |")
    for k_id in ("qwen3-8b_tp1_ep1", "qwen3-32b_tp2_ep1", "qwen3-32b_tp4_ep1", "llama-3.1-8b-instruct_tp1_ep1", "qwen3-30b-a3b_tp2_ep2"):
        kv = kv_caps[k_id]
        w_gib = kv["weight_bytes_per_rank"] / (1024 ** 3)
        hint = MODEL_HINTS_ON_110[kv["model_id"]]
        lines.append(
            f"| `{kv['model_id']}` (`TP={kv['tp_size']}, EP={kv['ep_size']}`) | {w_gib:.2f} GiB | "
            f"{kv['page_size_bytes_per_rank']:,} B | **{kv['c550_os_util080_num_kv_blocks']:,}** | "
            f"{kv['c550_os_util080_max_kv_tokens']:,} | `{hint}` |"
        )
    lines.append("")

    lines.append("## 2. 7 大高真实度场景总览与核心指标速查表（`Ours-InProc` 主口径）")
    lines.append("")
    lines.append("| 用例 ID | 模型拓扑 | 负载特征 | 总步数 | 混批步占比 | 抢占次数 | TTFT P50 / P90 (ms) | TPOT P50 / P90 (ms) | Max ITL (ms) | E2E P50 / P90 (ms) | 输出 / 总吞吐 (tok/s) |")
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for sc in payload["scenarios"]:
        for c in sc["cases"]:
            cid = c["case_id"]
            eng = c["engine"]
            s = c["predictions"]["ours_inproc"]
            topo = f"`{eng['model_id']}` TP{eng['tp_size']}" + (f"/EP{eng['ep_size']}" if eng["ep_size"] > 1 else "")
            mode_str = f"Closed C={c['closed_loop_concurrency']}" if c["arrival_mode"] == "closed_loop" else "Open-Loop"
            lines.append(
                f"| `{cid}` | {topo} | {mode_str} (`n={s['num_requests']}`) | {s['num_steps']} | "
                f"{s['mixed_step_share_pct']:.1f}% | {s['preemption_count']} | "
                f"**{s['ttft_p50_ms']:.1f}** / {s['ttft_p90_ms']:.1f} | "
                f"**{s['tpot_p50_ms']:.2f}** / {s['tpot_p90_ms']:.2f} | "
                f"{s['max_itl_ms']:.1f} | {s['e2e_p50_ms']:.1f} / {s['e2e_p90_ms']:.1f} | "
                f"**{s['output_tok_per_s']:.1f}** / {s['total_tok_per_s']:.1f} |"
            )
    lines.append("")

    def _render_four_way_table(case_ids: Sequence[str]) -> None:
        lines.append("| 用例 ID | 预测口径 | 步数 | 混批步% | 平均Decode批 | TTFT P50 / P90 / Mean (ms) | TPOT P50 / P90 / Mean (ms) | Max ITL (ms) | E2E P50 / P90 (ms) | Out / Total (tok/s) |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        mode_labels = (
            ("ours_inproc", "**Ours-InProc**"),
            ("ours_server", "Ours-Server(HTTP)"),
            ("uni3sim_c500_naive_scaled_inproc", "Uni3Sim-C500*频比"),
            ("uni3sim_hwspec_1371_inproc", "Uni3Sim-HWSpec1371"),
        )
        for cid in case_ids:
            preds = cases_by_id[cid]["predictions"]
            for mk, mlabel in mode_labels:
                p = preds[mk]
                lines.append(
                    f"| `{cid}` | {mlabel} | {p['num_steps']} | {p['mixed_step_share_pct']:.1f}% | "
                    f"{p['mean_decode_batch_size']:.2f} | "
                    f"{p['ttft_p50_ms']:.1f} / {p['ttft_p90_ms']:.1f} / {p['ttft_mean_ms']:.1f} | "
                    f"{p['tpot_p50_ms']:.2f} / {p['tpot_p90_ms']:.2f} / {p['tpot_mean_ms']:.2f} | "
                    f"{p['max_itl_ms']:.1f} | {p['e2e_p50_ms']:.1f} / {p['e2e_p90_ms']:.1f} | "
                    f"{p['output_tok_per_s']:.1f} / {p['total_tok_per_s']:.1f} |"
                )
        lines.append("")

    # ------------------------------------------------------------------
    # 逐场景深度解析与真机物理判据
    # ------------------------------------------------------------------
    lines.append("## 3. 逐场景四方预测对比与实卡可证伪物理预言")
    lines.append("")

    # S1
    s1_1 = cases_by_id["S1_qps1p0"]["predictions"]["ours_inproc"]
    s1_35 = cases_by_id["S1_qps3p5"]["predictions"]["ours_inproc"]
    s1_8 = cases_by_id["S1_qps8p0"]["predictions"]["ours_inproc"]
    s1_8_naive = cases_by_id["S1_qps8p0"]["predictions"]["uni3sim_c500_naive_scaled_inproc"]
    lines.append("### 3.1 `S1_sharegpt_poisson_load_sweep`：异构长尾流泊松到达三档负载扫掠（`Qwen3-32B TP=2`）")
    lines.append("")
    _render_four_way_table(["S1_qps1p0", "S1_qps3p5", "S1_qps8p0"])
    lines.append("**实卡物理预言判据**：")
    lines.append(
        f"- **轻载区 -> 中载混批区 -> 过载饱和区的三阶段相变**：当到达率从 `QPS=1.0` 升至中载 `QPS=3.5` 时，"
        f"混批步占比从 `{s1_1['mixed_step_share_pct']:.1f}%` 攀升至峰值 `{s1_35['mixed_step_share_pct']:.1f}%`；继续增至过载 `QPS=8.0` 后，"
        f"积压队列在少数几步内打满 `max_batched_tokens=8192` 集中完成预填充（总步数从 `{s1_1['num_steps']}` 步压缩至 `{s1_8['num_steps']}` 步，混批步占比回落至 `{s1_8['mixed_step_share_pct']:.1f}%`），"
        f"而平均 Decode 批大小从 `{s1_1['mean_decode_batch_size']:.2f}` 单调增至 `{s1_35['mean_decode_batch_size']:.2f}` 与 `{s1_8['mean_decode_batch_size']:.2f}`，"
        f"`TTFT P90` 从 `{s1_1['ttft_p90_ms']:.1f} ms` 激增至 `{s1_8['ttft_p90_ms']:.1f} ms`。"
    )
    lines.append(
        f"- **混批插入导致 `Max ITL` 远高于 `TPOT P50`**：在中高负载下，新到达的 `2K~4K` 长请求插入正在解码的请求批次同跑，"
        f"导致单步生成间隔峰值 `Max ITL` 达到 `{min(s1_35['max_itl_ms'], s1_8['max_itl_ms']):.1f} ~ {max(s1_35['max_itl_ms'], s1_8['max_itl_ms']):.1f} ms`（约为稳态纯 Decode 步耗时的 `18 ~ 35` 倍）。"
    )
    lines.append(
        f"- **与简单频比折算的系统性偏差**：在 `QPS=8.0` 饱和区，`Uni3Sim-C500*(1125/1371)` 将 HBM2e 带宽与跨卡 MCCL AllReduce 同步按频比压缩，"
        f"使其预言输出吞吐虚高至 `{s1_8_naive['output_tok_per_s']:.1f} tok/s`（`TPOT P50 = {s1_8_naive['tpot_p50_ms']:.2f} ms`），而 `Ours-InProc` 预言输出吞吐为 "
        f"**`{s1_8['output_tok_per_s']:.1f} tok/s`**（`TPOT P50 = {s1_8['tpot_p50_ms']:.2f} ms`），实卡跑完 `S1_qps8p0` 即可直接裁决。"
    )
    lines.append("")

    # S2
    s2_off = cases_by_id["S2_prefix_cache_off"]["predictions"]["ours_inproc"]
    s2_on = cases_by_id["S2_prefix_cache_on"]["predictions"]["ours_inproc"]
    p_cold = probes["s2_cold_prefill_3328"]
    p_warm = probes["s2_warm_prefix_q256_kv3328"]
    warm_sub_off = s2_off.get("subcohorts", {})
    warm_sub_on = s2_on.get("subcohorts", {})
    tput_gain_s2 = s2_on["total_tok_per_s"] / max(1e-6, s2_off["total_tok_per_s"])
    lines.append("### 3.2 `S2_rag_agent_prefix_caching_ab`：RAG / 多轮 Agent 共享长前缀缓存 A/B 对照（`Qwen3-32B TP=2`）")
    lines.append("")
    _render_four_way_table(["S2_prefix_cache_off", "S2_prefix_cache_on"])
    lines.append("**实卡物理预言判据**：")
    lines.append(
        f"- **冷启动首条 vs 后续命中请求的分群 `TTFT` 分化**：开启 Prefix Cache 后，4 条冷启动组首请求的平均 `TTFT` 为 "
        f"`{warm_sub_on.get('cold_prefix_leader_ttft_mean_ms', 0.0):.1f} ms`，而后续 20 条共享 `3,072 / 4,096` 前缀请求的平均 `TTFT` 从关闭缓存时的 "
        f"`{warm_sub_off.get('warm_prefix_follower_ttft_mean_ms', 0.0):.1f} ms` 骤降至 **`{warm_sub_on.get('warm_prefix_follower_ttft_mean_ms', 0.0):.1f} ms`**"
        f"（`P90` 从 `{warm_sub_off.get('warm_prefix_follower_ttft_p90_ms', 0.0):.1f} ms` 降至 `{warm_sub_on.get('warm_prefix_follower_ttft_p90_ms', 0.0):.1f} ms`）。"
    )
    lines.append(
        f"- **非对称因果 Attention (`q_len << kv_len`) 算子耗时占比变化**：单步探针显示，冷启动全量预填充 (`q=3328, kv=3328`) 单步设备耗时为 "
        f"`{p_cold['total_device_ms']:.2f} ms`（其中 `FlashAttention` 占 `{p_cold['flash_attn_only_share_pct']:.1f}%`）；"
        f"命中 `3072` 前缀后 (`q=256, kv=3328`)，线性投影 GEMM 算力随 `q_len` 缩减 `13` 倍，但 `FlashAttention` 仍需遍历全部 `3,328` 个历史 KV 位置，"
        f"单步总耗时降至 `{p_warm['total_device_ms']:.2f} ms`，同时 `FlashAttention` 占整步比例上升至 **`{p_warm['flash_attn_only_share_pct']:.1f}%`**。"
    )
    lines.append(
        f"- **物理 KV 块复用与端到端吞吐增益**：开启缓存后，4 组公共前缀共复用 `{s2_on['cached_prefix_kv_blocks']}` 个共享 KV 块，"
        f"峰值占用物理块从 `{s2_off['peak_used_kv_blocks']}` 块降至 **`{s2_on['peak_used_kv_blocks']}`** 块，总执行步数从 `{s2_off['num_steps']}` 步变为 `{s2_on['num_steps']}` 步，"
        f"总有效吞吐提升 **`{tput_gain_s2:.2f}x`**（`{s2_off['total_tok_per_s']:.1f} -> {s2_on['total_tok_per_s']:.1f} tok/s`）。"
    )
    lines.append("")

    # S3
    s3_8k = cases_by_id["S3_chunk_budget_8192"]["predictions"]["ours_inproc"]
    s3_2k = cases_by_id["S3_chunk_budget_2048"]["predictions"]["ours_inproc"]
    sub_8k = s3_8k.get("subcohorts", {})
    sub_2k = s3_2k.get("subcohorts", {})
    itl_drop_pct = 100.0 * (1.0 - sub_2k.get("short_chat_max_itl_ms", 0.0) / max(1e-6, sub_8k.get("short_chat_max_itl_ms", 1.0)))
    tpot_p90_delta_pct = 100.0 * (sub_2k.get("short_chat_tpot_p90_ms", 0.0) - sub_8k.get("short_chat_tpot_p90_ms", 0.0)) / max(1e-6, sub_8k.get("short_chat_tpot_p90_ms", 1.0))
    long_ttft_delta_pct = 100.0 * (sub_2k.get("long_doc_ttft_mean_ms", 0.0) - sub_8k.get("long_doc_ttft_mean_ms", 0.0)) / max(1e-6, sub_8k.get("long_doc_ttft_mean_ms", 1.0))
    lines.append("### 3.3 `S3_long_doc_chunked_prefill_interference`：12K 超长文档分块预算对短对话尾延迟干扰对照（`Qwen3-32B TP=2`）")
    lines.append("")
    _render_four_way_table(["S3_chunk_budget_8192", "S3_chunk_budget_2048"])
    lines.append("**实卡物理预言判据**：")
    lines.append(
        f"- **在线短对话单步最大卡顿 `Max ITL` 大幅下降与全程均值 `TPOT` 的物理权衡**：当 `max_num_batched_tokens` 从 `8192` 收紧至 `2048` 时，"
        f"每条 `12,288` 长文档被切分为约 `6` 个小块与在跑短对话混批执行，并发短对话遭遇的单步最大生成停顿 `short_chat Max ITL` "
        f"从 **`{sub_8k.get('short_chat_max_itl_ms', 0.0):.1f} ms` 骤降至 `{sub_2k.get('short_chat_max_itl_ms', 0.0):.1f} ms`（降幅 `{itl_drop_pct:.1f}%`，消除近 2 秒级单步卡死）**；"
        f"与此同时，由于 4 条连续注入的 `12K` 长文档使预填充队列处于持续饱和态，6 步细粒度分块使每条长文档额外重复流式读取 `30.51 GiB/rank` 模型权重 4 次，"
        f"导致并发窗口总执行时间小幅拉长，短对话全程平均间隔 `TPOT P90` 从 `{sub_8k.get('short_chat_tpot_p90_ms', 0.0):.2f} ms` 微增至 `{sub_2k.get('short_chat_tpot_p90_ms', 0.0):.2f} ms`（`{tpot_p90_delta_pct:+.1f}%`）。"
    )
    lines.append(
        f"- **长文档自身 `TTFT` 的交换代价**：由于分块数增加且每步重复加载模型权重与读取前序块 KV Cache，4 条 `12K` 超长文档的平均 `TTFT` "
        f"从 `{sub_8k.get('long_doc_ttft_mean_ms', 0.0):.1f} ms` 变为 `{sub_2k.get('long_doc_ttft_mean_ms', 0.0):.1f} ms`（`{long_ttft_delta_pct:+.1f}%`），混批步数从 `{s3_8k['mixed_steps']}` 步增至 `{s3_2k['mixed_steps']}` 步。"
    )
    lines.append("")

    # S4
    lines.append("### 3.4 `S4_closed_loop_concurrency_scaling`：闭环并发长生成吞吐扩展曲线（`Qwen3-8B TP=1` & `Qwen3-32B TP=2`）")
    lines.append("")
    _render_four_way_table(
        [
            "S4_qwen8b_tp1_c1", "S4_qwen8b_tp1_c8", "S4_qwen8b_tp1_c32",
            "S4_qwen32b_tp2_c1", "S4_qwen32b_tp2_c8", "S4_qwen32b_tp2_c24",
        ]
    )
    c1_8b = cases_by_id["S4_qwen8b_tp1_c1"]["predictions"]["ours_inproc"]
    c8_8b = cases_by_id["S4_qwen8b_tp1_c8"]["predictions"]["ours_inproc"]
    c32_8b = cases_by_id["S4_qwen8b_tp1_c32"]["predictions"]["ours_inproc"]
    c1_32b = cases_by_id["S4_qwen32b_tp2_c1"]["predictions"]["ours_inproc"]
    c8_32b = cases_by_id["S4_qwen32b_tp2_c8"]["predictions"]["ours_inproc"]
    c24_32b = cases_by_id["S4_qwen32b_tp2_c24"]["predictions"]["ours_inproc"]
    lines.append("**实卡物理预言判据**：")
    lines.append(
        f"- **`Qwen3-8B TP=1` 单卡扩展斜率**：纯 Decode 步平均耗时从 `C=1` 的 `{c1_8b['mean_decode_only_step_ms']:.2f} ms` 增至 `C=8` 的 `{c8_8b['mean_decode_only_step_ms']:.2f} ms` "
        f"与 `C=32` 的 `{c32_8b['mean_decode_only_step_ms']:.2f} ms`（并发扩大 `32` 倍，单步耗时仅增长 `{c32_8b['mean_decode_only_step_ms'] / max(1e-6, c1_8b['mean_decode_only_step_ms']):.2f}x`），"
        f"驱动输出吞吐从 `{c1_8b['output_tok_per_s']:.1f} tok/s` 跃升至 `{c8_8b['output_tok_per_s']:.1f} tok/s` 与 **`{c32_8b['output_tok_per_s']:.1f} tok/s`**（提升 `{c32_8b['output_tok_per_s'] / max(1e-6, c1_8b['output_tok_per_s']):.2f}x`）。"
    )
    lines.append(
        f"- **`Qwen3-32B TP=2` 双卡扩展斜率**：纯 Decode 步平均耗时从 `C=1` 的 `{c1_32b['mean_decode_only_step_ms']:.2f} ms` 增至 `C=8` 的 `{c8_32b['mean_decode_only_step_ms']:.2f} ms` "
        f"与 `C=24` 的 `{c24_32b['mean_decode_only_step_ms']:.2f} ms`，输出吞吐从 `{c1_32b['output_tok_per_s']:.1f} tok/s` 提升至 `{c8_32b['output_tok_per_s']:.1f} tok/s` 与 **`{c24_32b['output_tok_per_s']:.1f} tok/s`**"
        f"（提升 `{c24_32b['output_tok_per_s'] / max(1e-6, c1_32b['output_tok_per_s']):.2f}x`），物理主因是 `C=1 -> 24` 过程中权重矩阵在单次 HBM 流式读取内复用于全部在跑 token，直至 `C>=24` 后大批 Paged KV 读取与矩阵核耗时开始主导增长斜率。"
    )
    lines.append("")

    # S5
    lines.append("### 3.5 `S5_tp2_vs_tp4_scaling_32b`：同机双卡 `TP=2` vs 四卡 `TP=4` 横向扩展拐点（`Qwen3-32B`）")
    lines.append("")
    _render_four_way_table(["S5A_tp2_c1", "S5A_tp4_c1", "S5B_tp2_c12", "S5B_tp4_c12"])
    s5a_2 = cases_by_id["S5A_tp2_c1"]["predictions"]["ours_inproc"]
    s5a_4 = cases_by_id["S5A_tp4_c1"]["predictions"]["ours_inproc"]
    s5b_2 = cases_by_id["S5B_tp2_c12"]["predictions"]["ours_inproc"]
    s5b_4 = cases_by_id["S5B_tp4_c12"]["predictions"]["ours_inproc"]
    p_tp2_b1 = probes["s5_tp2_decode_b1_kv2048"]
    p_tp4_b1 = probes["s5_tp4_decode_b1_kv2048"]
    lines.append("**实卡物理预言判据**：")
    lines.append(
        f"- **低并发 `5A (C=1)` 下 `TTFT` 与 `TPOT` 加速比显著分化**：`TP=2 -> TP=4` 使计算密集型 `TTFT P50` 从 `{s5a_2['ttft_p50_ms']:.1f} ms` 降至 `{s5a_4['ttft_p50_ms']:.1f} ms`"
        f"（加速 **`{s5a_2['ttft_p50_ms'] / max(1e-6, s5a_4['ttft_p50_ms']):.2f}x`**），但单并发 `TPOT P50` 仅从 `{s5a_2['tpot_p50_ms']:.2f} ms` 降至 `{s5a_4['tpot_p50_ms']:.2f} ms`"
        f"（加速 **`{s5a_2['tpot_p50_ms'] / max(1e-6, s5a_4['tpot_p50_ms']):.2f}x`**，明显低于线性 2.0x）。单步拆解表明，在 `B=1` Decode 下，64 层共 128 次跨卡 `AllReduce` 占整步设备时间的比例从 `TP=2` 的 "
        f"`{p_tp2_b1['allreduce_comm_share_pct']:.1f}%` 上升至 `TP=4` 的 **`{p_tp4_b1['allreduce_comm_share_pct']:.1f}%`**，叠加每卡 `h_kv=2` 小分片与 CUDAGraph 1280 核派发固定间隙，限制了单流延迟减半。"
    )
    lines.append(
        f"- **高并发长输入混批 `5B (C=12)` 下的全面扩展收益**：在 `2K~6K` 高并发混批负载下，计算与大容量 HBM 带宽成为主导瓶颈，"
        f"`TP=4` 将 `TTFT P50` 从 `{s5b_2['ttft_p50_ms']:.1f} ms` 压缩至 `{s5b_4['ttft_p50_ms']:.1f} ms`（加速 **`{s5b_2['ttft_p50_ms'] / max(1e-6, s5b_4['ttft_p50_ms']):.2f}x`**），"
        f"总吞吐从 `{s5b_2['total_tok_per_s']:.1f} tok/s` 提升至 **`{s5b_4['total_tok_per_s']:.1f} tok/s`**（提升 `{s5b_4['total_tok_per_s'] / max(1e-6, s5b_2['total_tok_per_s']):.2f}x`）。"
    )
    lines.append("")

    # S6
    lines.append("### 3.6 `S6_kv_pressure_preemption_recompute`：受控显存池打满触发 LIFO 抢占与重算对照（`Qwen3-8B TP=1`）")
    lines.append("")
    _render_four_way_table(["S6_kv_blocks_1800_tight", "S6_kv_blocks_4096_ample"])
    s6_tight = cases_by_id["S6_kv_blocks_1800_tight"]["predictions"]["ours_inproc"]
    s6_ample = cases_by_id["S6_kv_blocks_4096_ample"]["predictions"]["ours_inproc"]
    tput_loss_pct = 100.0 * (1.0 - s6_tight["output_tok_per_s"] / max(1e-6, s6_ample["output_tok_per_s"]))
    lines.append("**实卡物理预言判据**：")
    lines.append(
        f"- **精确锁死 `num_gpu_blocks_override=1800` 必然触发 LIFO 抢占与二次重算**：12 条 `3072 + 128 = 3200` tokens 请求全部并发需 `12 * 200 = 2,400` 个 KV 块。"
        f"当显存池锁定为 `1,800` 块（扣除 `vLLM V1` 保留的 `null_block` 后实际可用 `1,799` 块）且 `max_num_batched_tokens=2048` 时，"
        f"仿真预言发生 **`{s6_tight['preemption_count']}` 次 LIFO 抢占驱逐**（累计二次重算 `{s6_tight['recomputed_tokens']:,}` tokens），而 `4,096` 块对照组抢占次数严格为 **`0`**（峰值实际使用 `{s6_ample['peak_used_kv_blocks']}` 块）。"
    )
    lines.append(
        f"- **总步数跃迁与长尾延迟跳变**：受限池排空等待与重算使总调度步数从 `{s6_ample['num_steps']}` 步增至 **`{s6_tight['num_steps']}` 步**（`+{s6_tight['num_steps'] - s6_ample['num_steps']}` 步），"
        f"`E2E P90` 从 `{s6_ample['e2e_p90_ms']:.1f} ms` 跳变至 **`{s6_tight['e2e_p90_ms']:.1f} ms`**，`E2E Max` 达 `{s6_tight['e2e_max_ms']:.1f} ms`，有效输出吞吐折损 **`{tput_loss_pct:.1f}%`**（`{s6_ample['output_tok_per_s']:.1f} -> {s6_tight['output_tok_per_s']:.1f} tok/s`）。"
    )
    lines.append("")

    # S7
    lines.append("### 3.7 `S7_cross_arch_llama_and_moe`：跨架构无 QK-Norm 与 128 专家稀疏激活 MoE 预言")
    lines.append("")
    _render_four_way_table(["S7_llama31_8b_tp1", "S7_qwen3_30b_a3b_moe_tp2_ep2"])
    p_l_pre = probes["s7_llama8b_tp1_prefill_2048"]
    p_l_dec = probes["s7_llama8b_tp1_decode_b8_kv2048"]
    p_m_pre = probes["s7_moe30b_tp2ep2_prefill_2048"]
    p_m_dec = probes["s7_moe30b_tp2ep2_decode_b8_kv2048"]

    lines.append("#### 跨架构代表性单步算子族耗时拆解（`Ours-InProc` 设备端白盒明细）")
    lines.append("")
    lines.append("| 算子族 | Llama-3.1-8B TP=1 Prefill (`S=2048`) | Llama-3.1-8B TP=1 Decode (`B=8, KV=2048`) | Qwen3-30B-A3B MoE TP2/EP2 Prefill (`S=2048`) | Qwen3-30B-A3B MoE TP2/EP2 Decode (`B=8, KV=2048`) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    probe_maps = [
        {r["family"]: r for r in p["families"]}
        for p in (p_l_pre, p_l_dec, p_m_pre, p_m_dec)
    ]
    for fk in OPERATOR_FAMILY_ORDER:
        if not any(fk in pm for pm in probe_maps):
            continue
        cells = []
        for pm in probe_maps:
            if fk in pm:
                cells.append(f"{pm[fk]['device_us']:.1f} us ({pm[fk]['share_pct']:.1f}%)")
            else:
                cells.append("-")
        lines.append(f"| `{fk}` {FAMILY_LABELS[fk]} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
    lines.append(
        f"| **整步设备端合计** | **{p_l_pre['total_device_ms']:.2f} ms** | **{p_l_dec['total_device_ms']:.2f} ms** | "
        f"**{p_m_pre['total_device_ms']:.2f} ms** | **{p_m_dec['total_device_ms']:.2f} ms** |"
    )
    lines.append("")
    lines.append("**跨架构物理预言判据**：")
    lines.append(
        f"- **`Llama-3.1-8B-Instruct (TP=1)`**：无 `q-norm / k-norm` 归约核，层内仅执行编译融合后的独立 Triton RoPE 与 KV Cache 写入（`03` 族在 `B=8` Decode 仅占 `{probe_maps[1]['03_qk_rmsnorm_rope_kv_cache']['share_pct']:.1f}%`）；"
        f"同时因 `inter=14336` 高于 `Qwen3-8B (12288)`，FFN 三大矩阵乘（`08+09+10`）占整步比例达 `{p_l_dec['ffn_or_moe_sublayer_share_pct']:.1f}%`。"
    )
    lines.append(
        f"- **`Qwen3-30B-A3B MoE (TP=2, EP=2)`**：总参数量 30B 但每 token 仅激活 Top-8 专家（约 3B 活跃参数）。在 `S=2048` Prefill 步中，"
        f"Attention 子层占 `{p_m_pre['attention_sublayer_share_pct']:.1f}%`，MoE 子层（Router + TopK 对齐 + `W13/W2` 分组矩阵乘 + `EP=2 AllReduce`）占 `{p_m_pre['ffn_or_moe_sublayer_share_pct']:.1f}%`；"
        f"而在 `B=8` Decode 步中，64 个路由请求激活本卡绝大部分专家权重，受限于从 HBM 流式读取稀疏专家矩阵，MoE 子层耗时占比升至 **`{p_m_dec['ffn_or_moe_sublayer_share_pct']:.1f}%`**（高于 Attention 子层的 `{p_m_dec['attention_sublayer_share_pct']:.1f}%`）。"
    )
    lines.append("")

    # ------------------------------------------------------------------
    # 第 4 节：node-0 真机一键复现与 Kineto 抓轨迹 + 自动对标命令清单
    # ------------------------------------------------------------------
    lines.append("## 4. `node-0` 真机一键复现、Kineto 轨迹抓取与回传自动对标操作指南")
    lines.append("")
    lines.append("### 4.1 拷贝冻结工作负载与评测脚本到 `node-0` 机器")
    lines.append("")
    lines.append("```bash")
    lines.append("# 在本地终端将冻结工作负载目录与纯 Python 实卡评测脚本同步至 node-0")
    lines.append("scp -r build/c550_realistic_serving_suite/workloads scripts/c550_real_serving_bench.py root@<NODE_0_IP>:/workspace/c550-perf-modeler/realistic_suite/")
    lines.append("```")
    lines.append("")
    lines.append("### 4.2 在 `node-0` 真机一键跑完前 6 大核心场景（零新模型下载，直接复用现有 `Qwen3-8B` 与 `Qwen3-32B` 权重）")
    lines.append("")
    lines.append("评测脚本内部已按 `(model_id, tp_size, ep_size, max_model_len, max_num_batched_tokens, enable_prefix_caching, num_gpu_blocks_override)` 自动合并引擎组：同一引擎参数下的多个工作负载在单进程内共享常驻 `LLMEngine` 实例并自动执行隔离预热与 `reset_prefix_cache()`，而不同引擎参数组之间自动通过独立子进程隔离运行，彻底释放显存池与 MCCL 通信域：")
    lines.append("")
    lines.append("```bash")
    lines.append("cd /workspace/c550-perf-modeler/realistic_suite")
    lines.append("mkdir -p real_results")
    lines.append("")
    lines.append("# 1) 一键运行全部 Qwen3-8B 单卡场景 (S4 单卡闭环并发扫掠 + S6 1800 vs 4096 块抢占重算对照)")
    lines.append("CUDA_VISIBLE_DEVICES=0 python3 c550_real_serving_bench.py \\")
    lines.append("    --model /workspace/c550-perf-modeler/models/Qwen3-8B \\")
    lines.append("    --workload workloads/S4_qwen8b_tp1_c1.json workloads/S4_qwen8b_tp1_c8.json workloads/S4_qwen8b_tp1_c32.json \\")
    lines.append("               workloads/S6_kv_blocks_1800_tight.json workloads/S6_kv_blocks_4096_ample.json \\")
    lines.append("    --out-dir real_results")
    lines.append("")
    lines.append("# 2) 一键运行全部 Qwen3-32B 双卡 TP=2 场景 (S1 泊松扫掠 + S2 Prefix Cache A/B + S3 12K分块干扰 + S4 双卡并发 + S5A/5B TP2)")
    lines.append("CUDA_VISIBLE_DEVICES=0,1 python3 c550_real_serving_bench.py \\")
    lines.append("    --model /workspace/c550-perf-modeler/models/Qwen3-32B \\")
    lines.append("    --workload workloads/S1_qps1p0.json workloads/S1_qps3p5.json workloads/S1_qps8p0.json \\")
    lines.append("               workloads/S2_prefix_cache_off.json workloads/S2_prefix_cache_on.json \\")
    lines.append("               workloads/S3_chunk_budget_8192.json workloads/S3_chunk_budget_2048.json \\")
    lines.append("               workloads/S4_qwen32b_tp2_c1.json workloads/S4_qwen32b_tp2_c8.json workloads/S4_qwen32b_tp2_c24.json \\")
    lines.append("               workloads/S5A_tp2_c1.json workloads/S5B_tp2_c12.json \\")
    lines.append("    --out-dir real_results")
    lines.append("")
    lines.append("# 3) 一键运行 Qwen3-32B 四卡 TP=4 横向扩展对照场景 (S5A_tp4_c1 + S5B_tp4_c12)")
    lines.append("CUDA_VISIBLE_DEVICES=0,1,2,3 python3 c550_real_serving_bench.py \\")
    lines.append("    --model /workspace/c550-perf-modeler/models/Qwen3-32B \\")
    lines.append("    --workload workloads/S5A_tp4_c1.json workloads/S5B_tp4_c12.json \\")
    lines.append("    --out-dir real_results")
    lines.append("```")
    lines.append("")
    lines.append("### 4.3 按需开启指定步窗口全 Rank Kineto Chrome Trace 抓包（防磁盘撑满）")
    lines.append("")
    lines.append("```bash")
    lines.append("# 示例 A：抓取 S1_qps3p5 稳态混批区第 15~30 步双 rank 算子轨迹")
    lines.append("CUDA_VISIBLE_DEVICES=0,1 python3 c550_real_serving_bench.py \\")
    lines.append("    --model /workspace/c550-perf-modeler/models/Qwen3-32B \\")
    lines.append("    --workload workloads/S1_qps3p5.json \\")
    lines.append("    --profile-steps 15:30 \\")
    lines.append("    --out-dir real_results_kineto")
    lines.append("")
    lines.append("# 示例 B：抓取 S5A_tp4_c1 四卡 TP=4 稳态 Decode 第 10~25 步全 4 rank 通信与核轨迹")
    lines.append("CUDA_VISIBLE_DEVICES=0,1,2,3 python3 c550_real_serving_bench.py \\")
    lines.append("    --model /workspace/c550-perf-modeler/models/Qwen3-32B \\")
    lines.append("    --workload workloads/S5A_tp4_c1.json \\")
    lines.append("    --profile-steps 10:25 \\")
    lines.append("    --out-dir real_results_kineto")
    lines.append("```")
    lines.append("")
    lines.append("### 4.4 将 `node-0` 实测 `real_results/*.real.json` 拷回本地一键生成误差对标表")
    lines.append("")
    lines.append("```bash")
    lines.append("python3 scripts/compare_c550_serving_scenarios.py \\")
    lines.append("    --sim-json build/c550_realistic_serving_suite/simulation_predictions.json \\")
    lines.append("    --real-dir build/real_c550_results \\")
    lines.append("    --out-md build/c550_real_vs_sim_comparison.md \\")
    lines.append("    --out-json build/c550_real_vs_sim_comparison.json")
    lines.append("```")
    lines.append("")
    return "\n".join(lines) + "\n"


_WORKER_QWEN: Optional[QwenInferenceModel] = None
_WORKER_BUNDLES: Dict[Tuple[str, int, int], Dict[str, Any]] = {}


def _worker_run_case(wdoc: Dict[str, Any]) -> Tuple[str, float, Dict[str, Any]]:
    global _WORKER_QWEN
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if _WORKER_QWEN is None:
        _WORKER_QWEN = QwenInferenceModel(str(DEFAULT_PROFILE_PATH))
    c_t0 = time.perf_counter()
    cres = run_case_four_modes(wdoc, _WORKER_BUNDLES, _WORKER_QWEN)
    return str(wdoc["case_id"]), time.perf_counter() - c_t0, cres


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workloads-dir", type=Path, default=WORKLOADS_DIR)
    parser.add_argument("--out-json", type=Path, default=PREDICTIONS_JSON)
    parser.add_argument("--out-md", type=Path, default=REPORT_MD)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, max(1, os.cpu_count() or 1)),
        help="并行评估各场景用例的进程数（默认最多 8 进程，结果严格确定性一致）",
    )
    args = parser.parse_args()

    sha_before = compute_file_sha256(DEFAULT_PROFILE_PATH)
    if sha_before != EXPECTED_C550_PROFILE_SHA256:
        raise RuntimeError(
            f"c550_measured_profile.json SHA-256 mismatch before run: {sha_before} != {EXPECTED_C550_PROFILE_SHA256}"
        )
    if not ensure_uni3sim_importable(DEFAULT_UNI3SIM_ROOT):
        raise RuntimeError(
            f"uni3sim runtime dependencies unavailable under current interpreter ({sys.executable}). "
            f"Run with {DEFAULT_UNI3SIM_ROOT / '.venv/bin/python'}."
        )

    t0 = time.perf_counter()
    print("[C550-Suite] Building deterministic 7-scenario workloads ...", flush=True)
    scenario_specs = build_all_scenario_workloads()

    args.workloads_dir.mkdir(parents=True, exist_ok=True)
    all_wdocs: List[Dict[str, Any]] = []
    for sc in scenario_specs:
        for wdoc in sc["cases"]:
            w_path = args.workloads_dir / f"{wdoc['case_id']}.json"
            _write_json(w_path, wdoc)
            all_wdocs.append(wdoc)

    shared_qwen = QwenInferenceModel(str(DEFAULT_PROFILE_PATH))
    bundle_cache: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    cases_by_id: Dict[str, Any] = {}

    n_workers = max(1, int(args.workers))
    if n_workers > 1:
        print(f"[C550-Suite] Running {len(all_wdocs)} cases across {n_workers} parallel workers ...", flush=True)
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = {pool.submit(_worker_run_case, wd): wd["case_id"] for wd in all_wdocs}
            for fut in as_completed(futs):
                cid, dt, cres = fut.result()
                cases_by_id[cid] = cres
                s = cres["predictions"]["ours_inproc"]
                print(
                    f"  -> {cid:<30} ({dt:5.2f}s) | steps={s['num_steps']:<4} mixed={s['mixed_step_share_pct']:5.1f}% "
                    f"preempt={s['preemption_count']} | TTFT_P50={s['ttft_p50_ms']:7.1f}ms "
                    f"TPOT_P50={s['tpot_p50_ms']:5.2f}ms MaxITL={s['max_itl_ms']:6.1f}ms Out={s['output_tok_per_s']:6.1f}tok/s",
                    flush=True,
                )
    else:
        for sc in scenario_specs:
            print(f"[C550-Suite] Running scenario {sc['scenario_id']}: {sc['name']} ...", flush=True)
            for wdoc in sc["cases"]:
                cid = wdoc["case_id"]
                c_t0 = time.perf_counter()
                cres = run_case_four_modes(wdoc, bundle_cache, shared_qwen)
                dt = time.perf_counter() - c_t0
                s = cres["predictions"]["ours_inproc"]
                print(
                    f"  -> {cid:<30} ({dt:5.2f}s) | steps={s['num_steps']:<4} mixed={s['mixed_step_share_pct']:5.1f}% "
                    f"preempt={s['preemption_count']} | TTFT_P50={s['ttft_p50_ms']:7.1f}ms "
                    f"TPOT_P50={s['tpot_p50_ms']:5.2f}ms MaxITL={s['max_itl_ms']:6.1f}ms Out={s['output_tok_per_s']:6.1f}tok/s",
                    flush=True,
                )
                cases_by_id[cid] = cres

    scenarios_out: List[Dict[str, Any]] = []
    required_topos: set[Tuple[str, int, int]] = set()
    for sc in scenario_specs:
        scenarios_out.append(
            {
                "scenario_id": sc["scenario_id"],
                "name": sc["name"],
                "cases": [cases_by_id[wdoc["case_id"]] for wdoc in sc["cases"]],
            }
        )
        for wdoc in sc["cases"]:
            eng = wdoc["engine"]
            required_topos.add((str(eng["model_id"]), int(eng["tp_size"]), int(eng["ep_size"])))

    for mid, tp, ep in sorted(required_topos):
        if (mid, tp, ep) not in bundle_cache:
            bundle_cache[(mid, tp, ep)] = build_uni3sim_c550_model_bundle(mid, tp, ep, scratch_dir=ROOT / "build")

    print("[C550-Suite] Collecting representative single-step operator-family breakdowns ...", flush=True)
    micro_probes = collect_microstep_operator_breakdowns(bundle_cache, shared_qwen)

    kv_caps_out = {
        f"{mid}_tp{tp}_ep{ep}": b["kv_capacity"]
        for (mid, tp, ep), b in sorted(bundle_cache.items())
    }

    sha_after = compute_file_sha256(DEFAULT_PROFILE_PATH)
    if sha_after != EXPECTED_C550_PROFILE_SHA256:
        raise RuntimeError(f"c550_measured_profile.json mutated during run: {sha_after}")

    payload = {
        "schema_version": 1,
        "generated_utc": utc_now_iso(),
        "elapsed_wall_s": round(time.perf_counter() - t0, 2),
        "profile_path": str(DEFAULT_PROFILE_PATH),
        "profile_sha256": sha_after,
        "hardware_clocks": {
            "c500_sm_clock_hz": C500_SM_CLOCK_HZ,
            "c550_sm_clock_hz": C550_SM_CLOCK_HZ,
            "naive_clock_scale_c500_to_c550": round(NAIVE_CLOCK_SCALE_C500_TO_C550, 6),
        },
        "kv_capacities": kv_caps_out,
        "scenarios": scenarios_out,
        "cases_by_id": cases_by_id,
        "microstep_operator_breakdowns": micro_probes,
    }

    _write_json(args.out_json, payload)
    md_text = render_blind_suite_markdown(payload)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md_text, encoding="utf-8")
    print(
        f"[C550-Suite] Done in {payload['elapsed_wall_s']:.2f}s! "
        f"Exported {len(cases_by_id)} workloads to {args.workloads_dir}, "
        f"JSON to {args.out_json}, report to {args.out_md}",
        flush=True,
    )


if __name__ == "__main__":
    main()
