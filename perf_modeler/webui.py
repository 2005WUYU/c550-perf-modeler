"""高信息密度、全链路白盒逻辑拆解本地交互工作台 (WebUI Workbench)。

覆盖四大核心拆解视图（纯 Python 标准库零外部依赖）：
1. 单算子寻优与五步物理拆解（支持 90×20 标准算子库、PyTorch 数学公式直输自动提取、自定义 KernelSpec JSON、以及实时硬件参数覆写对比）
2. 端到端推理联合仿真拆解（Uni3Sim × perf_modeler：显存 KV 账本、7 大场景 21 组四口径排队/混批对比、单步逐算子族微秒拆解与次优比定位）
3. 真机实测对齐与盲测审计（第 6 模块 28 组耗时 + 29 组防选反盲测、Qwen3-4B/8B/32B 真机 vLLM 轨迹核对、1800 全集切片与天花板不穿透审计）
4. 硬件校准档案与白盒参数溯源（五大硬件能力域 S0/S1/S2 指标明细与最小二乘/物理定律拟合溯源表）
"""

import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from shutil import copyfileobj
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import urllib.parse

from .catalog.registry import (
    OPERATOR_REGISTRY,
    generate_operator_configs,
    list_catalog_operators,
)
from .core.engine import PerfModelingPlatform
from .extractor import extract_kernel_spec
from .extractor.source_reader import read_tensor_function
from .operator_entry import _kernel_body, evaluate_source
from .schemas.kernel_schema import KernelSpec
from .schemas.profile_schema import HardwareProfile
from .schemas.types import (
    DType,
    Domain,
    ExecutionMode,
    PowerStateMode,
)
from .vllm_contract_evidence import AUDIT_STORE as CONTRACT_STORE, VLLM_AUDIT_HTML as CONTRACT_EVIDENCE_HTML
from .vllm_audit_view import AUDIT_STORE, VLLM_AUDIT_HTML

WS_ROOT = Path(__file__).resolve().parents[1]

PYTORCH_TEMPLATES: List[Dict[str, Any]] = [
    {
        "id": "residual_rmsnorm_swiglu",
        "title": "残差相加 + RMSNorm + SwiGLU MLP",
        "fn_name": "residual_rmsnorm_swiglu_ref",
        "domain": "llm_inference",
        "code": (
            "import torch\n"
            "import torch.nn.functional as F\n\n"
            "def residual_rmsnorm_swiglu_ref(x, residual, norm_weight, w_gate, w_up, w_down):\n"
            "    h = x + residual\n"
            "    var = h.pow(2).mean(dim=-1, keepdim=True)\n"
            "    h_norm = h * torch.rsqrt(var + 1e-6) * norm_weight\n"
            "    gate = F.linear(h_norm, w_gate)\n"
            "    up = F.linear(h_norm, w_up)\n"
            "    act = F.silu(gate) * up\n"
            "    return F.linear(act, w_down)\n"
        ),
        "inputs": {
            "x": {"shape": [32, 4096], "dtype": "bf16"},
            "residual": {"shape": [32, 4096], "dtype": "bf16"},
            "norm_weight": {"shape": [4096], "dtype": "bf16", "role": "weight"},
            "w_gate": {"shape": [11008, 4096], "dtype": "bf16", "role": "weight"},
            "w_up": {"shape": [11008, 4096], "dtype": "bf16", "role": "weight"},
            "w_down": {"shape": [4096, 11008], "dtype": "bf16", "role": "weight"},
        },
    },
    {
        "id": "rope_qknorm_gqa",
        "title": "融合 QK-RMSNorm + RoPE + GQA 注意力",
        "fn_name": "fused_rope_qknorm_gqa_ref",
        "domain": "llm_inference",
        "code": (
            "import math\n"
            "import torch\n"
            "import torch.nn.functional as F\n\n"
            "def fused_rope_qknorm_gqa_ref(q, k, v, q_weight, k_weight, cos, sin):\n"
            "    q = F.rms_norm(q, (q.size(-1),), q_weight)\n"
            "    k = F.rms_norm(k, (k.size(-1),), k_weight)\n"
            "    q1, q2 = q.chunk(2, dim=-1)\n"
            "    k1, k2 = k.chunk(2, dim=-1)\n"
            "    q_rot = torch.cat([-q2, q1], dim=-1)\n"
            "    k_rot = torch.cat([-k2, k1], dim=-1)\n"
            "    q = q * cos + q_rot * sin\n"
            "    k = k * cos + k_rot * sin\n"
            "    k_exp = k.repeat_interleave(q.size(1) // k.size(1), dim=1)\n"
            "    v_exp = v.repeat_interleave(q.size(1) // v.size(1), dim=1)\n"
            "    scores = torch.matmul(q, k_exp.transpose(-2, -1)) * (1.0 / math.sqrt(q.size(-1)))\n"
            "    probs = F.softmax(scores, dim=-1)\n"
            "    return torch.matmul(probs, v_exp)\n"
        ),
        "inputs": {
            "q": {"shape": [2, 32, 1024, 128], "dtype": "bf16"},
            "k": {"shape": [2, 4, 1024, 128], "dtype": "bf16"},
            "v": {"shape": [2, 4, 1024, 128], "dtype": "bf16"},
            "q_weight": {"shape": [128], "dtype": "bf16", "role": "weight"},
            "k_weight": {"shape": [128], "dtype": "bf16", "role": "weight"},
            "cos": {"shape": [1, 1, 1024, 128], "dtype": "bf16"},
            "sin": {"shape": [1, 1, 1024, 128], "dtype": "bf16"},
        },
    },
    {
        "id": "long_row_residual_rmsnorm",
        "title": "长向量 Residual + RMSNorm [32, 32768] (Split-K 防溢出典型例)",
        "fn_name": "long_row_rmsnorm_ref",
        "domain": "llm_inference",
        "code": (
            "import torch\n\n"
            "def long_row_rmsnorm_ref(x, residual, weight):\n"
            "    h = x + residual\n"
            "    var = h.pow(2).mean(dim=-1, keepdim=True)\n"
            "    return h * torch.rsqrt(var + 1e-6) * weight\n"
        ),
        "inputs": {
            "x": {"shape": [32, 32768], "dtype": "fp16"},
            "residual": {"shape": [32, 32768], "dtype": "fp16"},
            "weight": {"shape": [32768], "dtype": "fp16", "role": "weight"},
        },
    },
    {
        "id": "jagged_gather_scatter",
        "title": "搜推稀疏嵌入查表 + 热点原子散射累加",
        "fn_name": "jagged_gather_hot_scatter_ref",
        "domain": "search_rec",
        "code": (
            "import torch.nn.functional as F\n\n"
            "def jagged_gather_hot_scatter_ref(embed_table, gather_ids, dst_buckets, scatter_ids, scale):\n"
            "    gathered = F.embedding(gather_ids, embed_table)\n"
            "    scaled = gathered * scale\n"
            "    return dst_buckets.index_add(0, scatter_ids, scaled)\n"
        ),
        "inputs": {
            "embed_table": {"shape": [65536, 128], "dtype": "fp16", "role": "weight"},
            "gather_ids": {"shape": [4096], "dtype": "int32"},
            "dst_buckets": {"shape": [1024, 128], "dtype": "fp32", "role": "inout"},
            "scatter_ids": {"shape": [4096], "dtype": "int32"},
            "scale": {"shape": [4096, 1], "dtype": "fp16"},
        },
    },
]


_load_fn_from_code_string = read_tensor_function


def _apply_hw_overrides(base_prof: HardwareProfile, overrides: Optional[Dict[str, Any]]) -> HardwareProfile:
    if not overrides:
        return base_prof
    prof = copy.deepcopy(base_prof)
    changed = False

    if overrides.get("cu_count") is not None:
        val = max(1, int(overrides["cu_count"]))
        if val != prof.quota.cu_count:
            scale_cu = val / max(1, prof.quota.cu_count)
            prof.quota.cu_count = val
            for u in prof.compute.units.values():
                u.peak_rate_tops_burst *= scale_cu
                u.peak_rate_tops_sustained *= scale_cu
            changed = True

    if overrides.get("clock_mhz") is not None:
        clk = max(100.0, float(overrides["clock_mhz"]))
        if abs(clk - prof.quota.active_clock_mhz_burst) > 1e-3:
            scale_clk = clk / max(1.0, prof.quota.active_clock_mhz_burst)
            prof.quota.active_clock_mhz_burst = clk
            prof.quota.active_clock_mhz_sustained = round(prof.quota.active_clock_mhz_sustained * scale_clk, 1)
            for u in prof.compute.units.values():
                u.peak_rate_tops_burst *= scale_clk
                u.peak_rate_tops_sustained *= scale_clk
            changed = True

    if overrides.get("hbm_bw_gbs") is not None:
        bw = max(50.0, float(overrides["hbm_bw_gbs"]))
        if abs(bw - prof.memory.hbm_peak_bw_1r1w_vec4_gbs) > 1e-3:
            scale_bw = bw / max(1.0, prof.memory.hbm_peak_bw_1r1w_vec4_gbs)
            prof.memory.hbm_peak_bw_1r1w_vec4_gbs = bw
            prof.memory.hbm_peak_bw_1r1w_scalar_gbs *= scale_bw
            prof.memory.hbm_peak_bw_read_only_vec4_gbs *= scale_bw
            prof.memory.hbm_peak_bw_write_only_gbs *= scale_bw
            prof.memory.hbm_peak_bw_2r1w_vec4_gbs *= scale_bw
            prof.memory.littles_law_half_sat_bytes = (
                prof.memory.hbm_peak_bw_1r1w_vec4_gbs * prof.memory.hbm_zero_load_latency_ns
            )
            changed = True

    if overrides.get("l2_size_mib") is not None:
        l2_b = max(1, int(round(float(overrides["l2_size_mib"]) * 1024 * 1024)))
        if l2_b != prof.quota.l2_cache_total_bytes:
            prof.quota.l2_cache_total_bytes = l2_b
            changed = True

    if overrides.get("max_smem_kib") is not None:
        smem_b = max(16384, int(round(float(overrides["max_smem_kib"]) * 1024)))
        if smem_b != prof.quota.max_shared_mem_per_block_bytes:
            prof.quota.max_shared_mem_per_block_bytes = smem_b
            prof.quota.shared_mem_per_cu_bytes = max(prof.quota.shared_mem_per_cu_bytes, smem_b)
            changed = True

    for flag_k in ("supports_fp8_mma", "supports_tma", "shared_gt_half_locks_1blk", "bsm_dst_xor_corrupts_data"):
        if flag_k in overrides and overrides[flag_k] is not None:
            b_val = bool(overrides[flag_k])
            if getattr(prof.quota, flag_k) != b_val:
                setattr(prof.quota, flag_k, b_val)
                changed = True

    if changed:
        prof.profile_id = f"{base_prof.profile_id}+what_if"
    return prof


def _profile_brief(prof: HardwareProfile) -> Dict[str, Any]:
    return {
        "profile_id": prof.profile_id,
        "device_name": prof.quota.device_name,
        "arch_code": prof.quota.arch_code,
        "cu_count": prof.quota.cu_count,
        "wave_size": prof.quota.wave_size,
        "clock_burst_mhz": prof.quota.active_clock_mhz_burst,
        "clock_sustained_mhz": prof.quota.active_clock_mhz_sustained,
        "hbm_bw_gbs": round(prof.memory.hbm_peak_bw_1r1w_vec4_gbs, 1),
        "hbm_read_bw_gbs": round(prof.memory.hbm_peak_bw_read_only_vec4_gbs, 1),
        "hbm_lat_ns": round(prof.memory.hbm_zero_load_latency_ns, 1),
        "half_sat_kib": round(prof.memory.littles_law_half_sat_bytes / 1024.0, 1),
        "l2_mib": round(prof.quota.l2_cache_total_bytes / (1024.0 * 1024.0), 2),
        "l2_bw_gbs": round(prof.memory.l2_hot_read_bw_gbs, 1),
        "max_smem_kib": round(prof.quota.max_shared_mem_per_block_bytes / 1024.0, 1),
        "max_regs_per_thr": prof.quota.max_registers_per_thread,
        "supports_fp8_mma": prof.quota.supports_fp8_mma,
        "supports_tma": prof.quota.supports_tma,
        "shared_gt_half_locks_1blk": prof.quota.shared_gt_half_locks_1blk,
        "bsm_dst_xor_corrupts_data": prof.quota.bsm_dst_xor_corrupts_data,
        "fp16_mma_tflops": round(prof.compute.units["mma_f16"].peak_rate_tops_burst, 2) if "mma_f16" in prof.compute.units else 0.0,
        "bf16_mma_tflops": round(prof.compute.units["mma_bf16"].peak_rate_tops_burst, 2) if "mma_bf16" in prof.compute.units else 0.0,
    }


def _read_json_if_exists(rel_path: str) -> Optional[Dict[str, Any]]:
    p = WS_ROOT / rel_path
    if not p.is_file():
        return None
    with open(p, "r", encoding="utf-8") as fp:
        return json.load(fp)


def _extract_modeled_launch_geometry(sel: Dict[str, Any]) -> List[Dict[str, Any]]:
    stages = sel.get("stages") or []
    stage_by_id = {s.get("stage_id"): s for s in stages}
    st = sel.get("strategy") or {}
    occ = sel.get("occupancy") or {}
    for s in stages:
        issue = ((s.get("matrix_loop") or {}).get("attention_issue")) or {}
        split = issue.get("split_kv")
        if split and "partial" in split and "combine" in split:
            return [
                {
                    "kind": name,
                    "stages": [s.get("stage_id")],
                    "grid_blocks": split[name].get("grid_blocks"),
                    "block_threads": split[name].get("block_threads"),
                    "predicted_us": split[name].get("body_us"),
                    "source": f"matrix_loop.attention_issue.split_kv.{name}",
                }
                for name in ("partial", "combine")
            ]
        w_svc = s.get("wave_reduction") or {}
        if "effective_grid_blocks" in w_svc:
            return [
                {
                    "kind": w_svc.get("primitive", "wave_reduction"),
                    "stages": [s.get("stage_id")],
                    "grid_blocks": w_svc["effective_grid_blocks"],
                    "block_threads": st.get("block_threads"),
                    "predicted_us": w_svc.get("body_us"),
                    "source": "wave_reduction.effective_grid_blocks",
                }
            ]
    if sel.get("launches"):
        launches = []
        for alloc in sel["launches"]:
            names = list(alloc.get("stages") or [])
            if names and all((stage_by_id.get(n) or {}).get("comm_protocol") for n in names):
                launches.append({
                    "kind": "collective",
                    "stages": names,
                    "grid_blocks": None,
                    "block_threads": None,
                    "predicted_us": sum(float((stage_by_id.get(n) or {}).get("comm_net_us") or 0.0) for n in names),
                    "source": "library dispatch",
                })
            else:
                launches.append({
                    "kind": "compute",
                    "stages": names,
                    "grid_blocks": (alloc.get("occupancy") or {}).get("grid_blocks"),
                    "block_threads": (alloc.get("strategy") or {}).get("block_threads"),
                    "source": "selected.launches",
                })
        return launches
    return [
        {
            "kind": "compute",
            "stages": list(stage_by_id.keys()),
            "grid_blocks": occ.get("grid_blocks"),
            "block_threads": st.get("block_threads"),
            "source": "selected.occupancy",
        }
    ]


def _format_dim1_from_evaluate_source(rep: Dict[str, Any]) -> Dict[str, Any]:
    sel = rep.get("selected") or {}
    st = sel.get("strategy") or {}
    occ = sel.get("occupancy") or {}
    stages_summary = []
    for s in sel.get("stages") or []:
        stages_summary.append({
            "stage_id": s.get("stage_id"),
            "stage_name": s.get("stage_name"),
            "grid_blocks": s.get("grid_blocks"),
            "hbm_bytes": s.get("hbm_bytes"),
            "l2_bytes": s.get("l2_bytes"),
            "effective_hbm_bw_gbs": s.get("effective_hbm_bw_gbs"),
            "mem_net_us": s.get("mem_net_us"),
            "comp_net_us": s.get("comp_net_us"),
            "comm_net_us": s.get("comm_net_us"),
            "launch_sync_us": s.get("launch_sync_us"),
            "stage_total_us": s.get("stage_total_us"),
            "dominant_compute_unit": s.get("dominant_compute_unit"),
            "work_by_unit": s.get("work_by_unit"),
        })
    pred_us = float(rep.get("device_body_us") or rep.get("predicted_us") or 0.0)
    ref_us = float(rep.get("reference_us") or 0.0)
    return {
        "predicted_us": round(pred_us, 3),
        "reference_us": round(ref_us, 3),
        "pred_speedup": round(ref_us / pred_us, 2) if pred_us > 0 else None,
        "dag": sel.get("dag"),
        "dag_name": sel.get("dag_name"),
        "bottleneck": sel.get("bottleneck"),
        "strategy": {
            "block_threads": st.get("block_threads"),
            "vector_width_bytes": st.get("vector_width_bytes"),
            "tile_sizes": st.get("tile_sizes"),
            "movement_engine": st.get("movement_engine"),
            "cache_bypass": st.get("cache_bypass"),
            "pipeline_stages": st.get("pipeline_stages"),
            "prefetch_schedule": st.get("prefetch_schedule"),
            "shared_layout": st.get("shared_layout"),
            "mul_dtype": st.get("mul_dtype"),
            "acc_dtype": st.get("acc_dtype"),
            "reduction_policy": st.get("reduction_policy") or st.get("reduction_strategy"),
            "split_k": st.get("split_k") or st.get("split_k_factor"),
        },
        "occupancy": {
            "grid_blocks": occ.get("grid_blocks"),
            "blocks_per_cu_residency": occ.get("blocks_per_cu_residency"),
            "active_waves_per_cu": occ.get("active_waves_per_cu"),
            "active_cu_count": occ.get("active_cu_count"),
            "cu_imbalance_factor": occ.get("cu_imbalance_factor"),
            "live_registers_per_thread": occ.get("live_registers_per_thread"),
            "allocated_registers_per_thread": occ.get("allocated_registers_per_thread"),
            "spill_bytes_per_thread": occ.get("spill_bytes_per_thread"),
            "shared_mem_bytes_per_block": occ.get("shared_mem_bytes_per_block"),
            "limiting_resource": occ.get("limiting_resource"),
        },
        "modeled_launch_geometry": _extract_modeled_launch_geometry(sel),
        "total_hbm_bytes": sum(float(s.get("hbm_bytes") or 0.0) for s in stages_summary),
        "stages": stages_summary,
    }


def _load_3d_pipeline_suites() -> List[Dict[str, Any]]:
    """Discover all 3-dimension operator evaluation JSON files under build/."""
    build_dir = WS_ROOT / "build"
    candidates: List[tuple[str, str, Path]] = []

    custom_dir = build_dir / "three_dim_rounds"
    if custom_dir.is_dir():
        for p in sorted(custom_dir.glob("*.json"), reverse=True):
            candidates.append((p.stem, f"三维度迭代轮次 · {p.stem}", p))

    for rdir in sorted(build_dir.glob("round*_3d"), reverse=True):
        for p in sorted(rdir.glob("results*.json"), reverse=True):
            candidates.append((rdir.name, f"三维度扩展评测 · {rdir.name}", p))

    r0 = build_dir / "blind_demo" / "results_3d.json"
    if r0.is_file():
        candidates.append(("round0_blind_5ops", "Round 0 基线盲测 (5 未见算子)", r0))

    # Optional enrichment map for contracts (code/inputs/outputs) from benchmark scripts
    contract_lookup: Dict[str, Dict[str, Any]] = {}
    for py_rel in (
        "build/blind_demo/run_blind_3d.py",
        "scripts/c550_strict_ks_round1.py",
        "scripts/c550_strict_ks_round2.py",
        "scripts/c550_3d_round1.py",
        "scripts/c550_3d_round2.py",
    ):
        py_path = WS_ROOT / py_rel
        if py_path.is_file():
            try:
                ns: Dict[str, Any] = {}
                exec(compile(py_path.read_text(encoding="utf-8"), str(py_path), "exec"), ns)
                for sp in ns.get("SPECS") or []:
                    if isinstance(sp, dict) and sp.get("case_id"):
                        contract_lookup[sp["case_id"]] = {
                            "code": sp.get("code"),
                            "inputs": sp.get("inputs"),
                            "outputs": sp.get("outputs"),
                        }
            except Exception:
                pass

    suites: List[Dict[str, Any]] = []
    seen_paths = set()
    for sid, default_title, path in candidates:
        resolved = path.resolve()
        if resolved in seen_paths or not resolved.is_file():
            continue
        seen_paths.add(resolved)
        try:
            raw = json.loads(resolved.read_text(encoding="utf-8"))
        except Exception:
            continue
        rows = raw.get("rows") or raw.get("cases") or []
        if not rows or not isinstance(rows, list):
            continue
        enriched_rows = []
        for row in rows:
            cid = row.get("case_id", "")
            merged = dict(row)
            if cid in contract_lookup:
                for k in ("code", "inputs", "outputs"):
                    if not merged.get(k) and contract_lookup[cid].get(k):
                        merged[k] = contract_lookup[cid][k]
            enriched_rows.append(merged)
        suites.append({
            "id": raw.get("suite_id") or sid,
            "title": raw.get("title") or default_title,
            "captured_utc": raw.get("captured_utc"),
            "device": raw.get("device") or "MetaX C550",
            "torch_version": raw.get("torch_version"),
            "source_file": str(resolved.relative_to(WS_ROOT)),
            "rows": enriched_rows,
        })
    return suites


def create_workbench_handler(default_profile_path: str, max_candidates_default: int = 240):
    resolved_default = str(Path(default_profile_path).resolve()) if os.path.exists(default_profile_path) else str(WS_ROOT / default_profile_path)
    profile_cache: Dict[str, HardwareProfile] = {}

    def get_profile(name_or_path: Optional[str] = None) -> HardwareProfile:
        if not name_or_path or name_or_path == "default":
            key = resolved_default
        else:
            cand = WS_ROOT / "profiles" / os.path.basename(name_or_path)
            key = str(cand) if cand.is_file() else resolved_default
        if key not in profile_cache:
            profile_cache[key] = HardwareProfile.load_json(key)
        return profile_cache[key]

    # 预热默认硬件档案以确保首次请求毫秒级响应
    base_prof_init = get_profile("default")

    class WorkbenchHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)

            if parsed.path.startswith("/operator-evidence/"):
                name = urllib.parse.unquote(parsed.path.removeprefix("/operator-evidence/"))
                directory = (WS_ROOT / "build" / "operator_evidence").resolve()
                path = (directory / name).resolve()
                if not path.is_relative_to(directory) or not path.is_file():
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", "attachment")
                self.send_header("Content-Length", str(path.stat().st_size))
                self.end_headers()
                with path.open("rb") as artifact:
                    copyfileobj(artifact, self.wfile, 256 * 1024)
                return

            if parsed.path == "/api/operator-calls":
                from scripts import vllm_call_ledger as ledger

                params = {key: values[0] for key, values in qs.items()}
                view = params.get("view", "summary")
                if view == "summary":
                    self._send_json(ledger.summary())
                    return
                window = params.get("window", "b1")
                level = params.get("level", "operator")
                try:
                    rank = int(params.get("rank", "0"))
                    if view == "detail":
                        data = ledger.detail(window, rank, level, int(params["ordinal"]))
                        self._send_json(data or {"error": "找不到该调用"}, status=200 if data else 404)
                    elif view == "page":
                        data = ledger.page(window, rank, level, int(params.get("offset", 0)),
                                           int(params.get("limit", 100)), params.get("category"), params.get("query"),
                                           request_id=params.get("request_id"))
                        self._send_json(data)
                    else:
                        self._send_json({"error": "未知的记录视图"}, status=400)
                except (KeyError, ValueError):
                    self._send_json({"error": "调用序号、rank 和页码需要整数"}, status=400)
                return

            if parsed.path == "/api/operator-rounds":
                rounds_dir = WS_ROOT / "build" / "operator_rounds"
                rounds = {p.stem: p for p in rounds_dir.glob("*.json") if p.is_file()}
                selected = qs.get("round", [None])[0]
                if "journal" in qs:
                    notes_path = WS_ROOT / "build/operator_evidence/iteration-journal.json"
                    notes = json.loads(notes_path.read_text(encoding="utf-8")) if notes_path.exists() else {}
                    ordered_ids = [rid for rid in notes if rid in rounds]
                    unlisted = sorted(rounds.keys() - notes.keys(), reverse=True)
                    record_ids = ordered_ids + unlisted
                    if "recent" in qs:
                        record_ids = record_ids[:8]
                    entries = []
                    for rid in record_ids:
                        record = json.loads(rounds[rid].read_text(encoding="utf-8"))
                        entries.append({
                            "id": rid,
                            "title": record.get("description") or rid,
                            "count": record.get("contract_count", len(record["cases"])),
                            "report_url": record.get("report_url"),
                            "note": notes.get(rid, record.get("description", "")),
                        })
                    self._send_json({"entries": entries})
                elif selected is None:
                    self._send_json({"rounds": sorted(rounds, reverse=True)})
                elif selected in rounds:
                    try:
                        self._send_json(json.loads(rounds[selected].read_text(encoding="utf-8")))
                    except (OSError, ValueError) as exc:
                        self._send_json({"error": str(exc)}, status=500)
                else:
                    self._send_json({"error": "找不到所选轮次"}, status=404)
                return

            if parsed.path == "/vllm-audit":
                if qs.get("view") == ["relative"]:
                    template = (WS_ROOT/"perf_modeler/operator_timeline/pool.html").read_text(encoding="utf-8")
                else:
                    template = VLLM_AUDIT_HTML if qs.get("view") == ["archive"] else CONTRACT_EVIDENCE_HTML
                body_bytes = template.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body_bytes)))
                self.end_headers()
                self.wfile.write(body_bytes)
                return

            if parsed.path in {"/api/vllm-pool/summary", "/api/vllm-pool/program"}:
                from .vllm_pool_view import pool_program, pool_summary
                try:
                    round_number = int(qs["pool"][0]) if "pool" in qs else None
                    result = (pool_summary(round_number) if parsed.path.endswith("/summary")
                              else pool_program(qs.get("id", [""])[0], round_number))
                except (FileNotFoundError, ValueError):
                    result = None
                self._send_json(result if result is not None else {"error":"找不到本次重算或契约"}, status=200 if result is not None else 404)
                return

            if parsed.path.startswith(("/api/vllm-evidence/", "/api/vllm-audit/")):
                api_name, action = parsed.path.split("/")[-2:]
                store = CONTRACT_STORE if api_name == "vllm-evidence" else AUDIT_STORE
                store.ensure_loaded()
                if action == "summary":
                    self._send_json(store.summary_payload)
                elif action == "sequence":
                    self._send_json(store.get_step_sequence(qs.get("step", [""])[0]))
                elif action == "contracts":
                    self._send_json(store.get_contracts_list(qs.get("scope", ["gpu"])[0]))
                elif action == "contract":
                    self._send_json(store.get_contract_detail(qs.get("id", [""])[0]))
                else:
                    self._send_json({"error": "未知的算子记录"}, status=404)
                return

            timeline_assets = {
                "/pipeline-3d": ("pipeline_3d.html", "text/html"),
                "/pipeline-3d/pipeline_3d.js": ("pipeline_3d.js", "text/javascript"),
                "/pipeline-3d/pipeline_3d.css": ("pipeline_3d.css", "text/css"),
                "/operator-calls": ("calls.html", "text/html"),
                "/operator-calls/calls.js": ("calls.js", "text/javascript"),
                "/operator-calls/calls.css": ("calls.css", "text/css"),
                "/evaluate-op": ("evaluate.html", "text/html"),
                "/evaluate-op/entry.js": ("entry.js", "text/javascript"),
                "/operator-timeline": ("index.html", "text/html"),
                "/operator-timeline/pool.js": ("pool.js", "text/javascript"),
                "/operator-timeline/style.css": ("style.css", "text/css"),
                "/operator-timeline/timeline.js": ("timeline.js", "text/javascript"),
            }
            if parsed.path == "/api/pipeline-3d":
                self._send_json({"suites": _load_3d_pipeline_suites()})
                return
            if parsed.path in timeline_assets:
                name, media_type = timeline_assets[parsed.path]
                body = (Path(__file__).parent / "operator_timeline" / name).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", f"{media_type}; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/ops":
                prof_name = qs.get("profile", ["default"])[0]
                prof = get_profile(prof_name)
                avail_profiles = []
                prof_dir = WS_ROOT / "profiles"
                if prof_dir.is_dir():
                    for fn in sorted(os.listdir(prof_dir)):
                        if fn.endswith("_profile.json"):
                            avail_profiles.append(fn)
                ops_data = [
                    {
                        "op_id": e.op_id,
                        "name": e.name,
                        "domain": e.domain.value,
                        "difficulty": e.difficulty.value,
                    }
                    for e in list_catalog_operators()
                ]
                self._send_json(
                    {
                        "profile_id": prof.profile_id,
                        "profile_brief": _profile_brief(prof),
                        "available_profiles": avail_profiles,
                        "operators": ops_data,
                        "pytorch_templates": PYTORCH_TEMPLATES,
                    }
                )
                return

            if parsed.path == "/api/configs":
                op_id = qs.get("op_id", ["llm_c01_spec_tree_paged_fp8_gqa"])[0]
                if op_id not in OPERATOR_REGISTRY:
                    self._send_json({"error": f"Unknown op_id {op_id}"}, status=400)
                    return
                specs = generate_operator_configs(op_id)
                cfgs = []
                for idx, sp in enumerate(specs):
                    shapes_str = ", ".join(
                        f"{t.name}:{'x'.join(str(d) for d in t.shape)}({t.dtype.value})"
                        for t in sp.tensors[:3]
                    )
                    if len(sp.tensors) > 3:
                        shapes_str += f" +{len(sp.tensors) - 3}"
                    cfgs.append(
                        {
                            "index": idx,
                            "config_id": sp.config_id,
                            "shapes_summary": shapes_str,
                            "execution_mode": sp.execution_mode.value,
                            "num_dags": len(sp.candidate_dags),
                        }
                    )
                self._send_json({"op_id": op_id, "configs": cfgs})
                return

            if parsed.path == "/api/spec":
                op_id = qs.get("op_id", ["llm_c01_spec_tree_paged_fp8_gqa"])[0]
                try:
                    cfg_idx = int(qs.get("cfg", ["0"])[0])
                except ValueError:
                    self._send_json({"error": "Invalid integer parameter cfg"}, status=400)
                    return
                if op_id not in OPERATOR_REGISTRY:
                    self._send_json({"error": f"Unknown op_id {op_id}"}, status=400)
                    return
                specs = generate_operator_configs(op_id)
                sp = specs[max(0, min(len(specs) - 1, cfg_idx))]
                self._send_json(sp.to_dict())
                return

            if parsed.path == "/api/evaluate":
                op_id = qs.get("op_id", ["llm_c01_spec_tree_paged_fp8_gqa"])[0]
                try:
                    cfg_idx = int(qs.get("cfg", ["0"])[0])
                    max_cands = int(qs.get("max_candidates", [str(max_candidates_default)])[0])
                except ValueError:
                    self._send_json({"error": "Invalid integer parameter cfg"}, status=400)
                    return
                if op_id not in OPERATOR_REGISTRY:
                    self._send_json({"error": f"Unknown op_id {op_id}"}, status=400)
                    return
                try:
                    prof = get_profile(qs.get("profile", ["default"])[0])
                    specs = generate_operator_configs(op_id)
                    sp = copy.deepcopy(specs[max(0, min(len(specs) - 1, cfg_idx))])
                    if "exec_mode" in qs and qs["exec_mode"][0]:
                        sp.execution_mode = ExecutionMode(qs["exec_mode"][0])
                    if "power_mode" in qs and qs["power_mode"][0]:
                        sp.power_mode = PowerStateMode(qs["power_mode"][0])
                    platform = PerfModelingPlatform(profile=prof, max_candidates_per_dag=max(32, min(2500, max_cands)))
                    rep = platform.evaluate_kernel(sp)
                    out = rep.to_dict()
                    out["spec_detail"] = sp.to_dict()
                    out["profile_brief"] = _profile_brief(prof)
                    self._send_json(out)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if parsed.path == "/api/serving_data":
                realistic = _read_json_if_exists("build/c550_realistic_serving_suite/simulation_predictions.json")
                cosim_32b = _read_json_if_exists("build/uni3sim_qwen3_32b_tp2_c550_comparison.json")
                # 剥离冗长逐请求明细数组以保证前端秒开高密度汇总表
                compact_realistic = None
                if realistic:
                    compact_cases = {}
                    for cid, cobj in realistic.get("cases_by_id", {}).items():
                        cc = {k: v for k, v in cobj.items() if k != "ours_inproc_requests"}
                        compact_cases[cid] = cc
                    compact_realistic = {
                        "generated_utc": realistic.get("generated_utc"),
                        "profile_sha256": realistic.get("profile_sha256"),
                        "hardware_clocks": realistic.get("hardware_clocks"),
                        "kv_capacities": realistic.get("kv_capacities"),
                        "scenarios": realistic.get("scenarios"),
                        "cases_by_id": compact_cases,
                        "microstep_operator_breakdowns": realistic.get("microstep_operator_breakdowns"),
                    }
                self._send_json(
                    {
                        "realistic_suite": compact_realistic,
                        "qwen32b_cosim": cosim_32b,
                    }
                )
                return

            if parsed.path == "/api/validation_data":
                self._send_json(
                    {
                        "module6_blind": _read_json_if_exists("build/c550_module6_blind_validation.json"),
                        "suite_1800": _read_json_if_exists("build/c550_verification_rescored_comparison.json"),
                        "qwen4b": _read_json_if_exists("build/qwen3_4b_vllm_rescored.json"),
                        "qwen8b": _read_json_if_exists("build/qwen3_8b_vllm_rescored.json"),
                        "qwen32b": _read_json_if_exists("build/qwen3_32b_tp2_vllm_rescored.json"),
                    }
                )
                return

            if parsed.path == "/api/explicit_dag_rounds":
                summary_data = _read_json_if_exists("build/explicit_dag_rounds/summary_all_three_rounds.json")
                if summary_data is None:
                    try:
                        from scripts.build_explicit_dag_summary import build_summary
                        summary_data = build_summary()
                    except Exception as exc:
                        self._send_json({"error": f"汇总文件加载失败: {exc}"}, status=500)
                        return
                self._send_json(summary_data)
                return

            if parsed.path == "/api/explicit_dag_spec":
                target_op = qs.get("op_id", [""])[0].strip()
                summary_data = _read_json_if_exists("build/explicit_dag_rounds/summary_all_three_rounds.json")
                op_entry = next(
                    (o for o in (summary_data or {}).get("operators", []) if o.get("op_id") == target_op),
                    None,
                )
                if not op_entry or not op_entry.get("kernel_spec_file"):
                    self._send_json({"error": f"找不到算子 {target_op} 的显式计算图契约"}, status=404)
                    return
                spec_json = _read_json_if_exists(op_entry["kernel_spec_file"])
                if spec_json is None:
                    self._send_json({"error": f"契约文件不存在: {op_entry['kernel_spec_file']}"}, status=404)
                    return
                self._send_json({"op_id": target_op, "kernel_spec": spec_json})
                return

            if parsed.path == "/api/profile_detail":
                prof = get_profile(qs.get("profile", ["default"])[0])
                self._send_json(prof.to_dict())
                return

            wb_path = Path(__file__).resolve().parent / "operator_timeline" / "workbench.html"
            html_text = wb_path.read_text(encoding="utf-8") if wb_path.is_file() else WORKBENCH_HTML
            html_bytes = html_text.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                body = json.loads(raw_body)
            except Exception as exc:
                self._send_json({"error": f"JSON 解析失败: {exc}"}, status=400)
                return

            if parsed.path == "/api/pipeline-3d/repredict":
                try:
                    suite_id = body.get("suite_id")
                    case_id = body.get("case_id")
                    suites = _load_3d_pipeline_suites()
                    target_row = None
                    for s in suites:
                        if suite_id and s.get("id") != suite_id:
                            continue
                        for r in s.get("rows") or []:
                            if r.get("case_id") == case_id:
                                target_row = r
                                break
                        if target_row:
                            break
                    src_code = target_row.get("code") or target_row.get("source")
                    if not target_row or not src_code or not target_row.get("inputs"):
                        self._send_json({"error": f"算子 {case_id} 缺少源码契约，无法在线重算"}, status=400)
                        return
                    op_prof_path = WS_ROOT / "profiles" / "c550_operator_profile.json"
                    op_prof = HardwareProfile.load_json(str(op_prof_path)) if op_prof_path.is_file() else base_prof_init
                    rep = evaluate_source(
                        src_code,
                        target_row["inputs"],
                        outputs=target_row.get("outputs"),
                        precision=target_row.get("precision"),
                        deployment=target_row.get("deployment"),
                        profile=op_prof,
                        include_kernel_spec=False,
                    )
                    self._send_json({"dim1_predictor": _format_dim1_from_evaluate_source(rep)})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if parsed.path == "/api/evaluate-op":
                try:
                    result = evaluate_source(
                        body["code"], body["inputs"], fn_name=body.get("fn_name"),
                        outputs=body.get("outputs"), precision=body.get("precision"), profile=base_prof_init,
                        deployment=body.get("deployment"),
                    )
                    self._send_json(result)
                except (ValueError, TypeError, SyntaxError, LookupError, AttributeError, ArithmeticError, NotImplementedError) as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if parsed.path == "/api/evaluate_custom":
                try:
                    search = {}
                    if isinstance(body, dict) and "spec" in body and "tensors" not in body:
                        sp = KernelSpec.from_dict(body["spec"])
                        prof_base = get_profile(body.get("profile", "default"))
                        prof = _apply_hw_overrides(prof_base, body.get("hw_overrides"))
                        max_c = int(body.get("max_candidates", max_candidates_default))
                        search = {key: body[key] for key in
                                  ("price_independent_launches", "top_k_limit", "equivalence_band_pct")
                                  if key in body}
                    else:
                        sp = KernelSpec.from_dict(body)
                        prof = base_prof_init
                        max_c = max_candidates_default
                    platform = PerfModelingPlatform(profile=prof, max_candidates_per_dag=max(32, min(2500, max_c)),
                                                    **search)
                    rep = platform.evaluate_kernel(sp)
                    out = rep.to_dict()
                    best = rep.optimal_strategy
                    dag = next(dag for dag in sp.candidate_dags if dag.dag_id == best.strategy.dag_id)
                    out["device_body_us"], out["device_body_scope"] = _kernel_body(dag, best, prof)
                    out["spec_detail"] = sp.to_dict()
                    out["profile_brief"] = _profile_brief(prof)
                    self._send_json(out)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if parsed.path == "/api/evaluate_catalog_whatif":
                try:
                    op_id = body.get("op_id", "llm_c01_spec_tree_paged_fp8_gqa")
                    cfg_idx = int(body.get("cfg", 0))
                    if op_id not in OPERATOR_REGISTRY:
                        raise ValueError(f"Unknown op_id {op_id}")
                    specs = generate_operator_configs(op_id)
                    sp = copy.deepcopy(specs[max(0, min(len(specs) - 1, cfg_idx))])
                    if body.get("exec_mode"):
                        sp.execution_mode = ExecutionMode(body["exec_mode"])
                    if body.get("power_mode"):
                        sp.power_mode = PowerStateMode(body["power_mode"])
                    prof_base = get_profile(body.get("profile", "default"))
                    prof = _apply_hw_overrides(prof_base, body.get("hw_overrides"))
                    max_c = int(body.get("max_candidates", max_candidates_default))
                    platform = PerfModelingPlatform(profile=prof, max_candidates_per_dag=max(32, min(2500, max_c)))
                    rep = platform.evaluate_kernel(sp)
                    out = rep.to_dict()
                    out["spec_detail"] = sp.to_dict()
                    out["profile_brief"] = _profile_brief(prof)
                    self._send_json(out)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if parsed.path == "/api/extract_pytorch":
                try:
                    code_str = str(body.get("code", ""))
                    fn_name = str(body.get("fn_name", "")).strip()
                    inputs_raw = body.get("inputs", {})
                    if isinstance(inputs_raw, str):
                        inputs_raw = json.loads(inputs_raw)
                    dom = Domain(body.get("domain", "llm_inference"))
                    exec_mode = ExecutionMode(body.get("exec_mode", "standalone_event"))
                    power_mode = PowerStateMode(body.get("power_mode", "short_burst"))

                    fn = _load_fn_from_code_string(code_str, fn_name)
                    sp = extract_kernel_spec(
                        fn,
                        inputs_raw,
                        domain=dom,
                        execution_mode=exec_mode,
                    )
                    sp.power_mode = power_mode
                    if body.get("require_exact_trig") is not None:
                        sp.numerical_contract.require_exact_trig = bool(body["require_exact_trig"])
                    if body.get("require_bitwise_determinism") is not None:
                        sp.numerical_contract.require_bitwise_determinism = bool(body["require_bitwise_determinism"])
                    if body.get("min_acc_dtype"):
                        sp.numerical_contract.min_acc_dtype = DType(body["min_acc_dtype"])

                    prof_base = get_profile(body.get("profile", "default"))
                    prof = _apply_hw_overrides(prof_base, body.get("hw_overrides"))
                    max_c = int(body.get("max_candidates", max_candidates_default))
                    platform = PerfModelingPlatform(profile=prof, max_candidates_per_dag=max(32, min(2500, max_c)))
                    rep = platform.evaluate_kernel(sp)
                    out = rep.to_dict()
                    out["spec_detail"] = sp.to_dict()
                    out["profile_brief"] = _profile_brief(prof)
                    self._send_json(out)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            self._send_json({"error": "Not found"}, status=404)

        def _send_json(self, obj: Dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return WorkbenchHandler


class _ReuseThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def serve_workbench(profile_path: str, port: int = 8088, host: str = "127.0.0.1") -> int:
    handler_cls = create_workbench_handler(profile_path)
    server = _ReuseThreadingHTTPServer((host, port), handler_cls)
    print(f"[OK] C550 性能建模与仿真拆解工作台已启动: http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


# ---------------------------------------------------------------------------
# Static Frontend Template Loader
# ---------------------------------------------------------------------------

WORKBENCH_HTML = (
    Path(__file__).resolve().parent / "operator_timeline" / "workbench.html"
).read_text(encoding="utf-8")
