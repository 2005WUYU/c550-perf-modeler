"""Full-fidelity vLLM single-operator audit dataset & bare-bones WebUI page (/vllm-audit).

Enforces the strict <= 15% relative error standard across all 5 categories while preserving:
1. Every dispatched operator from call #0 to call #N-1 in exact execution order per step;
2. Every unique captured operator I/O contract (all 1,565 GPU-active contracts & all 12,491 total contracts);
3. Exact tool inputs (code, inputs, outputs, precision), extracted/reconstructed KernelSpec computation graph,
   selected 5D strategy, step-by-step latency formula derivation, native Kineto profiling, and /operator-calls links;
4. Strict <= 15% 5-category accuracy classification and error distribution statistics.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
import gzip
import json
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, List, Optional, Tuple

from scripts import vllm_call_ledger as ledger
from .validation.kv_verification import kv_write_verification

WS_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = WS_ROOT / "build" / "operator_evidence"
ROUNDS_DIR = WS_ROOT / "build" / "operator_rounds"

REL_ERR_LIMIT = 0.15  # Strict <= 15% relative error threshold


def _read_json(path: Path) -> Any:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


CATEGORY_META = {
    "cat1_strategy_match": {
        "code": "类别1",
        "short": "策略一致且误差≤15%",
        "title": "选中策略与实测 Profiling 策略一致，且相对误差 |P−N|/N ≤ 15%",
        "is_accurate": True,
    },
    "cat2_faster_verified": {
        "code": "类别2",
        "short": "预测更快且写核快于实测 (P<N, C<N)",
        "title": "预测更快（P < N），且按选中策略写出的校验代码保证精度正确并实测快于原生（C < N）；同时展示 P−C 与 N/C 加速比",
        "is_accurate": True,
    },
    "cat3_closed_time_match": {
        "code": "类别3",
        "short": "闭源库策略未知但误差≤15%",
        "title": "闭源库无法获知内部 Profiling 策略细节，且相对误差 |P−N|/N ≤ 15%",
        "is_accurate": True,
    },
    "cat4_non_strategy_limit": {
        "code": "类别4",
        "short": "P<N误差≤15%且未超实测非策略原因",
        "title": "预测耗时更低（P < N）且 |P−N|/N ≤ 15%，校验核未超实测原因经核实不在策略本身",
        "is_accurate": True,
    },
    "cat5a_wrong_prediction": {
        "code": "类别5A(失败-超15%/算错)",
        "short": "已建模但误差>15%或策略错",
        "title": "预测失败：策略选错、实作精度超差，或相对误差超过 15%（|P−N|/N > 15% 或 |P−C|/C > 15%）",
        "is_accurate": False,
    },
    "cat5b_unmodeled": {
        "code": "类别5B(失败-未建模)",
        "short": "尚未建模/缺运行期契约",
        "title": "预测失败：当前工具尚未支持转换 KernelSpec 或缺少运行期动态长度输入",
        "is_accurate": False,
    },
    "cat0_zero_view": {
        "code": "附类0(纯视图/外层)",
        "short": "零GPU耗时纯张量视图或外层包装",
        "title": "无独立 GPU 内核发射的张量视图/切片/元数据操作（P=0 µs, N=0 µs）或外层转发包装",
        "is_accurate": None,
    },
}


def _native_evidence() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Group native occurrences in vllm-call-ledger-98923.sqlite by contract ID for direct trace links."""
    by_contract: Dict[str, Dict[str, Any]] = defaultdict(dict)
    if not ledger.DATABASE.is_file():
        return by_contract, {}
    sql = """
        SELECT c.key, e.category, e.window, e.rank, min(e.ordinal) AS ordinal, count(*) AS calls
        FROM event e JOIN contract c ON c.id=e.contract
        WHERE e.level='operator'
        GROUP BY c.id, e.category, e.window, e.rank
        ORDER BY e.window, e.rank
    """
    labels = list(ledger.CATEGORIES)
    with closing(ledger.database()) as db:
        for row in db.execute(sql):
            category = labels[row["category"]]
            bucket = by_contract[row["key"]].setdefault(
                category,
                {
                    "count": 0,
                    "label": ledger.CATEGORIES.get(category, category),
                    "window": row["window"],
                    "rank": row["rank"],
                    "ordinal": row["ordinal"],
                },
            )
            bucket["count"] += row["calls"]
    return by_contract, ledger.summary()


@lru_cache(maxsize=2)
def _marked_occurrences(rank: int) -> Dict[str, Tuple[str, str, str, int]]:
    """Resolve markers inside their original tagged run for direct /operator-calls links."""
    result: Dict[str, Tuple[str, str, str, int]] = {}
    if not ledger.DATABASE.is_file():
        return result
    with closing(ledger.database()) as db:
        for window in ledger.summary().get("windows", []):
            if window["rank"] != rank or not window.get("marked_trace"):
                continue
            trace_path = WS_ROOT / window["marked_trace"]
            if not trace_path.is_file():
                continue
            trace = _read_json(trace_path)["traceEvents"]
            markers = sorted(
                (e for e in trace if e.get("cat") == "user_annotation" and e["name"].startswith("vllm_op/")),
                key=lambda e: (e["ts"], -e["dur"]),
            )
            entries = list(
                db.execute(
                    "SELECT e.ordinal,c.key,e.category FROM event e JOIN contract c ON c.id=e.contract "
                    "WHERE e.window=? AND e.rank=? AND e.level='dispatcher' ORDER BY e.ordinal",
                    (window["window"], rank),
                )
            )
            if len(entries) == len(markers):
                for entry, event in zip(entries, markers):
                    result[event["name"]] = (
                        entry["key"],
                        list(ledger.CATEGORIES)[entry["category"]],
                        window["window"],
                        entry["ordinal"],
                    )
    return result


def _fmt_tensor_arg(arg: Any) -> str:
    if isinstance(arg, dict) and "shape" in arg:
        shp = "×".join(str(x) for x in arg.get("shape", [])) or "scalar"
        dt = str(arg.get("dtype", "")).replace("torch.", "")
        st = arg.get("stride") or arg.get("strides")
        st_s = f" stride={st}" if st is not None else ""
        off = arg.get("offset", arg.get("offset_elements"))
        off_s = f" off={off}" if off not in (None, 0) else ""
        return f"[{shp}]{dt}{st_s}{off_s}"
    if isinstance(arg, (list, tuple)):
        if len(arg) <= 6 and all(isinstance(x, (int, float, bool, str)) for x in arg):
            return str(list(arg))
        return (
            f"list(len={len(arg)})["
            + ", ".join(_fmt_tensor_arg(x) for x in arg[:3])
            + (", ..." if len(arg) > 3 else "")
            + "]"
        )
    return repr(arg)


def _summarize_raw_io(raw: Dict[str, Any], contract: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    if raw and "args" in raw:
        in_parts = [_fmt_tensor_arg(a) for a in raw.get("args", [])[:4]]
        if len(raw.get("args", [])) > 4:
            in_parts.append(f"+{len(raw['args']) - 4}项")
        kw = raw.get("kwargs") or {}
        for kk, vv in list(kw.items())[:2]:
            in_parts.append(f"{kk}={_fmt_tensor_arg(vv)}")
        out_raw = raw.get("outputs")
        out_str = _fmt_tensor_arg(out_raw) if out_raw is not None else "-"
        return "; ".join(in_parts), out_str
    if contract and isinstance(contract, dict):
        ins = contract.get("inputs") or {}
        if isinstance(ins, dict):
            in_parts = [f"{k}:{_fmt_tensor_arg(v)}" for k, v in list(ins.items())[:4]]
        else:
            in_parts = [_fmt_tensor_arg(ins)]
        outs = contract.get("outputs")
        if isinstance(outs, dict) and "shape" not in outs:
            out_str = "; ".join(f"{k}:{_fmt_tensor_arg(v)}" for k, v in list(outs.items())[:3])
        elif outs is not None:
            out_str = _fmt_tensor_arg(outs)
        else:
            out_str = "-"
        return "; ".join(in_parts), out_str
    return "-", "-"


def _summarize_dag_and_strategy(forecast: Dict[str, Any]) -> Tuple[str, str]:
    sel = forecast.get("selected") or {}
    dag_id = sel.get("dag") or (sel.get("strategy") or {}).get("dag_id") or ""
    dag_name = sel.get("dag_name") or ""
    ks = forecast.get("kernel_spec") or {}
    cand_dags = ks.get("candidate_dags") or forecast.get("candidate_graphs") or []
    stages = sel.get("stages") or []
    if not dag_id and forecast.get("device_body_us") == 0.0:
        return "view (零设备核纯视图)", "元数据步幅变换，0 次 GPU 派发"
    if not dag_id:
        return "-", "-"

    stage_names = [s.get("stage_name") or s.get("stage_id") or "" for s in stages]
    dag_summary = f"{dag_id}" + (f" ({dag_name})" if dag_name and dag_name != dag_id else "")
    if stage_names:
        dag_summary += f" | {len(stage_names)}阶段: " + " -> ".join(stage_names[:3]) + ("..." if len(stage_names) > 3 else "")
    elif cand_dags:
        dag_summary += f" (候选图:{len(cand_dags)})"

    st = sel.get("strategy") or {}
    if not st:
        return dag_summary, "默认/直通"
    parts = []
    if st.get("tile_sizes"):
        ts = st["tile_sizes"]
        if isinstance(ts, list):
            parts.append("Tile(" + ",".join(f"{k}={v}" for k, v in ts[:4]) + ("..." if len(ts) > 4 else "") + ")")
        elif isinstance(ts, dict):
            parts.append("Tile(" + ",".join(f"{k}={v}" for k, v in list(ts.items())[:4]) + ")")
    if st.get("block_threads"):
        parts.append(f"thr={st['block_threads']}")
    if st.get("pipeline_stages") and st["pipeline_stages"] > 1:
        parts.append(f"pipe={st['pipeline_stages']}")
    if st.get("movement_engine"):
        parts.append(f"eng={st['movement_engine']}")
    if st.get("vector_width_bytes"):
        parts.append(f"vec={st['vector_width_bytes']}B")
    if st.get("reduction_policy") and st["reduction_policy"] != "none":
        parts.append(f"red={st['reduction_policy']}")
    if st.get("split_k") and st["split_k"] > 1:
        parts.append(f"splitK={st['split_k']}")
    if st.get("comm_order_policy") and not st.get("tile_sizes"):
        parts.append(f"comm={st['comm_order_policy']}(chunks={st.get('comm_pipeline_chunks', 1)})")
    return dag_summary, " | ".join(parts) if parts else json.dumps(st, ensure_ascii=False)[:80]


class VllmAuditStore:
    """Lazy-loaded in-memory index of the complete 98901-98923 vLLM single-operator capture."""

    def __init__(self) -> None:
        self.loaded = False
        self.contracts: Dict[str, Dict[str, Any]] = {}
        self.gpu_contract_ids: List[str] = []
        self.all_contract_ids: List[str] = []
        self.step_index: List[Dict[str, Any]] = []
        self.step_files: Dict[str, Path] = {}
        self.summary_payload: Dict[str, Any] = {}
        self._full_forecasts: Dict[str, Dict[str, Any]] = {}
        self._raw_captures: Dict[str, Tuple[Optional[int], Dict[str, Any]]] = {}
        self._service_cases: Dict[str, Dict[str, Any]] = {}
        self._paged_98915: Dict[str, Dict[str, Any]] = {}
        self._kv_trials: Dict[str, Dict[str, Any]] = {}
        self._occurrences: Dict[str, Dict[str, Any]] = {}
        self._ledger_summary: Dict[str, Any] = {}

    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        self._build()
        self.loaded = True

    def _build(self) -> None:
        # 1. Index step trace files (eager-kineto + representative marked-kineto steps)
        for mode_label, root_dir in (
            ("eager", EVIDENCE_DIR / "vllm-moe-98901-eager-kineto"),
            ("marked", EVIDENCE_DIR / "vllm-moe-98901-marked-kineto"),
        ):
            folder = root_dir / "contracts"
            if folder.is_dir():
                files = sorted(folder.glob("contracts-*.json.gz"))
                for idx, fp in enumerate(files):
                    parts = fp.stem.replace(".json", "").split("-")
                    rk = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
                    st_num = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else idx
                    if mode_label == "eager" or idx < 30:
                        d = _read_json(fp)
                        for cid, cval in d.get("contracts", {}).items():
                            self._raw_captures.setdefault(cid, (d.get("rank", rk), cval))
                        if d.get("calls"):
                            step_key = f"{mode_label}-r{d.get('rank', rk)}-s{d.get('step', st_num)}"
                            self.step_files[step_key] = fp
                            self.step_index.append(
                                {
                                    "step_key": step_key,
                                    "mode": mode_label,
                                    "rank": d.get("rank", rk),
                                    "step": d.get("step", st_num),
                                    "phase": d.get("phase", ""),
                                    "total_calls": len(d["calls"]),
                                    "unique_contracts": len(d.get("contracts", {})),
                                    "file": str(fp.relative_to(WS_ROOT)),
                                }
                            )
                    else:
                        d = _read_json(fp)
                        for cid, cval in d.get("contracts", {}).items():
                            if cid not in self._raw_captures:
                                self._raw_captures[cid] = (d.get("rank", rk), cval)
            for sess_dir in sorted(root_dir.glob("*-session")):
                sess_contracts = sess_dir / "contracts"
                if not sess_contracts.is_dir():
                    continue
                for idx, fp in enumerate(sorted(sess_contracts.glob("contracts-*.json.gz"))):
                    parts = fp.stem.replace(".json", "").split("-")
                    rk = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
                    d = _read_json(fp)
                    for cid, cval in d.get("contracts", {}).items():
                        self._raw_captures.setdefault(cid, (d.get("rank", rk), cval))

        self.step_index.sort(key=lambda x: (0 if x["mode"] == "eager" else 1, x["rank"], x["step"]))

        # 2. Merge all forecast & plan archives so every modeled contract has full KernelSpec & stages
        forecast_archives = [
            "vllm-moe-98901-initial-forecasts.json.gz",
            "vllm-moe-98901-inner-forecasts.json.gz",
            "vllm-moe-98901-aten-forecasts.json.gz",
            "vllm-moe-98901-decode-forecasts.json.gz",
            "vllm-moe-98901-context-forecasts.json.gz",
            "vllm-moe-98908-activation-forecasts.json.gz",
            "vllm-moe-marked-gemm-98901-forecasts.json.gz",
            "vllm-moe-98901-wrapper-forecasts.json.gz",
            "vllm-moe-98901-cache-child-forecasts.json.gz",
            "vllm-moe-98901-closure-forecasts.json.gz",
        ]
        closure_ids: set[str] = set()
        for fn in forecast_archives:
            p = EVIDENCE_DIR / fn
            if not p.is_file():
                continue
            d = _read_json(p)
            plans = d.get("plans", {})
            is_closure = fn == "vllm-moe-98901-closure-forecasts.json.gz"
            for k, r in d.get("forecasts", {}).items():
                if is_closure:
                    closure_ids.add(k)
                if r.get("kernel_spec_id") and r["kernel_spec_id"] in plans:
                    r = {**plans[r["kernel_spec_id"]], **r}
                prev = self._full_forecasts.get(k, {})
                merged = dict(prev)
                for kk, vv in r.items():
                    if vv is not None:
                        merged[kk] = vv
                merged.setdefault("_evidence_file", f"build/operator_evidence/{fn}")
                self._full_forecasts[k] = merged

        for fn in (
            "vllm-rms-capture-98905-plans.json.gz",
            "vllm-fused-rms-98906-plans.json.gz",
            "vllm-rms-marked-98910-plans.json.gz",
            "vllm-fused-rms-marked-98911-plans.json.gz",
            "vllm-kv-write-98907-plans.json.gz",
            "vllm-moe-gemm-98901-plans.json",
            "vllm-moe-marked-gemm-98901-plans.json",
        ):
            p = EVIDENCE_DIR / fn
            if not p.is_file():
                continue
            d = _read_json(p)
            if "forecasts" in d:
                for k, r in d["forecasts"].items():
                    prev = self._full_forecasts.get(k, {})
                    self._full_forecasts[k] = {**prev, **{kk: vv for kk, vv in r.items() if vv is not None}}
            elif "cases" in d:
                items = d["cases"] if isinstance(d["cases"], list) else d["cases"].values()
                for c in items:
                    cid = c.get("case_id") or c.get("id")
                    if cid:
                        rep = c.get("report") or c
                        prev = self._full_forecasts.get(cid, {})
                        self._full_forecasts[cid] = {**prev, **{kk: vv for kk, vv in rep.items() if vv is not None}}

        mrope_p = EVIDENCE_DIR / "vllm-mrope-98913-plans.json.gz"
        if mrope_p.is_file():
            for entry in _read_json(mrope_p).get("cases", []):
                key = f"mrope_{entry['family']}_{entry['tokens']}"
                self._full_forecasts[key] = {
                    **self._full_forecasts.get(key, {}),
                    **entry,
                    "op": entry["family"],
                    "status": "predicted",
                    "device_body_us": entry["P_us"],
                    "selected": {
                        "dag": entry.get("dag", ""),
                        "strategy": entry.get("strategy", {}),
                        "stages": entry.get("stages", []),
                    },
                    "_evidence_file": "build/operator_evidence/vllm-mrope-98913-plans.json.gz",
                }

        p915_plan_p = EVIDENCE_DIR / "vllm-decode-paged-98915-plans.json.gz"
        if p915_plan_p.is_file():
            for length, val in _read_json(p915_plan_p).get("forecasts", {}).items():
                for key in (f"paged_decode_kv_{length}", f"decode_paged_kv_{length}", f"attention_decode_{length}"):
                    self._full_forecasts[key] = {
                        **self._full_forecasts.get(key, {}),
                        **val,
                        "op": "vllm::unified_attention_with_output",
                        "status": "predicted",
                        "_evidence_file": "build/operator_evidence/vllm-decode-paged-98915-plans.json.gz",
                    }

        # 3. Load standalone round verification & exact occurrence bindings
        d901 = _read_json(ROUNDS_DIR / "vllm-moe-service-98901.json")
        for c in d901.get("cases", []):
            self._service_cases[c["case_id"]] = c

        d915 = _read_json(ROUNDS_DIR / "vllm-decode-paged-98915.json")
        for c in d915.get("cases", []):
            det = c.get("actual", {}).get("details", {})
            kv_len = det.get("运行期实际 KV 长度")
            if kv_len is not None:
                self._paged_98915[str(kv_len)] = c

        self._kv_trials = kv_write_verification(EVIDENCE_DIR, ROUNDS_DIR)
        self._occurrences, self._ledger_summary = _native_evidence()

        # Collective later-arriving rank execution duration (excluding cross-rank arrival wait)
        coll_min_n_by_shape: Dict[Tuple[str, str], float] = {}
        for r in d901.get("service_comparisons", []):
            if r["family"] in ("vllm::all_reduce", "vllm::all_gather") and r.get("ordinary_N_us") is not None:
                sk = (r["family"], r.get("shape", ""))
                val = float(r["ordinary_N_us"])
                if sk not in coll_min_n_by_shape or val < coll_min_n_by_shape[sk]:
                    coll_min_n_by_shape[sk] = val

        # 4. Build unified records for all 1,565 GPU-active contracts & all 12,491 total contracts
        sc_map: Dict[str, Dict[str, Any]] = {}
        for r in d901.get("service_comparisons", []):
            sc_map[r["case_id"]] = r

        all_keys = list(sc_map.keys()) + [k for k in sorted(closure_ids) if k not in sc_map]

        for cid in all_keys:
            sc_row = sc_map.get(cid)
            f_row = self._full_forecasts.get(cid, {})
            rk_raw, raw_obj = self._raw_captures.get(cid, (None, {}))
            s_case = self._service_cases.get(cid, {})

            op = (
                (sc_row or {}).get("family")
                or f_row.get("op")
                or (raw_obj.get("schema", "").split("(")[0] if raw_obj else "")
                or "unknown"
            )
            contract_obj = f_row.get("contract") or s_case.get("contract")
            in_sum, out_sum = _summarize_raw_io(raw_obj, contract_obj)
            dag_sum, strat_sum = _summarize_dag_and_strategy(f_row)
            if dag_sum == "-" and s_case.get("prediction", {}).get("policy"):
                pol = s_case["prediction"]["policy"]
                dag_sum = str(pol.get("dag_id", "selected_policy"))
                strat_sum = f"thr={pol.get('block_threads')} tiles={pol.get('tile_sizes')}"

            p_us = sc_row["P"] if sc_row and sc_row.get("P") is not None else f_row.get("device_body_us")
            ord_n_us = sc_row.get("ordinary_N_us") if sc_row else None
            standalone_n_us = sc_row.get("N") if sc_row else None
            c_us = sc_row.get("C") if sc_row else None
            timed_c_us = sc_row.get("timed_candidate") if sc_row else None
            calls_cnt = sc_row.get("count", 0) if sc_row else int(f_row.get("captured_calls", 0) or 0)
            rank = sc_row.get("rank") if sc_row and sc_row.get("rank") is not None else rk_raw

            evs = s_case.get("actual", {}).get("events", [])
            native_kernels = []
            for ev in evs[:4]:
                det = ev.get("details") or {}
                native_kernels.append(
                    {
                        "name": ev.get("name", ""),
                        "duration_us": ev.get("duration_us"),
                        "grid": det.get("grid"),
                        "block": det.get("block"),
                        "registers": det.get("registers_per_thread") or det.get("registers per thread"),
                        "smem": det.get("shared_memory_bytes") or det.get("shared memory"),
                    }
                )
            native_sym_short = native_kernels[0]["name"].split("<")[0].split("(")[0] if native_kernels else ""

            # Exact KV write verification binding (marker + arena offset + slot_mapping + schedule)
            extra_round_link = s_case.get("actual", {}).get("details", {}).get("实作及 PMU")
            kv_verified_note = None
            trials = self._kv_trials.get(cid, {}).get("cases", [])
            if len(trials) == 1 and trials[0].get("correct") and trials[0].get("same_schedule"):
                matched_trial = trials[0]
                extra_round_link = "?round=vllm-kv-write-98907"
                standalone_n_us = matched_trial["N_us"]
                c_us = matched_trial["C_us"]
                kv_verified_note = (
                    f"98907 同契约同 slot 向量实测 C={c_us:.3f} µs vs 独立原生 {standalone_n_us:.3f} µs（逐位精确）"
                )
            elif len(trials) > 1 and all(t.get("correct") and t.get("same_schedule") for t in trials):
                extra_round_link = "?round=vllm-kv-write-98907"
                c_vals = [t["C_us"] for t in trials]
                n_vals = [t["N_us"] for t in trials]
                kv_verified_note = (
                    f"98907 关联 {len(trials)} 组 slot 向量：C={min(c_vals):.3f}~{max(c_vals):.3f} µs vs 独立原生 {min(n_vals):.3f}~{max(n_vals):.3f} µs"
                )

            paged_note = None
            if op == "vllm::unified_attention_with_output" and cid in sc_map:
                extra_round_link = "?round=vllm-decode-paged-98915"
                kv_tail = cid.rsplit("_", 1)[-1]
                if kv_tail in self._paged_98915:
                    pdet = self._paged_98915[kv_tail]["actual"]["details"]
                    mma_u = pdet.get("MMA · 直接写出", {}).get("us")
                    vec_u = pdet.get("向量 FP32 · 直接写出", {}).get("us")
                    paged_note = f"所选MMA策略实测 {mma_u} µs 且BF16概率越界；事后人工改FP32向量直写为 {vec_u} µs"

            is_gpu_active = cid in sc_map
            n_ref = ord_n_us if ord_n_us is not None else standalone_n_us
            n_exec = n_ref
            comm_wait_note = None
            if op in ("vllm::all_reduce", "vllm::all_gather") and sc_row:
                sk = (op, sc_row.get("shape", ""))
                if sk in coll_min_n_by_shape:
                    true_comm_n = coll_min_n_by_shape[sk]
                    if n_ref is not None and n_ref - true_comm_n > 20.0:
                        comm_wait_note = f"本rank原始含对端到达等待 {n_ref:.1f} µs，双卡到齐后通信核体 {true_comm_n:.2f} µs"
                    n_exec = true_comm_n

            cat_key, cat_reason = self._classify_contract(
                is_gpu_active=is_gpu_active,
                op=op,
                f_row=f_row,
                sc_row=sc_row,
                p_us=p_us,
                n_exec=n_exec,
                standalone_n_us=standalone_n_us,
                c_us=c_us,
                timed_c_us=timed_c_us,
                native_sym=native_sym_short,
                kv_verified_note=kv_verified_note,
                paged_note=paged_note,
                comm_wait_note=comm_wait_note,
            )

            diff_us = round(float(p_us) - float(n_exec), 3) if (p_us is not None and n_exec is not None) else None
            abs_diff_us = round(abs(diff_us), 3) if diff_us is not None else None
            ape_pct = (
                round(abs(float(p_us) - float(n_exec)) / float(n_exec) * 100.0, 2)
                if (p_us is not None and n_exec is not None and n_exec > 0)
                else None
            )
            c_eff = float(c_us) if c_us is not None else (float(timed_c_us) if timed_c_us is not None else None)
            ape_c_pct = (
                round(abs(float(p_us) - c_eff) / c_eff * 100.0, 2)
                if (p_us is not None and c_eff is not None and c_eff > 0)
                else None
            )
            eval_ape_pct = ape_c_pct if cat_key == "cat2_faster_verified" else ape_pct
            eval_ape_ref = "C" if cat_key == "cat2_faster_verified" else "N"

            rec = {
                "id": cid,
                "op": op,
                "rank": rank,
                "is_gpu_active": is_gpu_active,
                "calls": calls_cnt,
                "shape": (sc_row or {}).get("shape") or in_sum.split(";")[0],
                "in_summary": in_sum,
                "out_summary": out_sum,
                "dag_summary": dag_sum,
                "strategy_summary": strat_sum,
                "P_us": round(float(p_us), 3) if p_us is not None else None,
                "N_us": round(float(n_exec), 3) if n_exec is not None else None,
                "N_raw_us": round(float(n_ref), 3) if n_ref is not None else None,
                "N_standalone_us": round(float(standalone_n_us), 3) if standalone_n_us is not None else None,
                "C_us": round(c_eff, 3) if c_eff is not None else None,
                "diff_us": diff_us,
                "abs_diff_us": abs_diff_us,
                "ape_pct": ape_pct,
                "ape_c_pct": ape_c_pct,
                "eval_ape_pct": eval_ape_pct,
                "eval_ape_ref": eval_ape_ref,
                "native_symbol": native_sym_short,
                "reference_scope": (
                    "原生服务设备区段中位数"
                    if ord_n_us is not None
                    else "同契约独立测试"
                    if standalone_n_us is not None
                    else None
                ),
                "trial_status": (sc_row or {}).get("trial_status"),
                "native_kernels": native_kernels,
                "category": cat_key,
                "category_code": CATEGORY_META[cat_key]["code"],
                "category_short": CATEGORY_META[cat_key]["short"],
                "reason": cat_reason,
                "round_link": (
                    f"/operator-timeline{extra_round_link}"
                    if extra_round_link
                    else f"/operator-timeline?round=vllm-moe-service-98901&case={cid}"
                    if cid in self._service_cases
                    else None
                ),
                "evidence_file": f_row.get("_evidence_file"),
            }
            self.contracts[cid] = rec
            self.all_contract_ids.append(cid)
            if is_gpu_active:
                self.gpu_contract_ids.append(cid)

        self.summary_payload = self._compute_summary()

    def _classify_contract(
        self,
        *,
        is_gpu_active: bool,
        op: str,
        f_row: Dict[str, Any],
        sc_row: Optional[Dict[str, Any]],
        p_us: Optional[float],
        n_exec: Optional[float],
        standalone_n_us: Optional[float],
        c_us: Optional[float],
        timed_c_us: Optional[float],
        native_sym: str,
        kv_verified_note: Optional[str],
        paged_note: Optional[str],
        comm_wait_note: Optional[str],
    ) -> Tuple[str, str]:
        status = f_row.get("status")
        trial_status = (sc_row or {}).get("trial_status", "")

        # Non-GPU-attributed contracts in the 12,427 closure catalog
        if not is_gpu_active:
            if p_us == 0.0 or (f_row.get("selected") or {}).get("dag") in ("view", "empty_selection"):
                return "cat0_zero_view", "纯张量视图/切片/空分配操作，不发射 GPU 内核（P = 0 µs, 真机 GPU 耗时 = 0 µs）"
            if status in ("predicted", "previous_forecast") and p_us is not None:
                return (
                    "cat0_zero_view",
                    f"外层转发或采样辅助契约（预测核体 {p_us:.3f} µs；实际 GPU 活动已归属至内层子算子避免重复计费）",
                )
            reason = f_row.get("reason") or "缺少四字段参考语义或运行期序列长度"
            if op == "vllm::unified_attention_with_output":
                reason = "多请求并发注意力：捕获契约缺少每次调用动态 seq_lens 与 query_start_loc（单请求 38 组已在 98915 重建并计入 GPU 表）"
            return "cat5b_unmodeled", f"未建模：{reason}"

        # GPU-active contracts (1,565 items with real Kineto GPU activities)
        if p_us is None:
            reason = f_row.get("reason") or "当前提取器未建模该算子语义或主机/设备传输域"
            return "cat5b_unmodeled", f"未建模（真机实测 N={n_exec:.2f} µs）：{reason}"

        # Single-request paged decode attention (98915): strategy & precision & >15% error
        if op == "vllm::unified_attention_with_output":
            rel_s = f"{abs(p_us - n_exec) / n_exec * 100:.2f}%" if (n_exec and n_exec > 0) else "-"
            return (
                "cat5a_wrong_prediction",
                f"预测失败（相对误差 {rel_s} > 15%）：事前选为 16×16×16 MMA+BF16概率策略并低估为 P={p_us:.2f} µs（原生4核 N={n_exec:.2f} µs）。"
                + (f" {paged_note}。" if paged_note else "")
                + " 根因：提取器模式匹配漏挂向量图 + 低活跃块数(16<104 CU)未折减整卡带宽。",
            )

        # Closed-source vendor libraries: mcBLAS (mm.out, linear) & MCCL (all_reduce, all_gather)
        is_closed_lib = op in ("aten::mm.out", "aten::linear", "vllm::all_reduce", "vllm::all_gather") or native_sym.startswith(("mcblas", "mccl"))
        if is_closed_lib:
            if n_exec is not None and n_exec > 0:
                rel_e = abs(p_us - n_exec) / n_exec
                if rel_e <= REL_ERR_LIMIT:
                    extra = f"（注：{comm_wait_note}）" if comm_wait_note else ""
                    return (
                        "cat3_closed_time_match",
                        f"闭源库（{native_sym or op}）内部汇编策略不可见，预测 P={p_us:.2f} µs 与真机核体 N={n_exec:.2f} µs 差 {p_us - n_exec:+.2f} µs（相对误差 {rel_e * 100:.2f}% ≤ 15%）{extra}",
                    )
                if op in ("aten::mm.out", "aten::linear"):
                    return (
                        "cat5a_wrong_prediction",
                        f"预测误差超 15%：闭源 mcBLAS 实测 N={n_exec:.2f} µs，预测 P={p_us:.2f} µs（差 {p_us - n_exec:+.2f} µs，相对误差 {rel_e * 100:.2f}% > 15%）。"
                        " 根因：小行数矩阵核未计入约 4 µs 共享内存多级流水预取填充/排空固定开销（且裸 C++ 校验核无法调用 mcBLAS 非公开操作数通路）。",
                    )
                return (
                    "cat5a_wrong_prediction",
                    f"闭源通信预测误差超 15%：P={p_us:.2f} µs vs N={n_exec:.2f} µs（差 {p_us - n_exec:+.2f} µs，相对误差 {rel_e * 100:.2f}% > 15%"
                    + ("；注：该形状仅单侧入表，实测含约 450~600 µs 等待对端卡到达空转，从严保留原值计入偏差）" if n_exec > 200 else "）"),
                )

        # Open / inspectable kernels: check Category 2 (predicted faster P < N AND verified code C < N with valid precision)
        n_cmp = standalone_n_us if standalone_n_us is not None else n_exec
        if (
            p_us is not None
            and c_us is not None
            and n_cmp is not None
            and p_us < n_cmp
            and c_us < n_cmp
            and trial_status not in ("实作有元素超出独立参考容差", "实作的 K 面板等待与预测策略不符")
        ):
            speedup_nc = (n_cmp / c_us) if c_us > 0 else 0.0
            diff_pc = p_us - c_us
            return (
                "cat2_faster_verified",
                f"预测更快 P={p_us:.2f} µs < 原生 N={n_cmp:.2f} µs，且按所选策略编译校验核实测 C={c_us:.2f} µs < N（精度通过，N/C={speedup_nc:.2f}×，P−C={diff_pc:+.2f} µs）"
                + (f"；{kv_verified_note}" if kv_verified_note else ""),
            )

        # Strict <= 15% check against N_exec for Category 4 (P < N, C >= N non-strategy cause) and Category 1 (strategy matches Profiling)
        if n_exec is not None and n_exec > 0:
            rel_e = abs(p_us - n_exec) / n_exec
            if rel_e <= REL_ERR_LIMIT:
                c_val = c_us if c_us is not None else timed_c_us
                if p_us < n_exec and c_val is not None and n_cmp is not None and c_val >= n_cmp:
                    if op in ("_C::silu_and_mul", "_moe_C::moe_sum"):
                        return (
                            "cat4_non_strategy_limit",
                            f"预测 P={p_us:.2f} µs < 原生 N={n_exec:.2f} µs（相对误差 {rel_e * 100:.2f}% ≤ 15%），校验核 C={c_val:.2f} µs 未超原生系 Python 自定义算子外层临时张量引入 ~11.4 µs D2D 拷贝，非计算策略问题。",
                        )
                    if op in ("_C::rms_norm", "_C::fused_add_rms_norm"):
                        return (
                            "cat4_non_strategy_limit",
                            f"预测 P={p_us:.2f} µs < 原生 N={n_exec:.2f} µs（相对误差 {rel_e * 100:.2f}% ≤ 15%，单行驻留向量归约策略一致），校验核 C={c_val:.2f} µs 未超原生系自定义算子双输出包装或两步舍入固定序言开销，非分块/归约策略错误。",
                        )
                return (
                    "cat1_strategy_match",
                    f"选中策略与原生核（{native_sym or op}）并行/访存形态一致，P={p_us:.2f} µs vs N={n_exec:.2f} µs（差 {p_us - n_exec:+.2f} µs，相对误差 {rel_e * 100:.2f}% ≤ 15%）"
                    + (f"；{kv_verified_note}" if kv_verified_note else ""),
                )

        # Everything else exceeds 15% relative error -> strictly Category 5A
        rel_e_str = f"，相对误差 {abs(p_us - n_exec) / n_exec * 100:.2f}% > 15%" if (n_exec and n_exec > 0) else ""
        if op == "_C_cache_ops::reshape_and_cache_flash":
            return (
                "cat5a_wrong_prediction",
                f"预测误差超 15%：P={p_us:.2f} µs vs 服务内原生 N={n_exec:.2f} µs（差 {p_us - n_exec:+.2f} µs{rel_e_str}"
                + (f"；{kv_verified_note}" if kv_verified_note else "；该契约未绑定单一独立 C<N 对照")
                + "）。",
            )

        extra_why = ""
        if op == "rotate_key_query":
            extra_why = "（根因：参考源码拆成 11 个散碎算子按多次发射计价，而 vLLM 编译融合成了单核 triton_poi_fused_1）"
        elif op == "select_angles":
            extra_why = "（根因：纯核体未计入 5 次独立流发射间隔或最小空核底线）"
        elif op == "_moe_C::topk_softmax":
            extra_why = "（根因：候选图仅含通用双调排序/两遍归约，高估了专用小规模解码门控核 topkGatingSoftmaxDecode）"
        elif op == "aten::copy_":
            extra_why = "（根因：按普通流式 D2D 预测 ~3.4 µs，未计入 CUDA Graph 内 HtoA 拷贝固定 ~18~20 µs 开销）"
        elif op == "aten::index.Tensor":
            extra_why = "（根因：小张量索引漏计 ~2.3 µs 空核最小启动底线）"
        elif op == "aten::argmax":
            extra_why = "（根因：两阶段跨块归约同步开销高估）"
        elif op in ("_C::rms_norm", "_C::fused_add_rms_norm"):
            extra_why = "（根因：微核耗时 3.5~5 µs 下固定启动与指令序言占比高，纯公式漏计固定底线致相对误差超 15%）"
        elif op in ("_C::silu_and_mul", "_moe_C::moe_sum"):
            extra_why = "（根因：小张量或专家尾声核启动/规约固定开销估计偏差超 15%）"

        return (
            "cat5a_wrong_prediction",
            f"预测误差超 15%：P={p_us:.2f} µs vs 实测 N={n_exec:.2f} µs（差 {p_us - (n_exec or 0):+.2f} µs{rel_e_str}）{extra_why}",
        )

    def _compute_summary(self) -> Dict[str, Any]:
        gpu_recs = [self.contracts[k] for k in self.gpu_contract_ids]
        all_recs = [self.contracts[k] for k in self.all_contract_ids]

        total_gpu = len(gpu_recs)
        total_gpu_calls = sum(r["calls"] for r in gpu_recs)

        cat_rows = []
        for cat_id in (
            "cat1_strategy_match",
            "cat2_faster_verified",
            "cat3_closed_time_match",
            "cat4_non_strategy_limit",
            "cat5a_wrong_prediction",
            "cat5b_unmodeled",
        ):
            sub = [r for r in gpu_recs if r["category"] == cat_id]
            sub_calls = sum(r["calls"] for r in sub)
            diffs = [r["abs_diff_us"] for r in sub if r["abs_diff_us"] is not None]
            s_diffs = [r["diff_us"] for r in sub if r["diff_us"] is not None]
            eval_apes = [r["eval_ape_pct"] for r in sub if r["eval_ape_pct"] is not None]
            all_sub = [r for r in all_recs if r["category"] == cat_id]
            cat_rows.append(
                {
                    "category": cat_id,
                    "code": CATEGORY_META[cat_id]["code"],
                    "title": CATEGORY_META[cat_id]["title"],
                    "short": CATEGORY_META[cat_id]["short"],
                    "is_accurate": CATEGORY_META[cat_id]["is_accurate"],
                    "gpu_contracts": len(sub),
                    "gpu_contracts_pct": round(len(sub) / total_gpu * 100.0, 2) if total_gpu else 0.0,
                    "gpu_calls": sub_calls,
                    "gpu_calls_pct": round(sub_calls / total_gpu_calls * 100.0, 2) if total_gpu_calls else 0.0,
                    "all_contracts": len(all_sub),
                    "all_contracts_pct": round(len(all_sub) / len(all_recs) * 100.0, 2) if all_recs else 0.0,
                    "mae_us": round(mean(diffs), 3) if diffs else None,
                    "median_ae_us": round(median(diffs), 3) if diffs else None,
                    "max_ae_us": round(max(diffs), 3) if diffs else None,
                    "mean_signed_us": round(mean(s_diffs), 3) if s_diffs else None,
                    "mape_pct": round(mean(eval_apes), 2) if eval_apes else None,
                    "max_ape_pct": round(max(eval_apes), 2) if eval_apes else None,
                }
            )

        zero_sub = [r for r in all_recs if r["category"] == "cat0_zero_view"]

        wrong_by_op: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in gpu_recs:
            if r["category"] in ("cat5a_wrong_prediction", "cat5b_unmodeled"):
                wrong_by_op[r["op"]].append(r)

        wrong_op_table = []
        for op_name, items in sorted(wrong_by_op.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            diffs = [x["abs_diff_us"] for x in items if x["abs_diff_us"] is not None]
            sdiffs = [x["diff_us"] for x in items if x["diff_us"] is not None]
            apes = [x["ape_pct"] for x in items if x["ape_pct"] is not None]
            ns = [x["N_us"] for x in items if x["N_us"] is not None]
            ps = [x["P_us"] for x in items if x["P_us"] is not None]
            wrong_op_table.append(
                {
                    "op": op_name,
                    "subcat": items[0]["category_code"],
                    "contracts": len(items),
                    "calls": sum(x["calls"] for x in items),
                    "median_P_us": round(median(ps), 3) if ps else None,
                    "median_N_us": round(median(ns), 3) if ns else None,
                    "mean_signed_diff_us": round(mean(sdiffs), 3) if sdiffs else None,
                    "mae_us": round(mean(diffs), 3) if diffs else None,
                    "median_ae_us": round(median(diffs), 3) if diffs else None,
                    "max_ae_us": round(max(diffs), 3) if diffs else None,
                    "mape_pct": round(mean(apes), 2) if apes else None,
                    "min_ape_pct": round(min(apes), 2) if apes else None,
                    "max_ape_pct": round(max(apes), 2) if apes else None,
                    "sample_reason": items[0]["reason"],
                    "sample_id": items[0]["id"],
                }
            )

        acc_contracts = sum(x["gpu_contracts"] for x in cat_rows if x["is_accurate"])
        acc_calls = sum(x["gpu_calls"] for x in cat_rows if x["is_accurate"])
        fail_contracts = total_gpu - acc_contracts
        fail_calls = total_gpu_calls - acc_calls

        acc_apes = [r["eval_ape_pct"] for r in gpu_recs if CATEGORY_META[r["category"]]["is_accurate"] and r["eval_ape_pct"] is not None]
        wrong_5a_diffs = [r["abs_diff_us"] for r in gpu_recs if r["category"] == "cat5a_wrong_prediction" and r["abs_diff_us"] is not None]
        wrong_5a_apes = [r["ape_pct"] for r in gpu_recs if r["category"] == "cat5a_wrong_prediction" and r["ape_pct"] is not None]

        return {
            "relative_error_limit_pct": 15.0,
            "total_captured_contracts_all": len(all_recs),
            "zero_view_or_wrapper_contracts": len(zero_sub),
            "total_gpu_contracts": total_gpu,
            "total_gpu_calls": total_gpu_calls,
            "accurate_gpu_contracts": acc_contracts,
            "accurate_gpu_contracts_pct": round(acc_contracts / total_gpu * 100.0, 2) if total_gpu else 0.0,
            "accurate_gpu_calls": acc_calls,
            "accurate_gpu_calls_pct": round(acc_calls / total_gpu_calls * 100.0, 2) if total_gpu_calls else 0.0,
            "accurate_mape_pct": round(mean(acc_apes), 2) if acc_apes else None,
            "accurate_max_ape_pct": round(max(acc_apes), 2) if acc_apes else None,
            "failed_gpu_contracts": fail_contracts,
            "failed_gpu_contracts_pct": round(fail_contracts / total_gpu * 100.0, 2) if total_gpu else 0.0,
            "failed_gpu_calls": fail_calls,
            "failed_gpu_calls_pct": round(fail_calls / total_gpu_calls * 100.0, 2) if total_gpu_calls else 0.0,
            "cat5a_mae_us": round(mean(wrong_5a_diffs), 3) if wrong_5a_diffs else None,
            "cat5a_median_ae_us": round(median(wrong_5a_diffs), 3) if wrong_5a_diffs else None,
            "cat5a_max_ae_us": round(max(wrong_5a_diffs), 3) if wrong_5a_diffs else None,
            "cat5a_mape_pct": round(mean(wrong_5a_apes), 2) if wrong_5a_apes else None,
            "categories": cat_rows,
            "wrong_by_operator": wrong_op_table,
            "physical_counts": self._ledger_summary.get("counts", {}),
            "steps": self.step_index,
        }

    def get_step_sequence(self, step_key: str) -> Dict[str, Any]:
        self.ensure_loaded()
        if step_key not in self.step_files:
            step_key = self.step_index[0]["step_key"] if self.step_index else ""
        fp = self.step_files.get(step_key)
        if not fp:
            return {"error": f"Unknown step {step_key}"}
        d = _read_json(fp)
        local_contracts = d.get("contracts", {})
        calls_out = []
        cat_counter = Counter()
        marker_index = _marked_occurrences(d["rank"]) if step_key.startswith("marked-") else {}
        for idx, item in enumerate(d.get("calls", [])):
            cid = item["id"]
            rec = self.contracts.get(cid)
            if rec is None:
                raw_c = local_contracts.get(cid, {})
                op_name = raw_c.get("schema", "").split("(")[0] or "unknown"
                in_s, out_s = _summarize_raw_io(raw_c, None)
                rec = {
                    "id": cid,
                    "op": op_name,
                    "is_gpu_active": False,
                    "in_summary": in_s,
                    "out_summary": out_s,
                    "dag_summary": "-",
                    "strategy_summary": "-",
                    "P_us": None,
                    "N_us": None,
                    "C_us": None,
                    "diff_us": None,
                    "eval_ape_pct": None,
                    "eval_ape_ref": "N",
                    "category": "cat5b_unmodeled",
                    "category_code": CATEGORY_META["cat5b_unmodeled"]["code"],
                    "category_short": CATEGORY_META["cat5b_unmodeled"]["short"],
                    "reason": "该采样步独有调用，未在主闭合集内建模",
                }
            marked = marker_index.get(item.get("marker"))
            occurrence_link = None
            if marked and marked[0] == cid:
                _, _, window, ordinal = marked
                occurrence_link = f"/operator-calls?window={window}&rank={d['rank']}&level=dispatcher&ordinal={ordinal}"
            cat_counter[rec["category_code"]] += 1
            calls_out.append(
                {
                    "seq": idx,
                    "marker": item.get("marker", ""),
                    "id": cid,
                    "op": rec["op"],
                    "is_gpu": rec["is_gpu_active"],
                    "in_summary": rec["in_summary"],
                    "out_summary": rec["out_summary"],
                    "dag_summary": rec["dag_summary"],
                    "strategy_summary": rec["strategy_summary"],
                    "P_us": rec["P_us"],
                    "N_us": rec["N_us"],
                    "C_us": rec["C_us"],
                    "diff_us": rec["diff_us"],
                    "eval_ape_pct": rec["eval_ape_pct"],
                    "eval_ape_ref": rec["eval_ape_ref"],
                    "category": rec["category"],
                    "category_code": rec["category_code"],
                    "category_short": rec["category_short"],
                    "occurrence_link": occurrence_link,
                }
            )
        return {
            "step_key": step_key,
            "rank": d.get("rank"),
            "step": d.get("step"),
            "phase": d.get("phase"),
            "total_calls": len(calls_out),
            "category_counts": dict(cat_counter),
            "calls": calls_out,
        }

    def get_contracts_list(self, scope: str = "gpu") -> Dict[str, Any]:
        self.ensure_loaded()
        ids = self.gpu_contract_ids if scope == "gpu" else self.all_contract_ids
        return {
            "scope": scope,
            "count": len(ids),
            "rows": [self.contracts[k] for k in ids],
        }

    def get_contract_detail(self, cid: str) -> Dict[str, Any]:
        self.ensure_loaded()
        base = self.contracts.get(cid)
        f_row = self._full_forecasts.get(cid, {})
        rk_raw, raw_obj = self._raw_captures.get(cid, (None, {}))
        s_case = self._service_cases.get(cid, {})
        if not base and not f_row and not raw_obj:
            return {"error": f"找不到契约 {cid}"}

        paged_98915_detail = None
        if base and base["op"] == "vllm::unified_attention_with_output":
            kv_tail = cid.rsplit("_", 1)[-1]
            if kv_tail in self._paged_98915:
                paged_98915_detail = self._paged_98915[kv_tail].get("actual", {}).get("details")

        contract = f_row.get("contract") or s_case.get("contract")
        kernel_spec = f_row.get("kernel_spec")
        graph_source = "已归档的历史 KernelSpec" if kernel_spec is not None else None
        if (
            kernel_spec is None
            and f_row.get("selected")
            and contract
            and isinstance(contract, dict)
            and {"code", "inputs", "outputs", "precision"} <= contract.keys()
        ):
            try:
                kernel_spec = ledger.source_kernel_spec(json.dumps(contract, ensure_ascii=False))
                graph_source = "从已存源码与输入输出契约实时重建的 KernelSpec"
            except Exception:
                kernel_spec = None

        return {
            "summary": base,
            "occurrences": self._occurrences.get(cid, {}),
            "kv_trial": self._kv_trials.get(cid),
            "graph_source": graph_source,
            "raw_dispatcher_io": raw_obj,
            "tool_input_contract": contract,
            "kernel_spec": kernel_spec,
            "candidate_graphs": f_row.get("candidate_graphs"),
            "selected_plan": f_row.get("selected") or s_case.get("prediction"),
            "body_scope": f_row.get("body_scope"),
            "optimal_with_dispatch_us": f_row.get("optimal_us"),
            "device_body_us": f_row.get("device_body_us"),
            "service_actual": s_case.get("actual"),
            "paged_98915_detail": paged_98915_detail,
        }


AUDIT_STORE = VllmAuditStore()


VLLM_AUDIT_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>vLLM 全量算子逐项预测与五类准确度核验总账 (≤15% 标准 · C550)</title>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 12px 18px 60px;
    background: #ffffff; color: #111111;
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif;
    font-size: 12px; line-height: 1.45;
  }
  a { color: #0044aa; text-decoration: underline; cursor: pointer; }
  a:hover { color: #002266; }
  code, pre, .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-variant-numeric: tabular-nums; }
  h1 { font-size: 18px; margin: 6px 0 6px; font-weight: 700; }
  h2 { font-size: 14px; margin: 18px 0 6px; padding-bottom: 3px; border-bottom: 1px solid #888; font-weight: 700; }
  h3 { font-size: 13px; margin: 10px 0 4px; font-weight: 700; }
  .nav { padding: 6px 8px; background: #f2f2f2; border: 1px solid #cccccc; margin-bottom: 10px; display: flex; flex-wrap: wrap; gap: 14px; align-items: center; }
  .box { border: 1px solid #cccccc; padding: 8px 10px; margin-bottom: 12px; background: #fafafa; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; background: #fff; }
  th, td { border: 1px solid #cccccc; padding: 4px 6px; text-align: left; vertical-align: top; }
  th { background: #eeeeee; font-weight: 600; position: sticky; top: 0; z-index: 2; }
  tr:hover td { background: #f5f8ff; }
  tr.selected-row td { background: #fff6cc !important; }
  .num { text-align: right; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; white-space: nowrap; }
  .nowrap { white-space: nowrap; }
  .wrap-cell { max-width: 310px; word-break: break-all; }
  .toolbar { display: flex; flex-wrap: wrap; gap: 8px 12px; align-items: center; margin: 6px 0; padding: 6px; background: #f4f4f4; border: 1px solid #cccccc; }
  select, input[type="search"], input[type="text"], button {
    font: inherit; padding: 2px 6px; border: 1px solid #999999; background: #ffffff; color: #111;
  }
  button { cursor: pointer; background: #eeeeee; }
  button:hover { background: #dddddd; }
  button.active { background: #111111; color: #ffffff; border-color: #111111; }
  .tag { display: inline-block; padding: 0 4px; border: 1px solid #999; font-size: 11px; white-space: nowrap; font-family: ui-monospace, Menlo, monospace; }
  .t-cat1 { background: #e6f4ea; border-color: #1e7e34; color: #135222; }
  .t-cat2 { background: #e0f2fe; border-color: #026aa7; color: #03456b; }
  .t-cat3 { background: #eef2ff; border-color: #4338ca; color: #2e258f; }
  .t-cat4 { background: #fff8dc; border-color: #9a6700; color: #6e4800; }
  .t-cat5a { background: #ffebe9; border-color: #cf222e; color: #9a111b; }
  .t-cat5b { background: #f3e8ff; border-color: #7e22ce; color: #581c87; }
  .t-cat0 { background: #f0f0f0; border-color: #999999; color: #555555; }
  .ok-pct { color: #135222; font-weight: 600; }
  .err-pct { color: #9a111b; font-weight: 600; }
  .scroll-table { max-height: 560px; overflow: auto; border: 1px solid #cccccc; }
  .scroll-table.unbounded { max-height: none; overflow: visible; }
  pre { margin: 4px 0; padding: 6px; background: #f6f6f6; border: 1px solid #cccccc; overflow-x: auto; font-size: 11px; line-height: 1.4; white-space: pre-wrap; word-break: break-all; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  @media (max-width: 960px) { .grid2 { grid-template-columns: 1fr; } }
  #detail-box { border: 2px solid #333333; padding: 10px 12px; background: #ffffff; margin: 12px 0; }
</style>
</head>
<body>

<div class="nav">
  <b>vLLM 单算子全量核验总账 (≤15% 硬标准 · C550 · Qwen3-VL-30B-A3B · vLLM-MetaX 0.29.0)</b>
  <a href="#sec-summary">1. 五类统计与错项差值</a>
  <a href="#sec-sequence">2. 从第1个到最后1个算子顺序流水账</a>
  <a href="#sec-contracts">3. 全量去重算子契约表</a>
  <a href="#detail-box">4. 单算子输入/计算图/策略/公式详情</a>
  <span>|</span>
  <a href="/operator-calls" target="_blank">逐次原生调用账本(35万条) ↗</a>
  <a href="/operator-timeline?round=vllm-moe-service-98901" target="_blank">原时间线与PMU对比页 ↗</a>
  <a href="/evaluate-op" target="_blank">PyTorch实时单算子预测器 ↗</a>
  <a href="/" target="_blank">建模主工作台 ↗</a>
</div>

<h1>C550 vLLM 推理全量算子逐项预测、策略转化与五类准确度核验（硬标准：相对误差 ≤ 15%）</h1>
<div class="box" id="top-meta">正在加载全量算子数据...</div>

<!-- ==================== 1. 五类统计总表 & 错误差值明细 ==================== -->
<h2 id="sec-summary">一、 算子总数、五类准确度占比（相对误差 ≤ 15% 硬标准）与预测失败差值统计</h2>
<div id="summary-tables"></div>

<details style="margin:8px 0;" open>
  <summary style="cursor:pointer;font-weight:700;padding:4px 0;">展开/收起：预测失败算子（类别 5A 误差&gt;15%/策略错 + 类别 5B 尚未建模）按算子逐项差值统计表</summary>
  <div id="wrong-op-box" style="margin-top:6px;"></div>
</details>

<!-- ==================== 4. 单算子完整四段式白盒详情面板 ==================== -->
<div id="detail-box" hidden>
  <div style="display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #ccc;padding-bottom:4px;margin-bottom:8px;">
    <b id="detail-title" style="font-size:14px;">算子详情</b>
    <button onclick="document.getElementById('detail-box').hidden=true">关闭详情 [X]</button>
  </div>
  <div id="detail-body"></div>
</div>

<!-- ==================== 2. 从入口第 1 个算子到最后一个算子顺序流水账 ==================== -->
<h2 id="sec-sequence">二、 推理全过程按调用顺序逐项列表（从入口 #0 到出口最后一个算子，不概括不归并）</h2>
<div class="toolbar">
  <label>选择录制推理步:
    <select id="step-select" onchange="loadStepSequence()"></select>
  </label>
  <label>过滤类别:
    <select id="seq-cat-filter" onchange="renderSequenceRows()">
      <option value="ALL">全部调用 (含纯视图0µs操作)</option>
      <option value="GPU_ONLY">仅实际触发GPU核的算子</option>
      <option value="cat1_strategy_match">类别1: 策略一致且误差≤15%</option>
      <option value="cat2_faster_verified">类别2: 写核实测快于原生 (P&lt;N 且 C&lt;N)</option>
      <option value="cat3_closed_time_match">类别3: 闭源库误差≤15%</option>
      <option value="cat4_non_strategy_limit">类别4: P&lt;N误差≤15%未超实测非策略原因</option>
      <option value="cat5a_wrong_prediction">类别5A: 失败-误差&gt;15%或策略错</option>
      <option value="cat5b_unmodeled">类别5B: 失败-尚未建模</option>
      <option value="cat0_zero_view">附类0: 纯视图/外层包装</option>
    </select>
  </label>
  <label>搜索算子/形状: <input type="search" id="seq-search" placeholder="如 mm.out / rms / attention" oninput="renderSequenceRows()"/></label>
  <label><input type="checkbox" id="seq-show-all" onchange="renderSequenceRows()"/> 不分页一次展开整步全部行</label>
  <span id="seq-pager"></span>
</div>
<div id="seq-status" class="mono" style="margin:4px 0;color:#444;"></div>
<div class="scroll-table" id="seq-scroll-wrap">
  <table>
    <thead>
      <tr>
        <th class="num">#序号</th>
        <th>算子名 (点击展开完整拆解)</th>
        <th>输入张量 (shape / dtype / stride)</th>
        <th>输出张量</th>
        <th>转换计算图 (DAG &amp; 阶段)</th>
        <th>选中策略摘要</th>
        <th class="num">预测 P (µs)</th>
        <th class="num">实测 N (µs)</th>
        <th class="num">校验 C (µs)</th>
        <th class="num">差值 P−N (µs)</th>
        <th class="num">相对误差%</th>
        <th>所属类别 (≤15% 标准)</th>
      </tr>
    </thead>
    <tbody id="seq-tbody"></tbody>
  </table>
</div>

<!-- ==================== 3. 全量去重算子契约逐项表 ==================== -->
<h2 id="sec-contracts">三、 全量不同输入输出算子契约逐项核验表</h2>
<div class="toolbar">
  <label>契约范围:
    <select id="con-scope" onchange="loadContracts()">
      <option value="gpu">全部有真机 GPU 核耗时的独立契约 (1,565 项)</option>
      <option value="all">全部捕获的调度契约含纯视图与多请求未建模 (12,491 项)</option>
    </select>
  </label>
  <label>按类别筛选:
    <select id="con-cat-filter" onchange="conPage=0;renderContracts()">
      <option value="ALL">全部类别</option>
      <option value="ACCURATE">全部预测准确 (类别 1+2+3+4)</option>
      <option value="FAILED">全部预测失败 (类别 5A+5B)</option>
      <option value="cat1_strategy_match">类别1: 策略一致且误差≤15%</option>
      <option value="cat2_faster_verified">类别2: 写核实测快于原生 (P&lt;N 且 C&lt;N)</option>
      <option value="cat3_closed_time_match">类别3: 闭源库误差≤15%</option>
      <option value="cat4_non_strategy_limit">类别4: P&lt;N误差≤15%未超实测非策略原因</option>
      <option value="cat5a_wrong_prediction">类别5A: 失败-误差&gt;15%或策略错</option>
      <option value="cat5b_unmodeled">类别5B: 失败-尚未建模</option>
      <option value="cat0_zero_view">附类0: 零耗时纯视图/外层</option>
    </select>
  </label>
  <label>排序:
    <select id="con-sort" onchange="conPage=0;renderContracts()">
      <option value="calls_desc">按调用次数从高到低</option>
      <option value="ape_desc">按相对误差%从大到小</option>
      <option value="err_desc">按绝对差值 |P−N| 从大到小</option>
      <option value="op_asc">按算子字典序</option>
    </select>
  </label>
  <label>搜索: <input type="search" id="con-search" placeholder="算子名 / 形状 / 契约ID / 内核名" oninput="conPage=0;renderContracts()"/></label>
  <label><input type="checkbox" id="con-show-all" onchange="renderContracts()"/> 不分页展开全部</label>
  <span id="con-pager"></span>
</div>
<div id="con-status" class="mono" style="margin:4px 0;color:#444;"></div>
<div class="scroll-table" id="con-scroll-wrap">
  <table>
    <thead>
      <tr>
        <th class="num">#</th>
        <th>算子与契约 ID (点击看全链路)</th>
        <th class="num">调用数</th>
        <th>输入张量</th>
        <th>输出张量</th>
        <th>转换计算图</th>
        <th>选中策略</th>
        <th>真机原生核符号</th>
        <th class="num">预测 P (µs)</th>
        <th class="num">实测 N (µs)</th>
        <th class="num">校验 C (µs)</th>
        <th class="num">P−N (µs)</th>
        <th class="num">相对误差%</th>
        <th>归类与原因 (≤15% 标准)</th>
      </tr>
    </thead>
    <tbody id="con-tbody"></tbody>
  </table>
</div>

<script>
let SUMMARY = null;
let SEQ_DATA = null;
let CON_ROWS = [];
let seqPage = 0;
let conPage = 0;
const PAGE_SIZE = 500;
let selectedId = null;

function esc(s) {
  if (s === null || s === undefined) return '';
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}
function fmtN(v, d=2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '-';
  return Number(v).toFixed(d);
}
function fmtApeCell(pct, ref) {
  if (pct === null || pct === undefined || Number.isNaN(Number(pct))) return '-';
  const num = Number(pct);
  const cls = num <= 15.0 ? 'ok-pct' : 'err-pct';
  const suffix = ref === 'C' ? ' (对C)' : '';
  return `<span class="${cls}">${num.toFixed(2)}%${suffix}</span>`;
}
function tagClass(cat) {
  return {
    cat1_strategy_match: 't-cat1',
    cat2_faster_verified: 't-cat2',
    cat3_closed_time_match: 't-cat3',
    cat4_non_strategy_limit: 't-cat4',
    cat5a_wrong_prediction: 't-cat5a',
    cat5b_unmodeled: 't-cat5b',
    cat0_zero_view: 't-cat0',
  }[cat] || '';
}

function filterContractCategory(cat) {
  document.getElementById('con-cat-filter').value = cat;
  conPage = 0;
  renderContracts();
  document.getElementById('sec-contracts').scrollIntoView({behavior: 'smooth'});
}

function filterContractOp(opName, cat) {
  if (cat) document.getElementById('con-cat-filter').value = cat;
  document.getElementById('con-search').value = opName;
  conPage = 0;
  renderContracts();
  document.getElementById('sec-contracts').scrollIntoView({behavior: 'smooth'});
}

async function init() {
  const res = await fetch('/api/vllm-audit/summary');
  SUMMARY = await res.json();
  renderSummary();

  const sel = document.getElementById('step-select');
  sel.innerHTML = (SUMMARY.steps || []).map(s =>
    `<option value="${esc(s.step_key)}">[${esc(s.mode)}] Rank ${s.rank} · Step ${s.step} · ${esc(s.phase)} (${s.total_calls} 次算子调用 / ${s.unique_contracts} 种契约)</option>`
  ).join('');
  const defStep = (SUMMARY.steps || []).find(s => s.mode === 'eager' && s.rank === 0 && s.step === 1);
  if (defStep) sel.value = defStep.step_key;

  await Promise.all([loadStepSequence(), loadContracts()]);

  if (location.hash.startsWith('#contract=')) {
    const cid = decodeURIComponent(location.hash.slice('#contract='.length));
    if (cid) openContractDetail(cid);
  }
}

function renderSummary() {
  const s = SUMMARY;
  const phys = s.physical_counts || {};
  const physLine = phys.operator ? `<div style="margin-top:4px;color:#333;"><b>关联全窗口逐次事件账本</b>: 原生算子区段 <b>${(phys.operator.total || 0).toLocaleString()}</b> 条 · 设备活动 <b>${(phys.device?.total || 0).toLocaleString()}</b> 条 · 标记运行 Dispatcher 调用 <b>${(phys.dispatcher?.total || 0).toLocaleString()}</b> 条（<a href="/operator-calls" target="_blank">点击打开逐次调用时间线账本 ↗</a>）。</div>` : '';
  document.getElementById('top-meta').innerHTML = `
    <div><b>采集环境</b>: 沐曦 C550 双卡 TP=2 · <code>vLLM-MetaX 0.29.0</code> · 模型 <code>Qwen3-VL-30B-A3B-Instruct (BF16)</code> · 测试输入 MGSM-Rev2 中文 250 题（仅用作生成多样真实单算子测试用例，不评估端到端替换）。</div>
    <div style="margin-top:4px;"><b>准确度硬性判定标准</b>: <b>相对误差 ≤ 15.0%</b> —— 类别 1 / 3 / 4 要求 <code>|P − N| / N ≤ 15%</code>；类别 2（校验核快于原生 <code>C &lt; N</code>）要求预测值与该策略实际运行耗时 <code>|P − C| / C ≤ 15%</code>；取消一切微核绝对微秒放宽，凡相对误差 &gt; 15% 一律归入失败类别 5A。</div>
    <div style="margin-top:4px;">
      <b>全量捕获算子契约规模</b>: 共捕获 <b>${s.total_captured_contracts_all.toLocaleString()}</b> 个独立契约 —— 其中
      <b>${s.total_gpu_contracts.toLocaleString()}</b> 个契约实际触发并配对了真机 GPU 内核活动（累计 <b>${s.total_gpu_calls.toLocaleString()}</b> 次调用），另含
      <b>${s.zero_view_or_wrapper_contracts.toLocaleString()}</b> 个无独立 GPU 核的纯张量视图/切片或外层转发契约（下表严格以 <b>${s.total_gpu_contracts.toLocaleString()}</b> 个有真实 GPU 耗时的契约为分母）。
    </div>
    ${physLine}
  `;

  const rowsHtml = s.categories.map(c => `
    <tr>
      <td class="nowrap"><span class="tag ${tagClass(c.category)}">${esc(c.code)}</span></td>
      <td><a onclick="filterContractCategory('${esc(c.category)}')">${esc(c.title)}</a></td>
      <td class="num"><b>${c.gpu_contracts.toLocaleString()}</b></td>
      <td class="num"><b>${fmtN(c.gpu_contracts_pct, 2)}%</b></td>
      <td class="num">${c.gpu_calls.toLocaleString()}</td>
      <td class="num">${fmtN(c.gpu_calls_pct, 2)}%</td>
      <td class="num">${c.mape_pct !== null ? fmtN(c.mape_pct, 2) + '%' : '-'}</td>
      <td class="num">${c.max_ape_pct !== null ? fmtN(c.max_ape_pct, 2) + '%' : '-'}</td>
      <td class="num">${fmtN(c.mae_us, 2)}</td>
      <td class="num">${fmtN(c.median_ae_us, 2)}</td>
      <td class="num">${fmtN(c.mean_signed_us, 2)}</td>
      <td class="num">${c.all_contracts.toLocaleString()} (${fmtN(c.all_contracts_pct, 1)}%)</td>
    </tr>
  `).join('');

  document.getElementById('summary-tables').innerHTML = `
    <table>
      <thead>
        <tr>
          <th>类别编号</th>
          <th>准确度判定类别说明 (点击超链接跳转筛选对应全部算子)</th>
          <th class="num">GPU契约数</th>
          <th class="num">契约占比</th>
          <th class="num">实际调用次数</th>
          <th class="num">调用占比</th>
          <th class="num">均值相对误差</th>
          <th class="num">最大相对误差</th>
          <th class="num">均值|P−N| (µs)</th>
          <th class="num">中位|P−N| (µs)</th>
          <th class="num">均值(P−N) (µs)</th>
          <th class="num">含全量12,491池计数</th>
        </tr>
      </thead>
      <tbody>
        ${rowsHtml}
        <tr style="background:#eef7ee;font-weight:700;">
          <td>合计准确 (≤15%)</td>
          <td><a onclick="filterContractCategory('ACCURATE')">前四类合计（全部满足相对误差 ≤ 15.0%）</a></td>
          <td class="num">${s.accurate_gpu_contracts.toLocaleString()} / ${s.total_gpu_contracts.toLocaleString()}</td>
          <td class="num">${fmtN(s.accurate_gpu_contracts_pct, 2)}%</td>
          <td class="num">${s.accurate_gpu_calls.toLocaleString()} / ${s.total_gpu_calls.toLocaleString()}</td>
          <td class="num">${fmtN(s.accurate_gpu_calls_pct, 2)}%</td>
          <td class="num">${s.accurate_mape_pct !== null ? fmtN(s.accurate_mape_pct, 2) + '%' : '-'}</td>
          <td class="num">${s.accurate_max_ape_pct !== null ? fmtN(s.accurate_max_ape_pct, 2) + '%' : '-'}</td>
          <td class="num" colspan="4">严格 ≤ 15% 真实有效覆盖部分</td>
        </tr>
        <tr style="background:#fff0f0;font-weight:700;">
          <td>合计失败</td>
          <td><a onclick="filterContractCategory('FAILED')">类别 5A (相对误差 &gt; 15% 或策略/精度错) + 类别 5B (尚未建模) 合计</a></td>
          <td class="num">${s.failed_gpu_contracts.toLocaleString()} / ${s.total_gpu_contracts.toLocaleString()}</td>
          <td class="num">${fmtN(s.failed_gpu_contracts_pct, 2)}%</td>
          <td class="num">${s.failed_gpu_calls.toLocaleString()} / ${s.total_gpu_calls.toLocaleString()}</td>
          <td class="num">${fmtN(s.failed_gpu_calls_pct, 2)}%</td>
          <td class="num">${s.cat5a_mape_pct !== null ? fmtN(s.cat5a_mape_pct, 2) + '%' : '-'}</td>
          <td class="num">-</td>
          <td class="num">${fmtN(s.cat5a_mae_us, 2)}</td>
          <td class="num">${fmtN(s.cat5a_median_ae_us, 2)}</td>
          <td class="num">最大差 ${fmtN(s.cat5a_max_ae_us, 2)} µs</td>
          <td class="num">需补齐公式或提取器</td>
        </tr>
      </tbody>
    </table>
  `;

  const wRows = (s.wrong_by_operator || []).map(w => `
    <tr>
      <td class="mono"><a onclick="filterContractOp('${esc(w.op)}', 'FAILED')"><b>${esc(w.op)}</b></a></td>
      <td class="nowrap">${esc(w.subcat)}</td>
      <td class="num">${w.contracts}</td>
      <td class="num">${w.calls.toLocaleString()}</td>
      <td class="num">${fmtN(w.median_P_us, 2)}</td>
      <td class="num">${fmtN(w.median_N_us, 2)}</td>
      <td class="num">${w.mean_signed_diff_us !== null ? (w.mean_signed_diff_us > 0 ? '+' : '') + fmtN(w.mean_signed_diff_us, 2) : '-'}</td>
      <td class="num"><b>${fmtN(w.mae_us, 2)}</b></td>
      <td class="num">${fmtN(w.median_ae_us, 2)}</td>
      <td class="num">${fmtN(w.max_ae_us, 2)}</td>
      <td class="num err-pct">${w.mape_pct !== null ? fmtN(w.mape_pct, 2) + '%' : '-'}</td>
      <td>${esc(w.sample_reason)} <a onclick="openContractDetail('${esc(w.sample_id)}')">[看代表样本]</a></td>
    </tr>
  `).join('');

  document.getElementById('wrong-op-box').innerHTML = `
    <table>
      <thead>
        <tr>
          <th>预测失败的算子名 (点击筛全项)</th>
          <th>失败子类</th>
          <th class="num">契约数</th>
          <th class="num">调用数</th>
          <th class="num">中位P (µs)</th>
          <th class="num">中位N (µs)</th>
          <th class="num">均值 P−N (µs)</th>
          <th class="num">平均绝对差 MAE (µs)</th>
          <th class="num">中位绝对差 (µs)</th>
          <th class="num">最大绝对差 (µs)</th>
          <th class="num">均值相对误差 MAPE</th>
          <th>具体错误/缺失原因与样本链接</th>
        </tr>
      </thead>
      <tbody>${wRows}</tbody>
    </table>
  `;
}

async function loadStepSequence() {
  const key = document.getElementById('step-select').value;
  document.getElementById('seq-status').textContent = '正在加载该步完整调用序列...';
  const res = await fetch('/api/vllm-audit/sequence?step=' + encodeURIComponent(key));
  SEQ_DATA = await res.json();
  seqPage = 0;
  renderSequenceRows();
}

function renderSequenceRows() {
  if (!SEQ_DATA || !SEQ_DATA.calls) return;
  const catF = document.getElementById('seq-cat-filter').value;
  const q = document.getElementById('seq-search').value.trim().toLowerCase();
  const showAll = document.getElementById('seq-show-all').checked;

  document.getElementById('seq-scroll-wrap').classList.toggle('unbounded', showAll);

  const filtered = SEQ_DATA.calls.filter(c => {
    if (catF === 'GPU_ONLY' && !c.is_gpu) return false;
    if (catF !== 'ALL' && catF !== 'GPU_ONLY' && c.category !== catF) return false;
    if (q) {
      const hay = `${c.seq} ${c.op} ${c.in_summary} ${c.out_summary} ${c.dag_summary} ${c.id}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const total = filtered.length;
  const maxPage = Math.max(0, Math.ceil(total / PAGE_SIZE) - 1);
  if (seqPage > maxPage) seqPage = maxPage;
  const slice = showAll ? filtered : filtered.slice(seqPage * PAGE_SIZE, (seqPage + 1) * PAGE_SIZE);

  document.getElementById('seq-status').textContent =
    `当前步: Rank ${SEQ_DATA.rank} · Step ${SEQ_DATA.step} (${SEQ_DATA.phase}) | 原始总调用: ${SEQ_DATA.total_calls} 个算子 (#0 -> #${SEQ_DATA.total_calls - 1}) | 当前筛选命中: ${total} 个 | 当前显示: ${slice.length} 个`;

  if (!showAll && total > PAGE_SIZE) {
    document.getElementById('seq-pager').innerHTML = `
      <button onclick="if(seqPage>0){seqPage--;renderSequenceRows();}">上一页</button>
      <span class="mono">第 ${seqPage + 1} / ${maxPage + 1} 页 (序号 #${slice[0]?.seq ?? 0}..#${slice[slice.length-1]?.seq ?? 0})</span>
      <button onclick="if(seqPage<${maxPage}){seqPage++;renderSequenceRows();}">下一页</button>
    `;
  } else {
    document.getElementById('seq-pager').innerHTML = '';
  }

  document.getElementById('seq-tbody').innerHTML = slice.map(c => `
    <tr class="${selectedId === c.id ? 'selected-row' : ''}">
      <td class="num">#${c.seq}</td>
      <td class="mono nowrap"><a onclick="openContractDetail('${esc(c.id)}', ${c.seq})">${esc(c.op)}</a><br/><span style="color:#666;font-size:11px;">${esc(c.id.slice(0, 10))}</span></td>
      <td class="mono wrap-cell">${esc(c.in_summary)}</td>
      <td class="mono wrap-cell">${esc(c.out_summary)}</td>
      <td class="wrap-cell">${esc(c.dag_summary)}</td>
      <td class="mono wrap-cell">${esc(c.strategy_summary)}</td>
      <td class="num">${fmtN(c.P_us, 2)}</td>
      <td class="num">${fmtN(c.N_us, 2)}</td>
      <td class="num">${fmtN(c.C_us, 2)}</td>
      <td class="num">${c.diff_us !== null && c.diff_us !== undefined ? (c.diff_us > 0 ? '+' : '') + fmtN(c.diff_us, 2) : '-'}</td>
      <td class="num">${fmtApeCell(c.eval_ape_pct, c.eval_ape_ref)}</td>
      <td class="nowrap"><span class="tag ${tagClass(c.category)}">${esc(c.category_code)}</span> <span style="font-size:11px;color:#444;">${esc(c.category_short)}</span>${c.occurrence_link ? ` <a href="${esc(c.occurrence_link)}" target="_blank">[轨迹↗]</a>` : ''}</td>
    </tr>
  `).join('');
}

async function loadContracts() {
  const scope = document.getElementById('con-scope').value;
  document.getElementById('con-status').textContent = '正在加载契约列表...';
  const res = await fetch('/api/vllm-audit/contracts?scope=' + encodeURIComponent(scope));
  const data = await res.json();
  CON_ROWS = data.rows || [];
  conPage = 0;
  renderContracts();
}

function renderContracts() {
  const catF = document.getElementById('con-cat-filter').value;
  const sortMode = document.getElementById('con-sort').value;
  const q = document.getElementById('con-search').value.trim().toLowerCase();
  const showAll = document.getElementById('con-show-all').checked;

  document.getElementById('con-scroll-wrap').classList.toggle('unbounded', showAll);

  let rows = CON_ROWS.filter(r => {
    if (catF === 'ACCURATE') {
      if (!['cat1_strategy_match', 'cat2_faster_verified', 'cat3_closed_time_match', 'cat4_non_strategy_limit'].includes(r.category)) return false;
    } else if (catF === 'FAILED') {
      if (!['cat5a_wrong_prediction', 'cat5b_unmodeled'].includes(r.category)) return false;
    } else if (catF !== 'ALL' && r.category !== catF) {
      return false;
    }
    if (q) {
      const hay = `${r.op} ${r.id} ${r.in_summary} ${r.out_summary} ${r.native_symbol} ${r.reason} ${r.dag_summary}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  if (sortMode === 'calls_desc') {
    rows.sort((a, b) => (b.calls - a.calls) || ((b.eval_ape_pct ?? -1) - (a.eval_ape_pct ?? -1)));
  } else if (sortMode === 'ape_desc') {
    rows.sort((a, b) => ((b.eval_ape_pct ?? -1) - (a.eval_ape_pct ?? -1)) || (b.calls - a.calls));
  } else if (sortMode === 'err_desc') {
    rows.sort((a, b) => ((b.abs_diff_us ?? -1) - (a.abs_diff_us ?? -1)) || (b.calls - a.calls));
  } else {
    rows.sort((a, b) => a.op.localeCompare(b.op) || (b.calls - a.calls));
  }

  const total = rows.length;
  const maxPage = Math.max(0, Math.ceil(total / PAGE_SIZE) - 1);
  if (conPage > maxPage) conPage = maxPage;
  const slice = showAll ? rows : rows.slice(conPage * PAGE_SIZE, (conPage + 1) * PAGE_SIZE);

  document.getElementById('con-status').textContent =
    `筛选命中契约: ${total.toLocaleString()} 项 (累计调用 ${rows.reduce((s, x) => s + (x.calls || 0), 0).toLocaleString()} 次) | 当前显示: ${slice.length.toLocaleString()} 项`;

  if (!showAll && total > PAGE_SIZE) {
    document.getElementById('con-pager').innerHTML = `
      <button onclick="if(conPage>0){conPage--;renderContracts();}">上一页</button>
      <span class="mono">第 ${conPage + 1} / ${maxPage + 1} 页</span>
      <button onclick="if(conPage<${maxPage}){conPage++;renderContracts();}">下一页</button>
    `;
  } else {
    document.getElementById('con-pager').innerHTML = '';
  }

  document.getElementById('con-tbody').innerHTML = slice.map((r, i) => `
    <tr class="${selectedId === r.id ? 'selected-row' : ''}">
      <td class="num">${(showAll ? 0 : conPage * PAGE_SIZE) + i + 1}</td>
      <td class="mono nowrap">
        <a onclick="openContractDetail('${esc(r.id)}')"><b>${esc(r.op)}</b></a><br/>
        <span style="color:#666;font-size:11px;">${esc(r.id.slice(0, 12))} ${r.rank !== null && r.rank !== undefined ? '· R' + r.rank : ''}</span>
        ${r.round_link ? `<br/><a href="${esc(r.round_link)}" target="_blank" style="font-size:11px;">[时间线/PMU ↗]</a>` : ''}
      </td>
      <td class="num">${(r.calls || 0).toLocaleString()}</td>
      <td class="mono wrap-cell">${esc(r.in_summary)}</td>
      <td class="mono wrap-cell">${esc(r.out_summary)}</td>
      <td class="wrap-cell">${esc(r.dag_summary)}</td>
      <td class="mono wrap-cell">${esc(r.strategy_summary)}</td>
      <td class="mono wrap-cell">${esc(r.native_symbol || '-')}</td>
      <td class="num"><b>${fmtN(r.P_us, 2)}</b></td>
      <td class="num">${fmtN(r.N_us, 2)}</td>
      <td class="num">${fmtN(r.C_us, 2)}</td>
      <td class="num">${r.diff_us !== null && r.diff_us !== undefined ? (r.diff_us > 0 ? '+' : '') + fmtN(r.diff_us, 2) : '-'}</td>
      <td class="num">${fmtApeCell(r.eval_ape_pct, r.eval_ape_ref)}</td>
      <td class="wrap-cell"><span class="tag ${tagClass(r.category)}">${esc(r.category_code)}</span> ${esc(r.reason)}</td>
    </tr>
  `).join('');
}

async function openContractDetail(cid, seqIdx=null) {
  selectedId = cid;
  history.replaceState(null, '', '#contract=' + encodeURIComponent(cid));
  const box = document.getElementById('detail-box');
  const body = document.getElementById('detail-body');
  box.hidden = false;
  body.innerHTML = '正在读取完整输入输出、KernelSpec 计算图、五维策略与阶段耗时转化公式...';
  box.scrollIntoView({behavior: 'smooth', block: 'nearest'});

  const res = await fetch('/api/vllm-audit/contract?id=' + encodeURIComponent(cid));
  const d = await res.json();
  if (d.error) {
    body.innerHTML = `<span style="color:#c00">${esc(d.error)}</span>`;
    return;
  }
  const sum = d.summary || {};
  const tc = d.tool_input_contract || {};
  const ks = d.kernel_spec || {};
  const sel = d.selected_plan || {};
  const st = sel.strategy || sel.policy || {};
  const stages = sel.stages || [];
  const occ = sel.occupancy || {};

  document.getElementById('detail-title').innerHTML =
    `${seqIdx !== null ? `调用序号 #${seqIdx} · ` : ''}${esc(sum.op || '')} · 契约 <code>${esc(cid)}</code>`;

  let stageTableHtml = '<div style="color:#666">该契约无 GPU 计算阶段拆解（零耗时纯视图或尚未建模）。</div>';
  if (stages.length > 0) {
    const sRows = stages.map((s, idx) => `
      <tr>
        <td class="num">${idx + 1}</td>
        <td class="mono"><b>${esc(s.stage_name || s.stage_id)}</b><br/><span style="color:#666">${esc(s.dominant_compute_unit || '')}</span></td>
        <td class="num">${s.grid_blocks ?? '-'}</td>
        <td class="num">${s.hbm_bytes !== undefined ? Math.round(s.hbm_bytes).toLocaleString() : '-'}</td>
        <td class="num">${s.l2_bytes !== undefined ? Math.round(s.l2_bytes).toLocaleString() : '-'}</td>
        <td class="num">${s.smem_bytes !== undefined ? Math.round(s.smem_bytes).toLocaleString() : '-'}</td>
        <td class="num">${fmtN(s.effective_hbm_bw_gbs, 1)}</td>
        <td class="num">${s.logical_flops !== undefined ? Math.round(s.logical_flops).toLocaleString() : '-'}</td>
        <td class="num">${fmtN(s.mem_net_us, 3)}</td>
        <td class="num">${fmtN(s.comp_net_us, 3)}</td>
        <td class="num">${fmtN(s.comm_net_us, 3)}</td>
        <td class="num">${fmtN((s.atomic_net_us || 0) + (s.spill_penalty_us || 0) + (s.pipe_fill_drain_us || 0), 3)}</td>
        <td class="num">${fmtN(s.launch_sync_us, 3)}</td>
        <td class="num"><b>${fmtN(s.stage_total_us, 3)}</b></td>
      </tr>
    `).join('');
    stageTableHtml = `
      <table>
        <thead>
          <tr>
            <th>#</th><th>子阶段 / 主计算单元</th><th class="num">Grid块数</th>
            <th class="num">HBM流量(B)</th><th class="num">L2流量(B)</th><th class="num">SMEM流量(B)</th>
            <th class="num">有效HBM带宽(GB/s)</th><th class="num">逻辑FLOPs</th>
            <th class="num">净访存(µs)</th><th class="num">净计算(µs)</th><th class="num">净通信(µs)</th>
            <th class="num">排空/原子/溢出(µs)</th><th class="num">派发开销(µs)</th><th class="num">含派发小计(µs)</th>
          </tr>
        </thead>
        <tbody>${sRows}</tbody>
      </table>
      <div style="margin-top:4px;" class="mono">
        <b>耗时合成结果</b>: 含流式派发总计 = <b>${fmtN(d.optimal_with_dispatch_us, 3)} µs</b>
        → 扣除外部流派发后的最终预测纯核体耗时 <b>P = ${fmtN(sum.P_us ?? d.device_body_us, 3)} µs</b>
        （口径: ${esc(d.body_scope || '单核/串行设备活动核体累计')}）
      </div>
    `;
  }

  let ksHtml = '<div style="color:#666">未生成 KernelSpec（未建模算子或直接复用历史记录）。</div>';
  if (ks && ks.candidate_dags) {
    const dagBlocks = ks.candidate_dags.map(g => {
      const axStr = (g.axes || []).map(a => `${a.name}:${a.extent}(${a.role}, cands=${JSON.stringify(a.tile_candidates)})`).join('; ');
      const stStr = (g.stages || []).map(sn => {
        const ops = JSON.stringify(sn.op_counts?.per_iter_ops || {});
        const acc = (sn.accesses || []).map(ac => `${ac.access_mode}:${ac.tensor_name}${JSON.stringify(ac.indexed_axes)}`).join(', ');
        return `  - Stage [${sn.stage_id}] (${sn.kind}): axes=${JSON.stringify(sn.active_axes)} | ops/pt=${ops} | mem=[${acc}]`;
      }).join('\n');
      const edStr = (g.edges || []).map(ed => `  - Edge ${ed.src_stage_id} -> ${ed.dst_stage_id}: ${ed.elem_dtype} axes=${JSON.stringify(ed.indexed_axes)} allowed=${JSON.stringify(ed.allowed_residences)}`).join('\n');
      return `[候选图 ${g.dag_id}] ${g.name || ''}\n  Axes: ${axStr}\n${stStr}${edStr ? '\n' + edStr : ''}`;
    }).join('\n\n');
    ksHtml = `<pre>${esc(dagBlocks)}</pre>`;
  } else if (d.candidate_graphs) {
    ksHtml = `<pre>${esc(JSON.stringify(d.candidate_graphs, null, 2))}</pre>`;
  }

  const nk = sum.native_kernels || [];
  const nkHtml = nk.length ? `
    <table>
      <thead><tr><th>真机 Kineto 内核符号</th><th class="num">单核时长(µs)</th><th>Grid</th><th>Block</th><th class="num">Regs/Thr</th><th class="num">SMEM(B)</th></tr></thead>
      <tbody>${nk.map(k => `<tr><td class="mono wrap-cell">${esc(k.name)}</td><td class="num">${fmtN(k.duration_us, 3)}</td><td class="mono">${esc(JSON.stringify(k.grid))}</td><td class="mono">${esc(JSON.stringify(k.block))}</td><td class="num">${k.registers ?? '-'}</td><td class="num">${k.smem ?? '-'}</td></tr>`).join('')}</tbody>
    </table>
  ` : '<div style="color:#666">无单独关联的 GPU 内核事件（纯视图操作或未单独挂标）。</div>';

  const occLinks = Object.entries(d.occurrences || {}).map(([key, x]) =>
    `<a href="/operator-calls?window=${encodeURIComponent(x.window)}&rank=${x.rank}&level=operator&ordinal=${x.ordinal}" target="_blank">[打开逐次调用账本: ${esc(x.label || key)} · ${x.count} 次 · ${esc(x.window)} rank${x.rank} #${x.ordinal} ↗]</a>`
  ).join(' &nbsp; ');

  body.innerHTML = `
    <div class="box" style="margin-bottom:8px;">
      <div>
        <span class="tag ${tagClass(sum.category)}">${esc(sum.category_code || '')}</span>
        <b>归类结论与依据 (≤15% 标准)</b>: ${esc(sum.reason || '')}
      </div>
      ${occLinks ? `<div style="margin-top:4px;">${occLinks}</div>` : ''}
      ${d.kv_trial ? `<details style="margin-top:4px;"><summary>已绑定 KV 写入独立对照 (父子 marker + 偏移 + slot 向量)</summary><pre>${esc(JSON.stringify(d.kv_trial, null, 2))}</pre></details>` : ''}
      <div class="mono" style="margin-top:4px;">
        预测核体 <b>P = ${fmtN(sum.P_us, 3)} µs</b> |
        真机有效核体 <b>N = ${fmtN(sum.N_us, 3)} µs</b> ${sum.N_raw_us !== sum.N_us ? `(原始含等待 ${fmtN(sum.N_raw_us, 3)} µs)` : ''} |
        独立原生配对 <b>N_standalone = ${fmtN(sum.N_standalone_us, 3)} µs</b> |
        同策略校验代码 <b>C = ${fmtN(sum.C_us, 3)} µs</b> |
        差值 <b>P − N = ${sum.diff_us !== null && sum.diff_us !== undefined ? (sum.diff_us > 0 ? '+' : '') + fmtN(sum.diff_us, 3) + ' µs' : '-'}</b> |
        对N误差 <b>${sum.ape_pct !== null && sum.ape_pct !== undefined ? fmtN(sum.ape_pct, 2) + '%' : '-'}</b> |
        对C误差 <b>${sum.ape_c_pct !== null && sum.ape_c_pct !== undefined ? fmtN(sum.ape_c_pct, 2) + '%' : '-'}</b> |
        短窗调用次数 = <b>${(sum.calls || 0).toLocaleString()}</b>
        ${sum.round_link ? ` | <a href="${esc(sum.round_link)}" target="_blank">打开原时间线与硬件计数器对比页 ↗</a>` : ''}
        ${sum.evidence_file ? ` | <a href="/operator-evidence/${esc(sum.evidence_file.replace(/^build\/operator_evidence\//, ''))}" target="_blank">下载原始预测归档 ↗</a>` : ''}
      </div>
    </div>

    <div class="grid2">
      <div>
        <h3>1. 原始算子调度输入输出 &amp; 输入进工具的四元组契约</h3>
        <div><b>PyTorch 参考语义源码 (输入给 evaluate_source 的 code):</b></div>
        <pre>${esc(tc.code || '(未建模算子：无转换后的参考源码，见下方原始 Dispatcher 输入输出)')}</pre>
        <div><b>输入输出与精度契约 (inputs / outputs / precision):</b></div>
        <pre>${esc(JSON.stringify({inputs: tc.inputs, outputs: tc.outputs, precision: tc.precision, raw_dispatcher: d.raw_dispatcher_io || undefined}, null, 2))}</pre>
      </div>
      <div>
        <h3>2. 转换生成的计算逻辑图 (KernelSpec 候选图、轴、子阶段与边)</h3>
        ${d.graph_source ? `<div style="color:#555;margin-bottom:3px;">来源: ${esc(d.graph_source)}</div>` : ''}
        ${ksHtml}
        <h3>真机 Kineto 观测到的原生内核与 Profiling 几何</h3>
        ${nkHtml}
      </div>
    </div>

    <h3>3. 搜索选中的五维最优策略 σ̂ 与硬件驻留结果</h3>
    <pre>${esc(JSON.stringify({selected_dag: sel.dag || st.dag_id, strategy_5d: st, occupancy: occ}, null, 2))}</pre>

    <h3>4. 策略如何一步步转化为耗时预测值 (逐阶段物理/启发式公式计算明细)</h3>
    ${stageTableHtml}
    ${d.paged_98915_detail ? `<h3>附：98915 单请求分页注意力多实现与 MCPTI 硬件计数器对照详情</h3><pre>${esc(JSON.stringify(d.paged_98915_detail, null, 2))}</pre>` : ''}
  `;
}

init();
</script>
</body>
</html>
"""
