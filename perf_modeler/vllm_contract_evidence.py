"""vLLM captured operator contracts, recorded strategies, and occurrence-linked measurements."""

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


def _read_json(path: Path) -> Any:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


# These describe different evidence and cannot be added into an accuracy score.
CATEGORY_META = {
    key: {"code": label, "short": label, "title": label}
    for key, label in {
        **ledger.CATEGORIES,
        "mixed": "同一契约有多种调用结论",
        "unmodeled": "缺少预测",
    }.items()
}


def _native_evidence():
    """Group native occurrences by identical contract ID; keep a link for each observed result."""
    by_contract = defaultdict(dict)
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
            bucket = by_contract[row["key"]].setdefault(category, {
                "count": 0, "window": row["window"], "rank": row["rank"], "ordinal": row["ordinal"],
            })
            bucket["count"] += row["calls"]
        paired = dict(db.execute("""
            SELECT category, count(*) FROM event
            WHERE level='operator' AND native_us>0 AND predicted_us IS NOT NULL
            GROUP BY category
        """))
    data = ledger.summary()
    total = sum(paired.values())
    data["counts"]["paired_device_operators"] = {
        "total": total,
        "categories": {name: {"count": paired.get(index, 0),
                              "percent": 100 * paired.get(index, 0) / total if total else 0}
                       for index, name in enumerate(labels)},
    }
    return by_contract, data


@lru_cache(maxsize=2)
def _marked_occurrences(rank):
    """Resolve markers only inside their original tagged run, never across runs by ordinal."""
    result = {}
    if not ledger.DATABASE.is_file():
        return result
    with closing(ledger.database()) as db:
        for window in ledger.summary()["windows"]:
            if window["rank"] != rank:
                continue
            trace = _read_json(WS_ROOT / window["marked_trace"])["traceEvents"]
            markers = sorted((e for e in trace if e.get("cat") == "user_annotation"
                              and e["name"].startswith("vllm_op/")), key=lambda e: (e["ts"], -e["dur"]))
            entries = db.execute(
                "SELECT e.ordinal,c.key,e.category FROM event e JOIN contract c ON c.id=e.contract "
                "WHERE e.window=? AND e.rank=? AND e.level='dispatcher' ORDER BY e.ordinal", (window["window"],rank))
            for entry, event in zip(entries, markers, strict=True):
                result[event["name"]] = (entry["key"], list(ledger.CATEGORIES)[entry["category"]],
                                          window["window"], entry["ordinal"])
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
        sessions = (
            ("eager", "vllm-moe-98901-eager-kineto/contracts"),
            ("eager-b2", "vllm-moe-98901-eager-kineto/b2-session/contracts"),
            ("marked", "vllm-moe-98901-marked-kineto/contracts"),
        )
        for mode, folder in sessions:
            for path in sorted((EVIDENCE_DIR / folder).glob("contracts-*.json.gz")):
                span = _read_json(path)
                rank, step = span["rank"], span["step"]
                for cid, value in span["contracts"].items():
                    self._raw_captures.setdefault(cid, (rank, value))
                if span["calls"]:
                    key = f"{mode}-r{rank}-s{step}"
                    self.step_files[key] = path
                    self.step_index.append({
                        "step_key": key, "mode": mode, "rank": rank, "step": step, "phase": span["phase"],
                        "total_calls": len(span["calls"]), "unique_contracts": len(span["contracts"]),
                        "file": str(path.relative_to(WS_ROOT)),
                    })
        self.step_index.sort(key=lambda row: (row["mode"], row["rank"], row["step"]))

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
                if r.get("native_contract"):
                    self._raw_captures.setdefault(k, (r.get("rank"), r["native_contract"]))
                if r.get("native_contract"):
                    self._raw_captures.setdefault(k, (r.get("rank"), r["native_contract"]))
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

        # 4. Build unified records for all 1,565 GPU-active contracts & all 12,491 total contracts
        sc_map: Dict[str, Dict[str, Any]] = {}
        for r in d901.get("service_comparisons", []):
            sc_map[r["case_id"]] = r

        all_keys = list(sc_map) + sorted((closure_ids | self._raw_captures.keys()) - sc_map.keys())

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
            for ev in evs:
                det = ev.get("details") or {}
                native_kernels.append(
                    {
                        "name": ev.get("name", ""),
                        "duration_us": ev.get("duration_us"),
                        "grid": det.get("grid"),
                        "block": det.get("block"),
                        "registers": det.get("registers_per_thread", det.get("registers per thread")),
                        "smem": det.get("shared_memory_bytes", det.get("shared memory")),
                    }
                )
            native_sym_short = native_kernels[0]["name"].split("<")[0].split("(")[0] if native_kernels else ""

            extra_round_link = s_case.get("actual", {}).get("details", {}).get("实作及 PMU")
            trials = self._kv_trials.get(cid, {}).get("cases", [])
            if len(trials) == 1 and trials[0].get("correct") and trials[0].get("same_schedule"):
                matched_trial = trials[0]
                extra_round_link = "?round=vllm-kv-write-98907"
                standalone_n_us, c_us = matched_trial["N_us"], matched_trial["C_us"]
            if op == "vllm::unified_attention_with_output" and cid.rsplit("_", 1)[-1] in self._paged_98915:
                extra_round_link = "?round=vllm-decode-paged-98915"

            is_gpu_active = cid in sc_map
            n_ref = ord_n_us if ord_n_us is not None else standalone_n_us
            evidence = self._occurrences.get(cid, {})
            cat_key, cat_reason = self._classify_contract(evidence, p_us)
            includes_peer_wait = "对端到达等待" in str((sc_row or {}).get("trial_status", "")) and ord_n_us is not None
            diff_us = round(float(p_us) - float(n_ref), 3) if (p_us is not None and n_ref is not None) else None
            abs_diff_us = round(abs(diff_us), 3) if diff_us is not None else None
            ape_pct = round(abs_diff_us / n_ref * 100, 2) if abs_diff_us is not None and n_ref else None
            c_eff = c_us if c_us is not None else timed_c_us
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
                "N_us": round(float(n_ref), 3) if n_ref is not None else None,
                "N_raw_us": round(float(n_ref), 3) if n_ref is not None else None,
                "N_standalone_us": round(float(standalone_n_us), 3) if standalone_n_us is not None else None,
                "C_us": round(c_eff, 3) if c_eff is not None else None,
                "diff_us": diff_us,
                "abs_diff_us": abs_diff_us,
                "ape_pct": ape_pct,
                "native_symbol": native_sym_short,
                "reference_scope": ("原生服务区段中位数，含对端到达等待" if includes_peer_wait
                                    else "原生服务设备区段中位数" if ord_n_us is not None
                                    else "同契约独立测试" if standalone_n_us is not None else None),
                "includes_peer_wait": includes_peer_wait,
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

    @staticmethod
    def _classify_contract(evidence, predicted):
        if not evidence:
            if predicted is None:
                return "unmodeled", "该契约缺少可比较的设备时间预测。"
            return "insufficient", "尚无与该契约关联的原生调用级策略证据。"
        breakdown = "，".join(f"{CATEGORY_META[k]['short']} {v['count']} 次" for k, v in evidence.items())
        if len(evidence) > 1:
            return "mixed", breakdown
        (category,) = evidence
        if category == "insufficient" and predicted is None:
            return "unmodeled", breakdown
        return category, breakdown

    def _compute_summary(self):
        all_rows = list(self.contracts.values())
        gpu_rows = [self.contracts[k] for k in self.gpu_contract_ids]
        def category_counts(rows):
            counts = Counter(r["category"] for r in rows)
            return {k: {"count": counts[k], "percent": 100*counts[k]/len(rows) if rows else 0}
                    for k in CATEGORY_META}

        def deviations(rows):
            values = [r["abs_diff_us"] for r in rows if r["abs_diff_us"] is not None]
            return dict(count=len(values), mean_us=mean(values) if values else None,
                        median_us=median(values) if values else None, max_us=max(values, default=None))

        groups = defaultdict(list)
        for row in gpu_rows:
            if "prediction_refuted" in self._occurrences.get(row["id"], {}):
                groups[row["op"]].append(row)
        by_op = [dict(op=op, contracts=len(rows), sample_id=rows[0]["id"], **deviations(rows))
                 for op, rows in sorted(groups.items(), key=lambda kv: -len(kv[1]))]

        return dict(total_captured_contracts_all=len(all_rows), total_gpu_contracts=len(gpu_rows),
                    total_gpu_calls=sum(r["calls"] for r in gpu_rows), steps=self.step_index,
                    contract_counts=category_counts(all_rows), gpu_contract_counts=category_counts(gpu_rows),
                    contract_timing=deviations(gpu_rows),
                    body_timing=deviations([r for r in gpu_rows if not r["includes_peer_wait"]]),
                    categories=CATEGORY_META, wrong_by_operator=by_op,
                    physical_counts=self._ledger_summary.get("counts", {}))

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
                    "category": "unmodeled",
                    "category_code": CATEGORY_META["unmodeled"]["code"],
                    "category_short": CATEGORY_META["unmodeled"]["short"],
                    "reason": "该采样步独有调用，未在主闭合集内建模",
                }
            marked = marker_index.get(item.get("marker"))
            category = "insufficient"
            occurrence_link = None
            if marked and marked[0] == cid:
                _, category, window, ordinal = marked
                occurrence_link = f"/operator-calls?window={window}&rank={d['rank']}&level=dispatcher&ordinal={ordinal}"
            cat_counter[CATEGORY_META[category]["short"]] += 1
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
                    "N_us": None,
                    "C_us": None,
                    "diff_us": None,
                    "category": category,
                    "category_code": CATEGORY_META[category]["code"],
                    "category_short": CATEGORY_META[category]["short"],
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

    @staticmethod
    @lru_cache(maxsize=1)
    def schedule_revisions():
        revisions = defaultdict(list)
        for name in ("grouped-complex-product-98932", "grouped-complex-grid-98936", "vllm-router-topk-98936"):
            path = ROUNDS_DIR / (name + ".json")
            if path.is_file():
                data = _read_json(path)
                comparison = {row["case_id"]: row for row in data.get("contract_comparison", [])}
                for case in data["cases"]:
                    cid = case.get("archive_contract_id")
                    if cid:
                        revisions[cid].append(dict(comparison[case["case_id"]], round=name))
        return revisions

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
        if (kernel_spec is None and f_row.get("selected") and contract
                and {"code", "inputs", "outputs", "precision"} <= contract.keys()):
            kernel_spec = ledger.source_kernel_spec(json.dumps(contract, ensure_ascii=False))
            graph_source = "当前前端从已存源码和输入输出契约重建的 KernelSpec"
        return {
            "schedule_revisions": self.schedule_revisions().get(cid, []),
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
<title>C550 vLLM 算子契约与调用证据</title>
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
  <b>vLLM 单算子全量核验总账 (C550 · Qwen3-VL-30B-A3B · vLLM-MetaX 0.29.0)</b>
  <a href="#sec-summary">1. 调用、契约及实测偏差</a>
  <a href="#sec-sequence">2. 从第1个到最后1个算子顺序流水账</a>
  <a href="#sec-contracts">3. 全量去重算子契约表</a>
  <a href="#detail-box">4. 单算子输入/计算图/策略/公式详情</a>
  <span>|</span>
  <a href="/operator-timeline?round=vllm-moe-service-98901" target="_blank">原时间线与PMU对比页 ↗</a>
  <a href="/?input=kernel-spec">KernelSpec 求解</a>
  <a href="/operator-calls">逐次调用与时间线</a>
  <a href="/vllm-audit?view=relative">当前全量重算与相对误差</a> · <a href="/vllm-audit?view=archive">历史五类统计</a>
  <a href="/" target="_blank">建模主工作台 ↗</a>
</div>

<h1>C550 vLLM 算子契约、预测策略与实测证据</h1>
<div class="box" id="top-meta">正在加载全量算子数据...</div>
<section class="box" id="mechanism-rounds">
  <b>最近的单算子实验</b> · <a href="/operator-timeline#journal">全部迭代记录</a>
  <ul id="recent-mechanisms"></ul>
  <details><summary>按机制查看早期对照</summary>
  <a href="/operator-timeline?round=gemm-wave-partition-98941">GEMM 跨 wave 分工与累加</a> ·
  <a href="/operator-timeline?round=gemm-panel-depth-98944">GEMM 的 K128 与 K256</a> ·
  <a href="/operator-timeline?round=gemm-accumulation-98947">GEMM 累加的精度与耗时</a> ·
  <a href="/operator-timeline?round=wave-partials-98940">CTA 内 FP32 部分和微探针</a> ·
  <a href="/operator-timeline?round=paged-residency-98942">分页注意力的 MMA 与向量路径</a> ·
  <a href="/operator-timeline?round=paged-panel-carry-98945">分页面板边界与在线归约</a> ·
  <a href="/operator-timeline?round=cross-domain-strategies-98943">推荐、视觉和语音新契约</a> ·
  <a href="/operator-timeline?round=cross-domain-issue-98946">按需 gather 与分块发射</a> ·
  <a href="/operator-timeline?round=gemm-native-feed-98931">GEMM 取数与 MMA</a> ·
  <a href="/operator-timeline?round=attention-panels-98924">分页与面板</a> ·
  <a href="/operator-timeline?round=attention-probability-98925">注意力精度</a> ·
  <a href="/operator-timeline?round=grouped-complex-product-98932">旋转的显式计算图</a> ·
  <a href="/operator-timeline?round=grid-issue-98933">空核与最小写回网格微探针</a> ·
  <a href="/operator-timeline?round=grouped-complex-grid-98936">网格成本修正后复测</a> ·
  <a href="/operator-timeline?round=audit-kv-issue-98934">KV 写回事务</a> ·
  <a href="/operator-timeline?round=vllm-expert-routing-98935">逐次专家分配</a> ·
  <a href="/operator-timeline?round=vllm-router-topk-98936">路由 TopK 的计算与写回</a> ·
  <a href="/operator-timeline?round=inference-contracts-98925">六组跨领域盲测</a>
  </details>
</section>

<!-- Evidence and timing -->
<h2 id="sec-summary">一、实际调用、独立契约与设备时间差值</h2>
<div id="summary-tables"></div>

<details style="margin:8px 0;" open>
  <summary style="cursor:pointer;font-weight:700;padding:4px 0;">观察到原生快于预测的契约及其时间差值</summary>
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
<h2 id="sec-sequence">二、按执行顺序查看每步的 Dispatcher 调用</h2>
<div class="toolbar">
  <label>选择录制推理步:
    <select id="step-select" onchange="loadStepSequence()"></select>
  </label>
  <label>过滤类别:
    <select id="seq-cat-filter" onchange="renderSequenceRows()">
      <option value="ALL">全部类别</option><option value="GPU_ONLY">契约有原生设备活动</option>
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
        <th>所属类别</th>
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
      <option value="gpu">服务设备活动契约</option>
      <option value="all">全部已归档契约</option>
    </select>
  </label>
  <label>按类别筛选:
    <select id="con-cat-filter" onchange="conPage=0;renderContracts()">
      <option value="ALL">全部类别</option>
    </select>
  </label>
  <label>排序:
    <select id="con-sort" onchange="conPage=0;renderContracts()">
      <option value="calls_desc">按调用次数从高到低</option>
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
        <th>归类与原因</th>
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
function tagClass(cat) {
  return ({
    strategy_match:'t-cat1', verified_faster:'t-cat2', timing_only:'t-cat3',
    implementation_gap:'t-cat4', prediction_refuted:'t-cat5a', unmodeled:'t-cat5b',
    mixed:'t-cat0', insufficient:'t-cat0'
  })[cat] || '';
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

async function loadRecentMechanisms() {
  const response = await fetch('/api/operator-rounds?journal=1&recent=1');
  const {entries} = await response.json();
  document.getElementById('recent-mechanisms').replaceChildren(...entries.map(entry => {
    const row = document.createElement('li');
    const link = document.createElement('a');
    link.href = entry.report_url || '/operator-timeline?' + new URLSearchParams({round: entry.id});
    link.textContent = entry.title;
    row.append(link);
    return row;
  }));
}

async function init() {
  const res = await fetch('/api/vllm-evidence/summary');
  SUMMARY = await res.json();
  renderSummary();
  for (const id of ['seq-cat-filter','con-cat-filter']) {
    const select = document.getElementById(id);
    for (const [key, label] of Object.entries(SUMMARY.categories)) {
      select.add(new Option(label.short, key));
    }
  }

  const sel = document.getElementById('step-select');
  sel.innerHTML = (SUMMARY.steps || []).map(s =>
    `<option value="${esc(s.step_key)}">[${esc(s.mode)}] Rank ${s.rank} · Step ${s.step} · ${esc(s.phase)} (${s.total_calls} 次算子调用 / ${s.unique_contracts} 种契约)</option>`
  ).join('');
  // Default to Rank 0 Step 1 (3187 calls full forward pass)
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
  const physical = s.physical_counts || {};
  const ops = physical.operator;
  const paired = physical.paired_device_operators;
  const number = n => n == null ? '—' : n.toLocaleString();
  const cell = v => v ? number(v.count) + ' (' + fmtN(v.percent,2) + '%)' : '—';
  document.getElementById('top-meta').innerHTML = `
    <p>C550 双卡 TP=2 · vLLM-MetaX 0.29.0 · Qwen3-VL-30B-A3B-Instruct BF16。
    逐调用设备证据来自 B1、B2、B4 各两个 rank 的代表性窗口。250 题运行仅提供测试场景。</p>
    <p>原生设备活动 <b>${number(physical.device?.total)}</b> 次，独立标记运行的 Dispatcher 调用
    <b>${number(physical.dispatcher?.total)}</b> 次。原生 CPU 算子与可归因的设备区段合计
    <b>${number(ops?.total)}</b> 行，包含父包装器、重复调用和零设备时间视图。
    <a href="/operator-calls">查看原生执行顺序及逐次证据</a></p>`;

  const rows = Object.entries(s.categories).map(([k,meta]) => `
    <tr><td><a onclick="filterContractCategory('${k}')">${esc(meta.short)}</a></td>
    <td>${cell(paired?.categories[k])}</td><td>${cell(ops?.categories[k])}</td><td>${cell(s.gpu_contract_counts[k])}</td>
    <td>${cell(s.contract_counts[k])}</td></tr>`).join('');
  const errors = ops?.refuted_errors || {};
  const timing = s.contract_timing;
  document.getElementById('summary-tables').innerHTML = `
    <table><thead><tr><th>证据结论</th><th>设备耗时大于零且有预测 · ${number(paired?.total)} 次</th><th>全部原生算子记录 · ${number(ops?.total)} 行</th>
    <th>服务设备活动契约 · ${number(s.total_gpu_contracts)} 项</th>
    <th>全部独立契约 · ${number(s.total_captured_contracts_all)} 项</th></tr></thead>
    <tbody>${rows}</tbody></table>
    <p>每一列独立计算占比。一个契约下若有多种调用结论，契约列归入“同一契约有多种调用结论”。每种证据均可在契约详情中定位到具体调用。</p>
    <p>原生调用有 ${number(ops?.paired_times)} 条同口径 P/N 对照。在原生已实现更小时间的
    ${number(errors.count)} 次调用中，|P−N| 中位数 ${fmtN(errors.median_abs_us,3)} µs，最大
    ${fmtN(errors.max_abs_us,3)} µs。按契约参考时间计，${number(timing.count)} 个契约有 P/N 对照，
    观测差值中位数 ${fmtN(timing.median_us,3)} µs，其中含通信对端到达等待。另列可比较设备体：
    ${number(s.body_timing.count)} 个契约，绝对差中位 ${fmtN(s.body_timing.median_us,3)} µs，
    最大 ${fmtN(s.body_timing.max_us,3)} µs。</p>`;
  const failures = s.wrong_by_operator.map(w => `<tr><td>${esc(w.op)}</td><td>${w.contracts}</td>
    <td>${w.count}</td><td>${fmtN(w.median_us,3)}</td><td>${fmtN(w.max_us,3)}</td>
    <td><a onclick="openContractDetail('${esc(w.sample_id)}')">查看契约及调用</a></td></tr>`).join('');
  document.getElementById('wrong-op-box').innerHTML = `<table><thead><tr><th>算子</th>
    <th>存在调用反例的契约数</th><th>有参考时间的契约数</th><th>契约 |P−N| 中位数 (µs)</th>
    <th>契约 |P−N| 最大值 (µs)</th><th>实测证据</th></tr></thead><tbody>${failures}</tbody></table>`;
}

async function loadStepSequence() {
  const key = document.getElementById('step-select').value;
  document.getElementById('seq-status').textContent = '正在加载该步完整调用序列...';
  const res = await fetch('/api/vllm-evidence/sequence?step=' + encodeURIComponent(key));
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
    `当前步仅显示 Dispatcher 的关联证据；P 取自契约，未采集该次设备时间的栏位留空。Rank ${SEQ_DATA.rank} · Step ${SEQ_DATA.step} (${SEQ_DATA.phase}) | 原始总调用: ${SEQ_DATA.total_calls} 个算子 (#0 -> #${SEQ_DATA.total_calls - 1}) | 当前筛选命中: ${total} 个 | 当前显示: ${slice.length} 个`;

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
      <td class="nowrap"><span class="tag ${tagClass(c.category)}">${esc(c.category_short)}</span> ${c.occurrence_link ? `<a href="${esc(c.occurrence_link)}">查看标记轨迹</a>` : ''}</td>
    </tr>
  `).join('');
}

async function loadContracts() {
  const scope = document.getElementById('con-scope').value;
  document.getElementById('con-status').textContent = '正在加载契约列表...';
  const res = await fetch('/api/vllm-evidence/contracts?scope=' + encodeURIComponent(scope));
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
    if (catF !== 'ALL' && r.category !== catF) return false;
    if (q) {
      const hay = `${r.op} ${r.id} ${r.in_summary} ${r.out_summary} ${r.native_symbol} ${r.reason} ${r.dag_summary}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  if (sortMode === 'calls_desc') {
    rows.sort((a, b) => (b.calls - a.calls) || ((b.abs_diff_us ?? -1) - (a.abs_diff_us ?? -1)));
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

  const res = await fetch('/api/vllm-evidence/contract?id=' + encodeURIComponent(cid));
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

  // Build stage-to-latency conversion table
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

  // Build KernelSpec DAG description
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

  // Native kernels table
  const nk = (d.service_actual?.events || []).map(e => {
    const a = e.details || {};
    return {name:e.name, duration_us:e.duration_us, grid:a.grid, block:a.block,
      registers:a.registers_per_thread ?? a['registers per thread'],
      smem:a.shared_memory_bytes ?? a['shared memory']};
  });
  const nkHtml = nk.length ? `
    <table>
      <thead><tr><th>真机 Kineto 内核符号</th><th class="num">单核时长(µs)</th><th>Grid</th><th>Block</th><th class="num">Regs/Thr</th><th class="num">SMEM(B)</th></tr></thead>
      <tbody>${nk.map(k => `<tr><td class="mono wrap-cell">${esc(k.name)}</td><td class="num">${fmtN(k.duration_us, 3)}</td><td class="mono">${esc(JSON.stringify(k.grid))}</td><td class="mono">${esc(JSON.stringify(k.block))}</td><td class="num">${k.registers ?? '-'}</td><td class="num">${k.smem ?? '-'}</td></tr>`).join('')}</tbody>
    </table>
  ` : '<div style="color:#666">无单独关联的 GPU 内核事件（纯视图操作或未单独挂标）。</div>';

  body.innerHTML = `
    <div class="box" style="margin-bottom:8px;">
      <div>
        <span class="tag ${tagClass(sum.category)}">${esc(sum.category_code || '')}</span>
        <b>归类结论与依据</b>: ${esc(sum.reason || '')}
        ${Object.entries(d.occurrences || {}).map(([key,x]) => `<div><a href="/operator-calls?window=${encodeURIComponent(x.window)}&rank=${x.rank}&level=operator&ordinal=${x.ordinal}">${esc(SUMMARY.categories[key].short)} · ${x.count} 次 · 打开 ${esc(x.window)} rank${x.rank} #${x.ordinal}</a></div>`).join('')}
        ${sum.trial_status ? `<div>独立候选试验记录 · ${esc(sum.trial_status)}</div>` : ''}
        ${d.kv_trial ? `<details><summary>已关联 KV 探针对照</summary><pre>${esc(JSON.stringify(d.kv_trial,null,2))}</pre></details>` : ''}
      </div>
      <div class="mono" style="margin-top:4px;">
        预测核体 <b>P = ${fmtN(sum.P_us, 3)} µs</b> |
        参考实测（${esc(sum.reference_scope || "无参考")}） <b>N = ${fmtN(sum.N_us, 3)} µs</b> ${sum.N_raw_us !== sum.N_us ? `(原始含等待 ${fmtN(sum.N_raw_us, 3)} µs)` : ''} |
        独立原生配对 <b>N_standalone = ${fmtN(sum.N_standalone_us, 3)} µs</b> |
        候选实作 <b>C = ${fmtN(sum.C_us, 3)} µs</b> |
        差值 <b>P − N = ${sum.diff_us !== null && sum.diff_us !== undefined ? (sum.diff_us > 0 ? '+' : '') + fmtN(sum.diff_us, 3) + ' µs' : '-'}</b> |
        短窗调用次数 = <b>${(sum.calls || 0).toLocaleString()}</b>
        ${sum.round_link ? ` | <a href="${esc(sum.round_link)}" target="_blank">打开原时间线与硬件计数器对比页 ↗</a>` : ''}
        ${sum.evidence_file ? ` | <a href="/operator-evidence/${esc(sum.evidence_file.replace(/^build\/operator_evidence\//, ''))}" target="_blank">下载原始预测归档 ↗</a>` : ''}
      </div>
    </div>

    <div class="grid2">
      <div>
        <h3>1. 捕获的算子输入输出与 PyTorch 前端源契约</h3>
        <div><b>PyTorch 参考语义源码 (输入给 evaluate_source 的 code):</b></div>
        <pre>${esc(tc.code || '(未建模算子：无转换后的参考源码，见下方原始 Dispatcher 输入输出)')}</pre>
        <div><b>输入输出与精度契约 (inputs / outputs / precision):</b></div>
        <pre>${esc(JSON.stringify({inputs: tc.inputs, outputs: tc.outputs, precision: tc.precision, raw_dispatcher: d.raw_dispatcher_io || undefined}, null, 2))}</pre>
      </div>
      <div>
        <h3>2. 建模入口 KernelSpec · 候选图、轴、阶段与依赖边</h3>
        <p>${esc(d.graph_source || '')}
          ${d.kernel_spec ? ` · <a href="/?kernel_contract=${encodeURIComponent(cid)}">在工作台打开这份 KernelSpec</a>` : ''}</p>${ksHtml}
        ${ks ? `<details><summary>展开完整 KernelSpec</summary><pre>${esc(JSON.stringify(ks,null,2))}</pre></details>` : ''}
        ${(d.schedule_revisions || []).map(r => `<p><a href="/operator-timeline?${new URLSearchParams({round:r.round,case:r.case_id})}">${esc(r.round)}</a>
          · ${esc(r.scope || '同源码、输入输出及精度的独立复核')}，预测 ${fmtN(r.P_us,3)} µs，原生 ${fmtN(r.N_us,3)} µs，
          ${r.C_us == null ? '所选策略尚无实作计时' : '所选实作 ' + fmtN(r.C_us,3) + ' µs'}
          · <a href="/?${new URLSearchParams({spec_round:r.round,spec_case:r.case_id})}">打开本轮显式 KernelSpec</a></p>`).join('')}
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

loadRecentMechanisms();
init();
</script>
</body>
</html>
"""
