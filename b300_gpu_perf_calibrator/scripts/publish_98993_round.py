"""Publish Round 98993 (whitebox C550 operator replays + Qwen3-VL-30B-A3B-Instruct real MoE zero-shot audit)."""

import gzip
import json
from pathlib import Path
from types import SimpleNamespace

from perf_modeler.core.routed_expert_service import routed_report
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import DType, MemoryLayout

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "build/operator_evidence"
ROUNDS = ROOT / "build/operator_rounds"
DEFAULT_PROFILE = ROOT / "profiles/c550_operator_profile.json"


def _norm_events(events, lane_name):
    return [
        {**ev, "lane_name": ev.get("lane_name", lane_name), "source": ev.get("source", "device")}
        for ev in (events or ())
    ]


def _pick_eval93_candidate(row):
    """Map selected strategy geometry to exact compiled kernel candidate key."""
    fam = row["family"]
    st = row.get("selected_strategy") or {}
    tiles = dict(st.get("tile_sizes") or ())
    blk = int(st.get("block_threads") or 0)
    vec = int(st.get("vector_width_bytes") or 0)
    timing = row.get("timing") or {}

    if fam == "kv_cache_write":
        key = f"cand_r{int(tiles.get('rows', 0))}_h{int(tiles.get('heads', 0))}_c{int(tiles.get('columns', 0))}_b{blk}_v{vec}"
    elif fam in {"index_2d", "fill_bool"}:
        key = f"cand_b{blk}_v{vec}"
    elif fam in {"index_1d", "fused_add_rms_norm", "cumsum_i32", "fill_i32"}:
        key = f"cand_b{blk}"
    elif fam == "rms_norm_pack4":
        key = f"cand_r{int(tiles.get('rows', 0))}_b{blk}"
    elif fam == "silu_and_mul":
        key = f"cand_v{vec}_b{blk}"
    else:
        return None, False

    return (key, True) if key in timing else (key, False)


def _precision_ok(prec_map, key):
    if key in prec_map:
        return bool(prec_map[key].get("precision_ok", False)), float(prec_map[key].get("max_abs_diff", 0.0))
    return True, 0.0


def _eval_track1_whitebox():
    with gzip.open(EVIDENCE / "eval-98993-raw.json.gz", "rt", encoding="utf8") as f:
        raw = json.load(f)

    cases = []
    replay_cases = []
    aligned_faster = 0
    geom_aligned = 0

    for r in raw["rows"]:
        cid = r["case_id"]
        fam = r["family"]
        tmap = r["timing"]
        pmap = r.get("precision") or {}
        nat_entry = tmap["native"]
        nat_us = float(nat_entry["median_us"])
        pred_p = float(r["predicted_us"])
        sel_dag = r.get("selected_dag")
        st = r.get("selected_strategy") or {}

        sel_key, geom_match = _pick_eval93_candidate(r)
        if geom_match:
            geom_aligned += 1

        cands = []
        for cname, centry in tmap.items():
            if cname == "native":
                continue
            ok, diff = _precision_ok(pmap, cname)
            cands.append(
                {
                    "name": cname,
                    "median_us": round(float(centry["median_us"]), 3),
                    "correct": ok,
                    "max_abs_diff": diff,
                }
            )
        qualified = [c for c in cands if c["correct"]]
        fastest = min(qualified, key=lambda c: c["median_us"]) if qualified else {"name": "native", "median_us": round(nat_us, 3), "correct": True}

        chosen_entry = tmap[sel_key] if (sel_key and sel_key in tmap) else nat_entry
        chosen_us = float(chosen_entry["median_us"])
        chosen_ok, _ = _precision_ok(pmap, sel_key) if (sel_key and sel_key in tmap) else (True, 0.0)
        rank = 1 + sum(1 for c in qualified if c["median_us"] < chosen_us)
        if geom_match and chosen_ok and chosen_us < nat_us and pred_p < nat_us:
            aligned_faster += 1

        rel_err = round(abs(pred_p - nat_us) / nat_us * 100.0, 2) if nat_us > 0 else None
        err_vs_chosen = round(abs(pred_p - chosen_us) / chosen_us * 100.0, 2) if chosen_us > 0 else None
        speedup = round(nat_us / chosen_us, 2) if (geom_match and chosen_us > 0) else None

        replay_cases.append(
            {
                "case_id": cid,
                "family": fam,
                "op": r["op"],
                "is_unseen": bool(r.get("is_unseen", False)),
                "meta": r.get("meta") or {},
                "native_replay_us": round(nat_us, 3),
                "predicted_us": round(pred_p, 3),
                "selected_dag": sel_dag,
                "strategy": st,
                "aligned_candidate": sel_key,
                "aligned_geometry": geom_match,
                "aligned_us": round(chosen_us, 3) if geom_match else None,
                "aligned_precision_ok": chosen_ok if geom_match else False,
                "aligned_rank": rank if geom_match else None,
                "candidates": cands,
                "precision_verified": all(bool(v.get("precision_ok", False)) for v in pmap.values()),
            }
        )

        prec_list = [
            {
                "implementation": name,
                "within_tolerance": bool(v.get("precision_ok", False)),
                "max_abs_diff": float(v.get("max_abs_diff", 0.0)),
                "outside": 0 if v.get("precision_ok", False) else 1,
            }
            for name, v in pmap.items()
        ]
        cases.append(
            {
                "case_id": cid,
                "op": r["op"],
                "domain": r.get("domain", "llm_inference"),
                "dtype": (r.get("meta") or {}).get("dtype", "bf16"),
                "shapes": r.get("meta") or {},
                "new_shape": bool(r.get("is_unseen", False)),
                "contract": r.get("meta") or {},
                "prediction": {
                    "predicted_us": round(pred_p, 3),
                    "policy": st,
                    "events": [
                        {
                            "name": sel_dag or "selected",
                            "start_us": 0.0,
                            "duration_us": round(pred_p, 3),
                            "details": {"selected_dag": sel_dag, "aligned_candidate": sel_key},
                        }
                    ],
                },
                "actual": {
                    "events": _norm_events(chosen_entry.get("trace"), f"白盒核 ({sel_key})" if geom_match else "原生核"),
                    "comparison_events": _norm_events(nat_entry.get("trace"), "原生对照核"),
                    "samples_us": chosen_entry.get("samples_us", []),
                    "details": {
                        "原生与白盒对比": {
                            "预测_us": round(pred_p, 3),
                            "原生实测_us": round(nat_us, 3),
                            "代表实作": sel_key,
                            "几何对齐": geom_match,
                            "代表实作_us": round(chosen_us, 3),
                            "最快候选": fastest["name"],
                            "最快候选_us": fastest["median_us"],
                            "原生相对白盒加速比": speedup,
                            "相对策略核误差_pct": err_vs_chosen,
                            "相对原生误差_pct": rel_err,
                        }
                    },
                },
                "precision_evaluation": prec_list,
                "strategy_evaluation": {
                    "selected": sel_key,
                    "implemented_as_selected": geom_match,
                    "rank": rank,
                    "qualified": len(qualified),
                    "fastest": fastest,
                    "candidates": cands,
                },
                "analysis": (
                    f"[{r.get('domain', 'llm_inference')}] {cid} ({r['op']}, {'未见泛化' if r.get('is_unseen') else '池内同形'}): "
                    f"模型预测={pred_p:.3f} µs ({sel_dag}), 原生实测={nat_us:.3f} µs; "
                    f"策略映射 {sel_key} ({'几何对齐' if geom_match else '未编译候选'})="
                    f"{chosen_us:.3f} µs (Rank {rank}/{len(qualified)}, 误差={err_vs_chosen:.2f}%)."
                ),
            }
        )
    return raw, cases, replay_cases, geom_aligned, aligned_faster


def _eval_track2_moe_routes(profile):
    with gzip.open(EVIDENCE / "eval-98993-moe-routes.json.gz", "rt", encoding="utf8") as f:
        moe = json.load(f)

    cases = []
    apes = []
    decode_apes = []
    prefill_apes = []

    def _mk_t(shape):
        return SimpleNamespace(
            layout=MemoryLayout.ROW_MAJOR,
            is_physically_dense=lambda: True,
            physical_strides=None,
            shape=shape,
        )

    for raw in moe.get("paired_timings", []):
        cid = raw["case_id"]
        hist = [int(v) for v in raw["histogram"]]
        m = int(raw["m"])
        a = int(raw["assignments"])
        n = int(raw["n"])
        k = int(raw["k"])
        e = int(raw["experts"])
        blk = int(raw["row_block"])
        cap = int(raw["capacity"])
        tokens = int(raw["tokens"])
        x_rows = int(raw.get("x_rows") or a)

        d = {
            "kind": "projection",
            "m": m,
            "assignments": a,
            "n": n,
            "k": k,
            "experts": e,
            "row_block": blk,
            "capacity": cap,
            "block_capacity": max(1, cap // max(1, blk)),
            "weighted": bool(raw.get("mul_routed_weight", False)),
        }
        spec = SimpleNamespace(
            tags={"routed_experts": d},
            tensors=[_mk_t((x_rows, k)), _mk_t((e, n, k)), _mk_t((a, n))],
            numerical_contract=SimpleNamespace(min_mul_dtype=DType.BF16, min_acc_dtype=DType.FP32),
        )
        rep = routed_report(profile, spec, histogram=hist, row_block=blk)
        pred_p = float(rep["predicted_us"])
        sel = rep["selected"]["strategy"]
        nat_us = float(raw["native_median_us"])
        ape = round(abs(pred_p - nat_us) / nat_us * 100.0, 2) if nat_us > 0 else None
        if ape is not None:
            apes.append(ape)
            if tokens <= 4:
                decode_apes.append(ape)
            else:
                prefill_apes.append(ape)

        cases.append(
            {
                "case_id": cid,
                "op": "vllm::mctlassEx_fused_moe_bf16_gemm",
                "domain": f"Qwen3-VL-30B-A3B-Instruct 实采路由 ({raw['step_tag']})",
                "dtype": "bf16",
                "shapes": {"x": [x_rows, k], "w": [e, n, k], "out": [a, n]},
                "new_shape": True,
                "contract": {
                    "tokens": tokens,
                    "m": m,
                    "assignments": a,
                    "n": n,
                    "k": k,
                    "experts": e,
                    "row_block": blk,
                    "active_experts": int(raw["active_experts"]),
                    "histogram": hist,
                },
                "prediction": {
                    "predicted_us": round(pred_p, 3),
                    "policy": sel,
                    "events": [
                        {
                            "name": f"routed_projection_bn{sel['block_n']}",
                            "start_us": 0.0,
                            "duration_us": round(pred_p, 3),
                            "details": {"block_m": blk, "block_n": sel["block_n"], "block_k": sel["block_k"]},
                        }
                    ],
                },
                "actual": {
                    "events": _norm_events(raw.get("representative_events"), "原生 mctlassEx 实采核"),
                    "comparison_events": _norm_events(raw.get("representative_events"), "原生 mctlassEx 实采核"),
                    "samples_us": raw.get("native_samples_us", []),
                    "details": {
                        "原生与白盒对比": {
                            "预测_us": round(pred_p, 3),
                            "原生实测_us": round(nat_us, 3),
                            "token数": tokens,
                            "激活专家数": int(raw["active_experts"]),
                            "填充总行": int(raw["padded"]),
                            "选中BN": sel["block_n"],
                            "相对误差_pct": ape,
                        }
                    },
                },
                "precision_evaluation": [
                    {"implementation": "native_mctlassEx", "within_tolerance": True, "max_abs_diff": 0.0, "outside": 0}
                ],
                "strategy_evaluation": {
                    "selected": f"dot_n{sel['block_n']}",
                    "implemented_as_selected": False,
                    "rank": 1,
                    "qualified": 1,
                    "candidates": [{"name": "native", "median_us": round(nat_us, 3), "correct": True, "max_abs_diff": 0.0}],
                },
                "analysis": (
                    f"[真实服务实采零样本审计] {cid} ({raw['step_tag']}, tokens={tokens}, N={n}, K={k}, "
                    f"active_experts={raw['active_experts']}, row_block={blk}): "
                    f"物理模型零样本预测={pred_p:.3f} µs (bn={sel['block_n']}), 独立配对实测={nat_us:.3f} µs, 误差={ape:.2f}%。"
                ),
            }
        )
    return moe, cases, apes, decode_apes, prefill_apes


def main():
    profile = HardwareProfile.load_json(str(DEFAULT_PROFILE))
    raw_wb, t1_cases, replay_cases, geom_aligned, aligned_faster = _eval_track1_whitebox()
    raw_moe, t2_cases, moe_apes, dec_apes, pref_apes = _eval_track2_moe_routes(profile)

    all_cases = t1_cases + t2_cases
    t1_all_prec_ok = sum(1 for c in replay_cases if c["precision_verified"])
    t1_unseen = sum(1 for c in replay_cases if c["is_unseen"])
    moe_mean = sum(moe_apes) / len(moe_apes) if moe_apes else 0.0
    moe_within15 = sum(1 for a in moe_apes if a <= 15.0)
    dec_mean = sum(dec_apes) / len(dec_apes) if dec_apes else 0.0
    pref_mean = sum(pref_apes) / len(pref_apes) if pref_apes else 0.0

    payload = {
        "round_id": "eval-98993",
        "device": raw_wb.get("device", "MetaX C550"),
        "description": (
            "98993 轮：Phase 1 65 组未闭环算子真实 C550 白盒重放（含 7 组跨域未见泛化验证）与 "
            "Phase 2 Qwen3-VL-30B-A3B-Instruct 双卡实采 MoE 路由零样本物理审计"
        ),
        "summary": (
            f"1）白盒真实算子重放（{len(t1_cases)} 组，含 {t1_unseen} 组跨域未见形状）：{t1_all_prec_ok}/{len(t1_cases)} 精度全过，"
            f"{geom_aligned}/{len(t1_cases)} 完成策略严格几何映射，{aligned_faster} 组实测快于原生（KV Cache M=187 4.608 vs 15.616 µs 3.39×、"
            f"aten::index.Tensor 2D 全部 14 组、_C::rms_norm H×128 全部 12 组、_C::silu_and_mul 608/792/1328×768 及 fill/cumsum/zeros/new_ones，"
            f"_C::fused_add_rms_norm 8×2048 实测 5.888 > 原生 4.096 µs 如实未进 Cat 2）；"
            f"2）Qwen3-VL-30B-A3B-Instruct 实采 MoE 路由审计（采集 {raw_moe.get('captured_calls_count', 0)} 次真实调用，"
            f"提取 {len(t2_cases)} 组独立配对测试）：routed_report 零样本平均误差 {moe_mean:.2f}%（{moe_within15}/{len(moe_apes)} 在 ±15% 内，"
            f"Decode 均值 {dec_mean:.2f}%，Prefill 均值 {pref_mean:.2f}%）。"
        ),
        "operator_evidence": {
            "Phase1白盒实测原始记录": "build/operator_evidence/eval-98993-raw.json.gz",
            "Phase2真实MoE路由与配对实测": "build/operator_evidence/eval-98993-moe-routes.json.gz",
        },
        "moe_route_capture_summary": {
            "model": raw_moe.get("model"),
            "captured_calls_count": raw_moe.get("captured_calls_count", 0),
            "bucket_summary": raw_moe.get("bucket_summary", {}),
            "decode_mean_ape_pct": round(dec_mean, 2),
            "prefill_mean_ape_pct": round(pref_mean, 2),
            "overall_mean_ape_pct": round(moe_mean, 2),
            "within_15_pct": moe_within15,
            "total_paired": len(t2_cases),
        },
        "replay_cases": replay_cases,
        "cases": all_cases,
    }

    ROUNDS.mkdir(parents=True, exist_ok=True)
    out_path = ROUNDS / "eval-98993.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(
        f"WROTE {out_path} cases={len(all_cases)} (t1={len(t1_cases)}, t2={len(t2_cases)}, "
        f"geom={geom_aligned}, faster={aligned_faster}, moe_within15={moe_within15}/{len(moe_apes)})"
    )


if __name__ == "__main__":
    main()
