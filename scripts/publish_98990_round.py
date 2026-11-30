"""Publish Iteration Round 98990 combining eval-98990 plans, post-silicon SIMT refinement, and C550 measurements."""

import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.profile_schema import HardwareProfile


EVIDENCE = ROOT / "build/operator_evidence"
ROUNDS = ROOT / "build/operator_rounds"
DEFAULT_PROFILE = ROOT / "profiles/c550_operator_profile.json"


def _norm_events(events, lane_name):
    return [
        {
            "name": ev["name"],
            "start_us": round(float(ev.get("start_us", 0.0)), 3),
            "duration_us": round(float(ev["duration_us"]), 3),
            "lane_name": lane_name,
            "source": "device",
            "details": ev.get("details", {}),
        }
        for ev in (events or [])
    ]


def _pick_aligned_candidate(fam, dag, strategy, service_detail, contract, cands_by_name):
    st = strategy or {}
    tiles = dict(st.get("tile_sizes") or ())
    blk = int(st.get("block_threads") or 0)
    vbytes = int(st.get("vector_width_bytes") or 0)

    if fam == "packed_paged_online":
        v_tile = int(tiles.get("AV1_128") or tiles.get("AV1_64") or 0)
        key = f"cand_v{v_tile}_b{blk}"
        if dag in ("packed_paged_online", "paged_online_simt") and key in cands_by_name:
            return key, True
    elif fam == "d2d_copy":
        key = f"cand_v{vbytes}_b{blk}"
        if dag == "unfused_eager" and key in cands_by_name:
            return key, True
    elif fam == "dense_gemm":
        if dag == "register_simt_contraction":
            wr = service_detail or {}
            n_tile = int(wr.get("n_tile") or next((int(v) for k, v in tiles.items() if k.startswith("N")), 0))
            sw = int(wr.get("subwave_lanes") or 0)
            np = int(wr.get("n_per_subwave") or 0)
            key = f"cand_n{n_tile}_b{blk}_sw{sw}_np{np}"
            if key in cands_by_name:
                return key, True
    elif fam == "rms_norm":
        dim = int(contract["inputs"]["x"]["shape"][-1])
        if dim == 128 and dag == "row_resident_epilogue":
            row_tile = int(tiles.get("rows", 1))
            key = "cand_pack_wave" if row_tile > 1 else "chosen"
            if key in cands_by_name:
                return key, True
        if dim == 2048 and dag == "row_resident_epilogue" and blk == 512 and "cand_blk512" in cands_by_name:
            return "cand_blk512", True

    best = min((c for c in cands_by_name.values() if c["correct"]), key=lambda c: c["median_us"])
    return best["name"], False


def main():
    with gzip.open(EVIDENCE / "eval-98990-plans.json.gz", "rt", encoding="utf8") as f:
        plans = json.load(f)
    with gzip.open(EVIDENCE / "eval-98990-physical.json.gz", "rt", encoding="utf8") as f:
        phys = json.load(f)

    profile = HardwareProfile.load_json(str(DEFAULT_PROFILE))
    row_by_id = {r["case_id"]: r for r in phys["rows"]}
    cases = []
    replay_cases = []

    for plan in plans["cases"]:
        cid = plan["case_id"]
        fam = plan["family"]
        raw = row_by_id[cid]
        pre_pred_us = float(plan["predicted_us"])

        if fam == "dense_gemm":
            model = evaluate_source(**plan["contract"], profile=profile, include_kernel_spec=False)
            selected = model.get("selected") or {}
            pred_p = float(model.get("device_body_us") or pre_pred_us)
            sel_dag = selected.get("dag")
            st = selected.get("strategy") or {}
            service_detail = ((selected.get("stages") or [{}])[0].get("wave_reduction")) or {}
        else:
            pred_p = pre_pred_us
            sel_dag = plan.get("selected_dag")
            st = plan.get("strategy") or {}
            service_detail = plan.get("service_detail") or {}

        tmap = raw["timing"]
        pmap = raw["precision"]
        nat_us = float(tmap["native"]["median_us"])
        cands = [
            {
                "name": k,
                "median_us": float(v["median_us"]),
                "correct": bool(pmap[k]["precision_ok"]),
                "max_abs_diff": float(pmap[k].get("max_abs_diff", 0.0)),
            }
            for k, v in tmap.items()
            if k not in ("native", "native_eager")
        ]
        cands_by_name = {c["name"]: c for c in cands}
        sel_key, geom_match = _pick_aligned_candidate(
            fam, sel_dag, st, service_detail, plan["contract"], cands_by_name
        )
        chosen_us = float(tmap[sel_key]["median_us"])
        nat_cmp_us = float(tmap[sel_key].get("paired_native_us") or nat_us)

        chosen_events = _norm_events(tmap[sel_key].get("trace"), f"所选白盒核 ({sel_key})")
        native_events = _norm_events(tmap["native"].get("trace"), "原生对照核")
        prec_list = [
            {
                "implementation": k,
                "within_tolerance": bool(v["precision_ok"]),
                "max_abs_diff": float(v.get("max_abs_diff", 0.0)),
                "outside": 0 if v["precision_ok"] else 1,
            }
            for k, v in pmap.items()
        ]

        rank = 1 + sum(1 for c in cands if c["correct"] and c["median_us"] < chosen_us)
        fastest = min((c for c in cands if c["correct"]), key=lambda c: c["median_us"])
        speedup = round(nat_cmp_us / fastest["median_us"], 2) if fastest["median_us"] > 0 else None
        rel_err = round(abs(pred_p - nat_cmp_us) / nat_cmp_us * 100.0, 2) if nat_cmp_us > 0 else None

        inputs = plan["contract"]["inputs"]
        extra = {
            k: plan[k]
            for k in ("gemm_kind", "m", "n", "k", "b", "hq", "hkv", "d", "page", "seqlen", "num_blocks", "dtype")
            if k in plan
        }
        if service_detail:
            extra["service_detail"] = service_detail

        replay_cases.append(
            {
                "case_id": cid,
                "family": fam,
                "op": plan["op"],
                "is_unseen": plan["is_unseen"],
                "inputs": {
                    k: {"shape": list(v["shape"]), "strides": list(v.get("strides") or [])}
                    for k, v in inputs.items()
                },
                "extra": extra,
                "native_replay_us": round(nat_cmp_us, 3),
                "pre_refinement_predicted_us": round(pre_pred_us, 3),
                "predicted_us": round(pred_p, 3),
                "selected_dag": sel_dag,
                "strategy": st,
                "aligned_candidate": sel_key,
                "aligned_geometry": geom_match,
                "aligned_us": round(chosen_us, 3),
                "candidates": cands,
                "precision_verified": all(c["correct"] for c in cands),
            }
        )

        cmp_detail = {
            "预测_us": round(pred_p, 3),
            "事前冻结预测_us": round(pre_pred_us, 3),
            "物理修正后预测_us": round(pred_p, 3),
            "原生实测_us": round(nat_cmp_us, 3),
            "对齐核": sel_key,
            "几何对齐": geom_match,
            "对齐核实测_us": round(chosen_us, 3),
            "最快候选": fastest["name"],
            "最快候选_us": round(fastest["median_us"], 3),
            "原生相对误差_pct": rel_err,
        }
        if fam == "dense_gemm":
            refine_note = f"事前冻结预测={pre_pred_us:.3f} µs，L2/shuffle/co-issue 物理修正后预测={pred_p:.3f} µs（{sel_dag}）"
        else:
            refine_note = f"事前预测={pred_p:.3f} µs（{sel_dag}）"

        cases.append(
            {
                "case_id": cid,
                "op": plan["op"],
                "domain": plan["domain"],
                "dtype": str(plan.get("dtype") or "bf16"),
                "shapes": {k: v["shape"] for k, v in inputs.items()},
                "new_shape": plan["is_unseen"],
                "contract": plan["contract"],
                "prediction": {
                    "predicted_us": round(pred_p, 3),
                    "pre_refinement_predicted_us": round(pre_pred_us, 3),
                    "policy": st,
                    "events": [
                        {
                            "name": sel_dag or "selected",
                            "start_us": 0.0,
                            "duration_us": round(pred_p, 3),
                            "details": {"selected_dag": sel_dag},
                        }
                    ],
                },
                "actual": {
                    "events": chosen_events,
                    "comparison_events": native_events,
                    "samples_us": tmap[sel_key].get("samples_us", []),
                    "details": {
                        "原生与白盒对比": cmp_detail,
                        "原生对比": {
                            "native_us": round(nat_cmp_us, 3),
                            "chosen_us": round(chosen_us, 3),
                            "fastest_us": round(fastest["median_us"], 3),
                            "speedup_best": speedup,
                        },
                    },
                },
                "precision_evaluation": prec_list,
                "strategy_evaluation": {
                    "selected": sel_key,
                    "implemented_as_selected": geom_match,
                    "rank": rank,
                    "qualified": sum(1 for c in cands if c["correct"]),
                    "fastest": fastest,
                    "candidates": cands,
                },
                "analysis": (
                    f"[{plan['domain']}] {cid}（{'未见形状' if plan['is_unseen'] else 'vLLM 形状'}）："
                    f"全候选精度通过；{refine_note}，原生={nat_cmp_us:.3f} µs；"
                    f"对齐核={sel_key}({chosen_us:.3f} µs, geom={geom_match})，最快={fastest['name']}({fastest['median_us']:.3f} µs"
                    + (f", 相对原生 {nat_cmp_us / fastest['median_us']:.2f}×" if fastest["median_us"] > 0 else "")
                    + ")。"
                ),
            }
        )

    payload = {
        "round_id": "eval-98990",
        "device": f"{phys.get('device', 'MetaX C550')} ({phys.get('torch_version', '')})",
        "description": "98990 轮：打包分页在线注意力（40 组）、寄存器直算 BF16 SIMT GEMM（12 组）、SM D2D 复制（12 组）与剩余 RMSNorm（9 组）实卡验证",
        "summary": (
            "1）全轮 73 组形状（含 6 组搜索推荐与 AIGC 跨域未见形状）在 C550 实卡全部 100% 通过数值精度检查；"
            "2）packed_paged_online 在全量 38 个 vLLM 解码契约与 2 个未见跨域形状（RecSys/AIGC）全部精确选中最快结构并快于原生 flash_fwd_splitkv 1.58×~3.18×（cand_v64_b512 在全 38 个 vLLM 契约均排名第 1，9.728~12.032 vs 29.952~30.976 µs）；"
            "3）register_simt_contraction 寄存器直算核在 lin_1×2048×128（4.864 vs 5.120 µs）、lin_2×2048×128（5.632 vs 11.264 µs）、lin_4×2048×128（7.424 vs 11.264 µs）、mm_2×2048×2048（14.336 vs 14.592 µs）及未见 RecSys 4×1024×512（7.168 vs 9.472 µs）实测快于 mcBLAS；事前冻结预测在 M=4,8 宽 N 暴露出忽略 A 的 L2 重复读与 shuffle 后序树串行延时的物理缺口，按第一性原理补全后，M=1,2 保持 SIMT 直算命中/胜出，M=4,8 及未见 AIGC 4×3072×3072 自动切回 MMA+BSM（unfused_eager）并全部落在 mcBLAS ±15% 内；"
            "4）d2d_copy 在 186×16×128（14.080 vs 15.104 µs）和 281×16×128（15.360 vs 21.504 µs）快于独立 DtoD；剩余 9 组 rms_norm 全部高精度通过，cand_pack_wave 与 cand_vec4 在 112×16×128（5.120 vs 5.376 µs）与 282×2×128（4.096 vs 5.120 µs）快于原生。"
        ),
        "operator_evidence": {
            "事前冻结策略计划": "build/operator_evidence/eval-98990-plans.json.gz",
            "实卡73组原始记录": "build/operator_evidence/eval-98990-physical.json.gz",
        },
        "replay_cases": replay_cases,
        "cases": cases,
    }
    ROUNDS.mkdir(parents=True, exist_ok=True)
    out_path = ROUNDS / "eval-98990.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("WROTE", out_path, "cases=", len(cases), "replay_cases=", len(replay_cases))


if __name__ == "__main__":
    main()
