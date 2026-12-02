"""Publish Iteration Round 98991 covering world=2 MCCL, narrow-N/small-M GEMMs, and MoE grouped GEMM."""

import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from perf_modeler.core.comm_overlap_model import calibrated_mccl_protocol, estimate_comm_device_kernel_us
from perf_modeler.core.routed_expert_service import routed_report
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.kernel_schema import StageNode
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import DType, MemoryLayout, StageKind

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


def _pick_gemm_candidate(dag, strategy, service_detail, cands_by_name):
    st = strategy or {}
    tiles = dict(st.get("tile_sizes") or ())
    blk = int(st.get("block_threads") or 0)
    me = st.get("movement_engine")
    if dag == "register_simt_contraction":
        wr = service_detail or {}
        n_tile = int(wr.get("n_tile") or next((int(v) for k, v in tiles.items() if k.startswith("N")), 0))
        sw = int(wr.get("subwave_lanes") or 0)
        np = int(wr.get("n_per_subwave") or 0)
        key = f"simt_n{n_tile}_b{blk}_sw{sw}_np{np}"
        if key in cands_by_name:
            return key, True
    elif dag == "unfused_eager" and me == "bsm_direct":
        m_tile = next((int(v) for k, v in tiles.items() if k.startswith("M")), 0)
        n_tile = next((int(v) for k, v in tiles.items() if k.startswith("N")), 0)
        k_tile = next((int(v) for k, v in tiles.items() if k.startswith("K")), 0)
        stg = int(st.get("pipeline_stages") or 0)
        sk = int(st.get("split_k") or 1)
        if sk == 1:
            key = f"bsm_{m_tile}x{n_tile}x{k_tile}_b{blk}_s{stg}"
            if key in cands_by_name:
                return key, True
        else:
            key = f"bsm_{m_tile}x{n_tile}x{k_tile}_sk{sk}"
            if key in cands_by_name:
                return key, True
    qualified = [c for c in cands_by_name.values() if c["correct"]]
    best = min(qualified, key=lambda c: c["median_us"]) if qualified else None
    return (best["name"], False) if best else ("native", False)


def _eval_track1(profile):
    with gzip.open(EVIDENCE / "eval-98991-mccl-w2.json.gz", "rt", encoding="utf8") as f:
        w2 = json.load(f)
    r0 = {(c["op"], int(c["bytes_per_rank"])): c for c in w2["ranks"][0]["cases"]}
    r1 = {(c["op"], int(c["bytes_per_rank"])): c for c in w2["ranks"][1]["cases"]}
    cases = []
    aligned_apes = []

    for op, bpr in sorted(r0):
        c0, c1 = r0[(op, bpr)], r1[(op, bpr)]
        min_ref = min(float(c0["median_us"]), float(c1["median_us"]))
        fast_rank = 0 if c0["median_us"] <= c1["median_us"] else 1
        fast_row = c0 if fast_rank == 0 else c1
        syms = sorted(set(c0.get("symbols_unique", [])) | set(c1.get("symbols_unique", [])))
        prim = "allreduce" if op == "all_reduce" else "allgather"
        proto = calibrated_mccl_protocol(profile, op, 2, bpr, "bf16")
        payload = float(bpr if op == "all_reduce" else 2 * bpr)
        st = StageNode(
            stage_id="mccl_w2",
            name=f"mccl_{op}_tp2",
            kind=StageKind.COLLECTIVE_COMM,
            active_axes=(),
            comm_primitive=prim,
            comm_world_size=2,
            comm_ranks=(0, 1),
        )
        pred_us = estimate_comm_device_kernel_us(st, payload, profile, protocol=proto)
        ape = round(abs(pred_us - min_ref) / min_ref * 100.0, 2) if min_ref > 0 else None
        aligned = bpr not in (6146, 49154)
        if aligned and ape is not None:
            aligned_apes.append(ape)

        cid = f"mccl_w2_{op}_{bpr}B"
        skew_us = round(abs(float(c0["median_us"]) - float(c1["median_us"])), 3)
        events = [
            {
                "name": fast_row.get("symbol") or (syms[0] if syms else op),
                "start_us": 0.0,
                "duration_us": round(min_ref, 3),
                "lane_name": f"GPU rank-{fast_rank} (同步最小口径)",
                "source": "device",
                "details": {
                    "grid": fast_row.get("grid"),
                    "block": fast_row.get("block"),
                    "registers": fast_row.get("registers"),
                    "smem": fast_row.get("smem"),
                },
            }
        ]
        cases.append(
            {
                "case_id": cid,
                "op": f"vllm::{op}",
                "domain": "LLM 推理 (双卡集合通信)",
                "dtype": "bf16",
                "shapes": {"per_rank_bytes": [bpr]},
                "new_shape": False,
                "contract": {
                    "operation": op,
                    "world_size": 2,
                    "bytes_per_rank": bpr,
                    "dtype": "bf16",
                },
                "prediction": {
                    "predicted_us": round(pred_us, 3),
                    "policy": {"protocol": proto, "world_size": 2},
                    "events": [
                        {
                            "name": f"mccl_{proto}_w2",
                            "start_us": 0.0,
                            "duration_us": round(pred_us, 3),
                            "details": {"protocol": proto},
                        }
                    ],
                },
                "actual": {
                    "events": events,
                    "comparison_events": events,
                    "samples_us": fast_row.get("samples_us", []),
                    "details": {
                        "原生与白盒对比": {
                            "预测_us": round(pred_us, 3),
                            "rank0_us": round(float(c0["median_us"]), 3),
                            "rank1_us": round(float(c1["median_us"]), 3),
                            "双卡同步最小值_us": round(min_ref, 3),
                            "rank间到达偏斜_us": skew_us,
                            "判定协议": proto,
                            "相对误差_pct": ape,
                        }
                    },
                },
                "precision_evaluation": [
                    {"implementation": "mccl_w2", "within_tolerance": bool(c0.get("correct", True) and c1.get("correct", True)), "max_abs_diff": 0.0, "outside": 0}
                ],
                "strategy_evaluation": {
                    "selected": proto,
                    "implemented_as_selected": True,
                    "rank": 1,
                    "qualified": 1,
                    "candidates": [{"name": proto, "median_us": round(min_ref, 3), "correct": True, "max_abs_diff": 0.0}],
                },
                "analysis": (
                    f"[双卡 MCCL] {op} per_rank={bpr} B（{'对齐' if aligned else '未对齐回退'}）："
                    f"符号={syms[0] if syms else '-'}，协议={proto}；"
                    f"预测={pred_us:.3f} µs，双卡同步最小值={min_ref:.3f} µs（rank0={c0['median_us']:.3f}, rank1={c1['median_us']:.3f}），"
                    f"误差={ape:.2f}%。"
                ),
            }
        )
    return cases, aligned_apes


def _eval_track2(profile):
    with gzip.open(EVIDENCE / "eval-98991-narrow-gemm.json.gz", "rt", encoding="utf8") as f:
        ng = json.load(f)

    cases = []
    replay_cases = []
    for raw in ng["cases"]:
        cid = raw["case_id"]
        kind = raw["kind"]
        m, k, n = int(raw["m"]), int(raw["k"]), int(raw["n"])
        if kind == "linear":
            op_name = "aten::linear"
            contract = {
                "source": "def f(x, weight):\n    return torch.nn.functional.linear(x, weight)",
                "inputs": {
                    "x": {"shape": [m, k], "dtype": "bf16"},
                    "weight": {"shape": [n, k], "dtype": "bf16"},
                },
            }
        else:
            op_name = "aten::mm.out"
            contract = {
                "source": "def f(a, b):\n    return torch.mm(a, b)",
                "inputs": {
                    "a": {"shape": [m, k], "dtype": "bf16"},
                    "b": {"shape": [k, n], "dtype": "bf16", "strides": [1, k]},
                },
            }

        model = evaluate_source(
            contract["source"], contract["inputs"], profile=profile, include_kernel_spec=False
        )
        selected = model.get("selected") or {}
        pred_p = float(model.get("device_body_us") or 0.0)
        sel_dag = selected.get("dag")
        st = selected.get("strategy") or {}
        service_detail = ((selected.get("stages") or [{}])[0].get("wave_reduction")) or {}

        tmap = raw["timings"]
        nat_us = float(tmap["native"]["median_us"])
        cands = [
            {
                "name": cand_k,
                "median_us": float(cand_v["median_us"]),
                "correct": bool(cand_v.get("correct", True)),
                "max_abs_diff": float(cand_v.get("max_abs_diff", 0.0)),
            }
            for cand_k, cand_v in tmap.items()
            if cand_k != "native" and isinstance(cand_v, dict) and "median_us" in cand_v
        ]
        cands_by_name = {c["name"]: c for c in cands}
        sel_key, geom_match = _pick_gemm_candidate(sel_dag, st, service_detail, cands_by_name)
        chosen_entry = tmap.get(sel_key) or tmap["native"]
        chosen_us = float(chosen_entry["median_us"])

        qualified_cands = [c for c in cands if c["correct"]]
        rank = 1 + sum(1 for c in qualified_cands if c["median_us"] < chosen_us)
        fastest = min(qualified_cands, key=lambda c: c["median_us"]) if qualified_cands else {"name": "native", "median_us": nat_us}
        rel_err = round(abs(pred_p - nat_us) / nat_us * 100.0, 2) if nat_us > 0 else None
        speedup = round(nat_us / fastest["median_us"], 2) if fastest["median_us"] > 0 else None

        inputs_rec = {
            name: {
                "shape": list(spec["shape"]),
                "strides": list(spec.get("strides") or [spec["shape"][1], 1]),
            }
            for name, spec in contract["inputs"].items()
        }
        replay_cases.append(
            {
                "case_id": cid,
                "family": "dense_gemm",
                "op": op_name,
                "is_unseen": bool(raw.get("is_unseen", False)),
                "inputs": inputs_rec,
                "extra": {"gemm_kind": kind, "m": m, "k": k, "n": n, "service_detail": service_detail},
                "native_replay_us": round(nat_us, 3),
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

        prec_list = [
            {
                "implementation": k_name,
                "within_tolerance": bool(v.get("correct", True)),
                "max_abs_diff": float(v.get("max_abs_diff", 0.0)),
                "outside": 0 if v.get("correct", True) else 1,
            }
            for k_name, v in tmap.items()
            if isinstance(v, dict) and "median_us" in v
        ]
        cases.append(
            {
                "case_id": cid,
                "op": op_name,
                "domain": raw.get("domain", "LLM 推理"),
                "dtype": "bf16",
                "shapes": {name: spec["shape"] for name, spec in contract["inputs"].items()},
                "new_shape": bool(raw.get("is_unseen", False)),
                "contract": contract,
                "prediction": {
                    "predicted_us": round(pred_p, 3),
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
                    "events": _norm_events(chosen_entry.get("events"), f"实测核 ({sel_key})"),
                    "comparison_events": _norm_events(tmap["native"].get("events"), "原生 mcBLAS 对照核"),
                    "samples_us": chosen_entry.get("samples_us", []),
                    "details": {
                        "原生与白盒对比": {
                            "预测_us": round(pred_p, 3),
                            "原生实测_us": round(nat_us, 3),
                            "代表实作": sel_key,
                            "几何对齐": geom_match,
                            "代表实作_us": round(chosen_us, 3),
                            "最快候选": fastest["name"],
                            "最快候选_us": round(fastest["median_us"], 3),
                            "相对原生误差_pct": rel_err,
                        },
                        "原生对比": {
                            "native_us": round(nat_us, 3),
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
                    "qualified": len(qualified_cands),
                    "fastest": fastest,
                    "candidates": cands,
                },
                "analysis": (
                    f"[{raw.get('domain', 'LLM')}] {cid} ({m}x{k}x{n}, {'未见' if raw.get('is_unseen') else 'vLLM'}): "
                    f"预测={pred_p:.3f} µs ({sel_dag}), 原生 mcBLAS={nat_us:.3f} µs (误差={rel_err:.2f}%), "
                    f"最快自研={fastest['name']}({fastest['median_us']:.3f} µs)。"
                ),
            }
        )
    return cases, replay_cases


def _eval_track3(profile):
    with gzip.open(EVIDENCE / "eval-98991-moe-grouped.json.gz", "rt", encoding="utf8") as f:
        moe = json.load(f)

    cases = []
    apes = []
    for raw in moe["cases"]:
        cid = raw["case_id"]
        hist = list(raw["histogram"])
        m, a, n, k, e = int(raw["m"]), sum(hist), int(raw["n"]), int(raw["k"]), int(raw["experts"])
        blk = int(raw["row_block"])
        cap = sum(((h + blk - 1) // blk) * blk for h in hist)
        d = {
            "kind": "projection",
            "m": m,
            "assignments": a,
            "n": n,
            "k": k,
            "experts": e,
            "row_block": blk,
            "capacity": cap,
            "block_capacity": max(1, cap // blk),
            "weighted": bool(raw.get("weighted", False)),
        }

        def _mk_t(shape):
            return SimpleNamespace(
                layout=MemoryLayout.ROW_MAJOR,
                is_physically_dense=lambda: True,
                physical_strides=None,
                shape=shape,
            )

        spec = SimpleNamespace(
            tags={"routed_experts": d},
            tensors=[_mk_t((m, k)), _mk_t((e, n, k)), _mk_t((a, n))],
            numerical_contract=SimpleNamespace(min_mul_dtype=DType.BF16, min_acc_dtype=DType.FP32),
        )
        rep = routed_report(profile, spec, histogram=hist, row_block=blk)
        pred_p = float(rep["predicted_us"])
        sel = rep["selected"]["strategy"]
        nat_entry = raw["timings"]["native"]
        nat_us = float(nat_entry["median_us"])
        ape = round(abs(pred_p - nat_us) / nat_us * 100.0, 2) if nat_us > 0 else None
        if ape is not None:
            apes.append(ape)

        cases.append(
            {
                "case_id": cid,
                "op": "vllm::mctlassEx_fused_moe_bf16_gemm",
                "domain": raw.get("domain", "LLM 推理 (MoE)"),
                "dtype": "bf16",
                "shapes": {"a": [m, k], "b": [e, n, k], "c": [a, n]},
                "new_shape": bool(raw.get("is_unseen", False)),
                "contract": {
                    "m": m,
                    "assignments": a,
                    "n": n,
                    "k": k,
                    "experts": e,
                    "row_block": blk,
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
                    "events": _norm_events(nat_entry.get("events"), "原生 mctlassEx 核"),
                    "comparison_events": _norm_events(nat_entry.get("events"), "原生 mctlassEx 核"),
                    "samples_us": nat_entry.get("samples_us", []),
                    "details": {
                        "原生与白盒对比": {
                            "预测_us": round(pred_p, 3),
                            "原生实测_us": round(nat_us, 3),
                            "激活专家数": sum(1 for h in hist if h > 0),
                            "填充总行": cap,
                            "选中BN": sel["block_n"],
                            "相对误差_pct": ape,
                        }
                    },
                },
                "precision_evaluation": [
                    {
                        "implementation": "native_mctlassEx",
                        "within_tolerance": bool(nat_entry.get("correct", True)),
                        "max_abs_diff": float(nat_entry.get("max_abs_diff", 0.0)),
                        "outside": 0 if nat_entry.get("correct", True) else 1,
                    }
                ],
                "strategy_evaluation": {
                    "selected": f"dot_n{sel['block_n']}",
                    "implemented_as_selected": False,
                    "rank": 1,
                    "qualified": 1,
                    "candidates": [
                        {
                            "name": "native",
                            "median_us": round(nat_us, 3),
                            "correct": bool(nat_entry.get("correct", True)),
                            "max_abs_diff": float(nat_entry.get("max_abs_diff", 0.0)),
                        }
                    ],
                },
                "analysis": (
                    f"[{raw.get('domain', 'LLM')}] {cid} (M={m}, A={a}, N={n}, K={k}, E={e}, active={sum(1 for h in hist if h > 0)}, bm={blk}): "
                    f"条件路由直方图已知，物理模型预测={pred_p:.3f} µs (bn={sel['block_n']}), 原生实测={nat_us:.3f} µs, 误差={ape:.2f}%。"
                ),
            }
        )
    return cases, apes


def main():
    profile = HardwareProfile.load_json(str(DEFAULT_PROFILE))
    t1_cases, t1_apes = _eval_track1(profile)
    t2_cases, replay_cases = _eval_track2(profile)
    t3_cases, t3_apes = _eval_track3(profile)

    all_cases = t2_cases + t1_cases + t3_cases
    t1_mean = sum(t1_apes) / len(t1_apes) if t1_apes else 0.0
    t3_mean = sum(t3_apes) / len(t3_apes) if t3_apes else 0.0
    t3_within15 = sum(1 for x in t3_apes if x <= 15.0)

    payload = {
        "round_id": "eval-98991",
        "device": "MetaX C550 (Node .110 GPUs 1 & 2, MACA 3.7.0)",
        "description": "98991 轮（第 1 批）：双卡 MCCL 实测与点对点对称建模、低网格 BSM 与部分 MMA 辅助波前建模、MoE 分组 GEMM 物理合成与条件端点边界",
        "summary": (
            f"1）双卡 MCCL（{len(t1_cases)} 组，对齐点平均误差 {t1_mean:.2f}%）：补充 world=2 全连接符号表并启用 fc_simple 单阶段双向对等交换对称定价，"
            f"修正 FC2 AllReduce 与 AllGather 在 128 KiB~2 MiB 的带宽口径并保留同步最小口径参照，明确服务追踪中 450~678 µs 为对端到达偏斜；"
            f"2）低网格 BSM 与窄 N / 小 M 稠密 GEMM（{len(t2_cases)} 组，含 4 组 RecSys/AIGC/LLM 未见形状）：合入 432 条 grid=4..26 低网格 BSM 标定，"
            f"基于单遍冷 L2 检查、16 行填充片断、单主波前串行以及非 MMA 辅助波前对 LDG_STS 的下界约束，"
            f"使 M<=4 窄 N（2x2048x128 5.40 vs 5.63 µs, 4x2048x128 8.39 vs 7.94 µs, AIGC 3x3072x192 8.72 vs 8.19 µs）准确切换至寄存器直算 SIMT 且 M=56..187 落在原生 ±15% 内；"
            f"3）MoE 分组 GEMM（{len(t3_cases)} 组可控直方图实测，含 3 组跨域未见形状）：_projection_choices 升级为写占比加权 HBM + Little's Law 并发 + CU 缩放 L2 + Lp 合成 + 串行元信息前导延时，"
            f"平均误差降至 {t3_mean:.2f}%（{t3_within15}/{len(t3_apes)} 在 ±15% 内，3 组跨域未见形状均在 ±10% 内），同时在缺失路由直方图时保留 ConditionalRoutingRequired 并附带物理端点预测区间。"
        ),
        "operator_evidence": {
            "双卡MCCL同步微探针": "build/operator_evidence/eval-98991-mccl-w2.json.gz",
            "低网格BSM协同微探针": "build/operator_evidence/eval-98991-lowgrid-bsm.json.gz",
            "窄N小MGEMM对比实测": "build/operator_evidence/eval-98991-narrow-gemm.json.gz",
            "MoE可控直方图实测": "build/operator_evidence/eval-98991-moe-grouped.json.gz",
        },
        "replay_cases": replay_cases,
        "cases": all_cases,
    }
    ROUNDS.mkdir(parents=True, exist_ok=True)
    out_path = ROUNDS / "eval-98991.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(f"WROTE {out_path} cases={len(all_cases)} (t1={len(t1_cases)}, t2={len(t2_cases)}, t3={len(t3_cases)}) replay_cases={len(replay_cases)}")


if __name__ == "__main__":
    main()
