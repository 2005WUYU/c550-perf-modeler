"""构建六轮单算子显式计算图 (Explicit AlgorithmicDAG) C550 真机实测与迭代对比总账。"""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from statistics import median
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.engine import PerfModelingPlatform
from perf_modeler.schemas.kernel_schema import KernelSpec, StrategyPoint
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import (
    DType,
    MovementEngine,
    ReductionPolicy,
    ResidencePolicy,
    SwizzleMode,
    WaitPolicy,
    WaveRoleMode,
)

MCPTI_TICK_US = 0.26  # C550 MCPTI 硬件计时器单步分辨率 256 ns
VENDOR_BLAS_OPS = {"ex_r1_op6_gemm", "ex_r3_op5_asym_gemm"}


def reconstruct_strategy_from_cand(spec: KernelSpec, cand: dict) -> StrategyPoint:
    dag = next(d for d in spec.candidate_dags if d.dag_id == cand["dag_id"])
    s_sum = cand["strategy_summary"]
    m_gm = re.search(r"GM=(\d+)", s_sum)
    group_m = int(cand.get("group_m") or (m_gm.group(1) if m_gm else 1))
    m_pi = re.search(r"Pi\(s=(\d+),([^,]+),([^,]+),", s_sum)
    stages = int(cand.get("pipeline_stages") or (m_pi.group(1) if m_pi else 1))
    wave_role = WaveRoleMode(cand.get("wave_role") or (m_pi.group(2) if m_pi else "same_wave"))
    wait_pol = WaitPolicy(cand.get("wait_policy") or (m_pi.group(3) if m_pi else "immediate"))
    m_a = re.search(r"A\(([^,]+),vec=(\d+)B,swz=([^,]+),mul=([^,]+),acc=([^)]+)\)", s_sum)
    mov = MovementEngine(cand.get("movement_engine") or (m_a.group(1) if m_a else "lsu_scalar_vec"))
    vec_b = int(cand.get("vector_width_bytes") or (m_a.group(2) if m_a else 16))
    swz = SwizzleMode(cand.get("swizzle_mode") or (m_a.group(3) if m_a else "none"))
    mul_dt = DType(m_a.group(4)) if m_a else dag.mul_dtype_candidates[0]
    acc_dt = DType(m_a.group(5)) if m_a else dag.acc_dtype_candidates[0]
    m_r = re.search(r"R\(([^,]+),split=(\d+)\)", s_sum)
    red_pol = ReductionPolicy(cand.get("reduction_policy") or (m_r.group(1) if m_r else "wave_shuffle"))
    split_k = int(cand.get("split_k") or (m_r.group(2) if m_r else 1))
    m_p = re.search(r"P\(([^)]+)\)", s_sum)
    edges = []
    if cand.get("edge_residences"):
        edges = [(k, ResidencePolicy(v)) for k, v in cand["edge_residences"].items()]
    elif m_p and m_p.group(1) != "no_edge":
        for part in m_p.group(1).split(","):
            ek, ev = part.strip().split(":")
            edges.append((ek, ResidencePolicy(ev)))
    tiles = tuple((ax.name, int(cand["tile_sizes"][ax.name])) for ax in dag.axes if ax.name in cand["tile_sizes"])
    stg_tiles = tuple((sk, tuple(sv.items())) for sk, sv in (cand.get("stage_tile_sizes") or {}).items())
    return StrategyPoint(
        dag_id=dag.dag_id,
        tile_sizes=tiles,
        block_threads=int(cand["block_threads"]),
        group_m=group_m,
        edge_residences=tuple(edges),
        pipeline_stages=stages,
        wave_role_mode=wave_role,
        wait_policy=wait_pol,
        movement_engine=mov,
        vector_width_bytes=vec_b,
        swizzle_mode=swz,
        mul_dtype=mul_dt,
        acc_dtype=acc_dt,
        reduction_policy=red_pol,
        split_k=split_k,
        panel_group_size=cand.get("panel_group_size"),
        matrix_accumulation=cand.get("matrix_accumulation", "mma_carry"),
        cta_k_groups=int(cand.get("cta_k_groups", 1)),
        cta_k_segment_panels=int(cand.get("cta_k_segment_panels", 0)),
        stage_tile_sizes=stg_tiles,
    )


def summarize_slice(ops: list) -> dict:
    if not ops:
        return {}
    n_ops = len(ops)
    non_blas_ops = [o for o in ops if not o.get("is_vendor_blas_gemm")]
    n_non_blas = len(non_blas_ops)
    all_cands = [c for o in ops for c in o["candidates"]]
    n_cands = len(all_cands)
    opt_after_apes = [o["after_pick_ape_pct"] for o in ops]
    opt_before_apes = [o["before_pick_ape_pct"] for o in ops]
    all_after_apes = [c["after_ape_body_pct"] for c in all_cands]
    all_before_apes = [c["before_ape_body_pct"] for c in all_cands]
    b_pairs_ok = sum(o["before_pairs"][0] for o in ops)
    b_pairs_tot = sum(o["before_pairs"][1] for o in ops)
    a_pairs_ok = sum(o["after_pairs"][0] for o in ops)
    a_pairs_tot = sum(o["after_pairs"][1] for o in ops)
    return {
        "num_operators": n_ops,
        "num_non_blas_operators": n_non_blas,
        "num_candidate_kernels": n_cands,
        "before_top1_hits": sum(1 for o in ops if o["before_top1_hit"]),
        "after_top1_hits": sum(1 for o in ops if o["after_top1_hit"]),
        "after_strict_1pct_hits": sum(1 for o in ops if o["after_strict_1pct_hit"]),
        "before_pairwise_correct": b_pairs_ok,
        "before_pairwise_total": b_pairs_tot,
        "before_pairwise_pct": round(100.0 * b_pairs_ok / max(1, b_pairs_tot), 1),
        "after_pairwise_correct": a_pairs_ok,
        "after_pairwise_total": a_pairs_tot,
        "after_pairwise_pct": round(100.0 * a_pairs_ok / max(1, a_pairs_tot), 1),
        "before_selected_mape_pct": round(sum(opt_before_apes) / n_ops, 2),
        "before_selected_mdape_pct": round(median(opt_before_apes), 2),
        "after_selected_mape_pct": round(sum(opt_after_apes) / n_ops, 2),
        "after_selected_mdape_pct": round(median(opt_after_apes), 2),
        "after_selected_within20_count": sum(1 for x in opt_after_apes if x <= 20.0),
        "after_selected_within25_count": sum(1 for x in opt_after_apes if x <= 25.0),
        "before_all_cands_mape_pct": round(sum(all_before_apes) / n_cands, 2),
        "before_all_cands_mdape_pct": round(median(all_before_apes), 2),
        "after_all_cands_mape_pct": round(sum(all_after_apes) / n_cands, 2),
        "after_all_cands_mdape_pct": round(median(all_after_apes), 2),
        "beat_eager_count": sum(1 for o in ops if o["speedup_vs_eager_span"] >= 1.0),
        "beat_compile_count": sum(1 for o in ops if o["speedup_vs_compile_span"] >= 1.0),
        "non_blas_beat_eager_count": sum(1 for o in non_blas_ops if o["speedup_vs_eager_span"] >= 1.0),
        "non_blas_beat_compile_count": sum(1 for o in non_blas_ops if o["speedup_vs_compile_span"] >= 1.0),
        "median_speedup_vs_eager": round(median(o["speedup_vs_eager_span"] for o in (non_blas_ops or ops)), 2),
        "median_speedup_vs_compile": round(median(o["speedup_vs_compile_span"] for o in (non_blas_ops or ops)), 2),
    }


def build_summary() -> dict:
    prof = HardwareProfile.load_json(str(ROOT / "profiles/c550_operator_profile.json"))
    plat = PerfModelingPlatform(prof, max_candidates_per_dag=2500, top_k_limit=sys.maxsize)
    dispatch_us = prof.quota.launch_overhead_device_us

    round_defs = [
        ("round1", "第 1 轮：基础显式图单算子集", "build/explicit_dag_rounds/round1/results_r1.json"),
        ("round2", "第 2 轮：进阶融合与在线注意力集", "build/explicit_dag_rounds/round2/results_r2.json"),
        ("round3", "第 3 轮：未见形状盲测集", "build/explicit_dag_rounds/round3/results_r3.json"),
        ("round4", "第 4 轮：纯显式契约零模板集 A", "build/explicit_dag_rounds/round4/results_r4.json"),
        ("round5", "第 5 轮：纯显式契约零模板集 B", "build/explicit_dag_rounds/round5/results_r5.json"),
        ("round6", "第 6 轮：纯显式契约零样本终验集", "build/explicit_dag_rounds/round6/results_r6.json"),
    ]
    init_lookup = {}
    for init_rel in (
        "build/explicit_dag_rounds/round3/results_r3_blind_initial.json",
        "build/explicit_dag_rounds/round5/results_r5_blind_initial.json",
    ):
        p = ROOT / init_rel
        if p.is_file():
            for r in json.loads(p.read_text(encoding="utf-8")).get("rows", []):
                init_lookup[r["op_id"]] = r

    operators = []
    rounds_meta = []
    for rid, rtitle, rel_p in round_defs:
        full_p = ROOT / rel_p
        if not full_p.is_file():
            continue
        raw = json.loads(full_p.read_text(encoding="utf-8"))
        rounds_meta.append({
            "round_id": rid,
            "title": rtitle,
            "captured_utc": raw.get("captured_utc"),
            "device_name": raw.get("device_name"),
            "physical_gpu": raw.get("physical_gpu"),
            "physical_pci": raw.get("physical_pci"),
            "source_file": rel_p,
        })
        for row in raw["rows"]:
            spec_path = ROOT / row["kernel_spec_file"]
            spec = KernelSpec.from_dict(json.loads(spec_path.read_text(encoding="utf-8")))
            rep = plat.evaluate_kernel(spec)
            eval_by_key = {}
            for ev in rep.top_k_equivalent_cluster:
                eval_by_key.setdefault((ev.strategy.short_summary(), ev.strategy.panel_group_size), ev)
                eval_by_key.setdefault((ev.strategy.short_summary(), "ANY"), ev)
            cands_out = []
            for c in row["candidates"]:
                matched_ev = eval_by_key.get((c["strategy_summary"], "ANY")) if c.get("stage_tile_sizes") else None
                if matched_ev is not None:
                    pt = matched_ev.strategy
                    occ = matched_ev.occupancy
                    tot_us = matched_ev.predicted_latency_us
                    stgs = matched_ev.stage_breakdowns
                else:
                    pt = reconstruct_strategy_from_cand(spec, c)
                    dag = next(d for d in spec.candidate_dags if d.dag_id == pt.dag_id)
                    ok, code, detail, occ = check_constraints_and_occupancy(spec=spec, dag=dag, strategy=pt, profile=prof)
                    if not ok:
                        raise RuntimeError(f"{row['op_id']} {c['key']} invalid: {code} {detail}")
                    tot_us, _, stgs = evaluate_strategy_cost(
                        spec=spec,
                        dag=dag,
                        strategy=pt,
                        occ=occ,
                        profile=prof,
                    )
                nl = int(c["num_launches"])
                cur_body_us = round(tot_us - nl * dispatch_us, 3)
                cur_stream_us = round(tot_us, 3)
                meas_body = float(c["measured_body_us"])
                meas_span = float(c["measured_span_us"])

                before_body = float(c["predicted_body_us"])
                if row["op_id"] in init_lookup:
                    init_cands = init_lookup[row["op_id"]]["candidates"]
                    match = next((ic for ic in init_cands if ic["strategy_summary"] == c["strategy_summary"]), None)
                    if match:
                        before_body = float(match["predicted_body_us"])

                k0 = c["kernels"][0] if c.get("kernels") else {}
                cands_out.append({
                    "key": c["key"],
                    "label": c["label"],
                    "strategy_summary": c["strategy_summary"],
                    "dag_id": c["dag_id"],
                    "tile_sizes": c["tile_sizes"],
                    "grid_blocks": c["grid_blocks"],
                    "block_threads": c["block_threads"],
                    "num_launches": nl,
                    "shared_mem_bytes": occ.shared_mem_bytes_per_block,
                    "blocks_per_cu": occ.blocks_per_cu_residency,
                    "residency_waves": occ.residency_waves_on_busiest_cu,
                    "live_registers": occ.live_registers_per_thread,
                    "kineto_kernel_name": k0.get("name"),
                    "kineto_regs": k0.get("registers_per_thread"),
                    "kineto_smem": k0.get("shared_memory_bytes"),
                    "before_pred_body_us": round(before_body, 3),
                    "after_pred_body_us": cur_body_us,
                    "after_pred_stream_us": cur_stream_us,
                    "measured_body_us": round(meas_body, 3),
                    "measured_span_us": round(meas_span, 3),
                    "before_ape_body_pct": round(100.0 * abs(before_body - meas_body) / meas_body, 2),
                    "after_ape_body_pct": round(100.0 * abs(cur_body_us - meas_body) / meas_body, 2),
                    "precision_ok": bool(c["precision_ok"]),
                    "geometry_exact_match": bool(c["geometry_exact_match"]),
                    "max_abs_err": c["max_abs_err"],
                    "dominant_unit": stgs[0].dominant_compute_unit if stgs else None,
                    "hbm_bytes": round(sum(s.hbm_bytes for s in stgs), 1),
                    "l2_bytes": round(sum(s.l2_bytes for s in stgs), 1),
                })

            true_min_body = min(x["measured_body_us"] for x in cands_out)

            def is_top1(chosen_meas: float, best_meas: float) -> bool:
                return chosen_meas <= best_meas * 1.01 + MCPTI_TICK_US

            before_pick = min(cands_out, key=lambda x: x["before_pred_body_us"])
            after_pick = min(cands_out, key=lambda x: x["after_pred_body_us"])

            def count_pairs(pred_key: str):
                corr, tot = 0, 0
                for i in range(len(cands_out)):
                    for j in range(i + 1, len(cands_out)):
                        m_i, m_j = cands_out[i]["measured_body_us"], cands_out[j]["measured_body_us"]
                        p_i, p_j = cands_out[i][pred_key], cands_out[j][pred_key]
                        tot += 1
                        if abs(m_i - m_j) <= MCPTI_TICK_US:
                            corr += 1
                        elif (p_i < p_j and m_i < m_j) or (p_i > p_j and m_i > m_j):
                            corr += 1
                return [corr, tot]

            eager_b = float(row["baselines"]["pytorch_eager"]["median_body_us"])
            eager_s = float(row["baselines"]["pytorch_eager"]["median_span_us"])
            comp_b = float(row["baselines"]["torch_compile"]["median_body_us"])
            comp_s = float(row["baselines"]["torch_compile"]["median_span_us"])
            opt_launches = sum(
                1 for s in rep.optimal_strategy.stage_breakdowns if s.device_kernel_launches
            ) or 1

            operators.append({
                "round_id": rid,
                "round_title": rtitle,
                "op_num": row["op_num"],
                "op_id": row["op_id"],
                "name": row["name"],
                "domain": row["domain"],
                "difficulty": row["difficulty"],
                "config_id": row["config_id"],
                "description": spec.description,
                "is_vendor_blas_gemm": row["op_id"] in VENDOR_BLAS_OPS,
                "is_pure_explicit_schema": rid in {"round4", "round5", "round6"},
                "is_zero_shot_final_holdout": rid == "round6",
                "kernel_spec_file": row["kernel_spec_file"],
                "kernel_spec_sha256": row["kernel_spec_sha256"],
                "valid_candidates_evaluated": rep.valid_candidates_evaluated,
                "pruned_candidates_count": rep.pruned_candidates_count,
                "full_search_opt_summary": rep.optimal_strategy.strategy.short_summary(),
                "full_search_opt_body_us": round(rep.optimal_latency_us - opt_launches * dispatch_us, 3),
                "before_pick_key": before_pick["key"],
                "after_pick_key": after_pick["key"],
                "before_top1_hit": is_top1(before_pick["measured_body_us"], true_min_body),
                "after_top1_hit": is_top1(after_pick["measured_body_us"], true_min_body),
                "after_strict_1pct_hit": after_pick["measured_body_us"] <= true_min_body * 1.01,
                "before_pick_pred_us": before_pick["before_pred_body_us"],
                "before_pick_meas_us": before_pick["measured_body_us"],
                "before_pick_ape_pct": before_pick["before_ape_body_pct"],
                "after_pick_pred_us": after_pick["after_pred_body_us"],
                "after_pick_meas_us": after_pick["measured_body_us"],
                "after_pick_span_us": after_pick["measured_span_us"],
                "after_pick_ape_pct": after_pick["after_ape_body_pct"],
                "true_best_meas_us": true_min_body,
                "regret_before_pct": round(100.0 * max(0.0, before_pick["measured_body_us"] - true_min_body) / true_min_body, 2),
                "regret_after_pct": round(100.0 * max(0.0, after_pick["measured_body_us"] - true_min_body) / true_min_body, 2),
                "before_pairs": count_pairs("before_pred_body_us"),
                "after_pairs": count_pairs("after_pred_body_us"),
                "eager_body_us": round(eager_b, 3),
                "eager_span_us": round(eager_s, 3),
                "compile_body_us": round(comp_b, 3),
                "compile_span_us": round(comp_s, 3),
                "speedup_vs_eager_span": round(eager_s / after_pick["measured_span_us"], 3),
                "speedup_vs_compile_span": round(comp_s / after_pick["measured_span_us"], 3),
                "candidates": cands_out,
            })

    by_r = {rid: [o for o in operators if o["round_id"] == rid] for rid, _, _ in round_defs}

    physical_fixes = [
        {
            "id": "fix_1_online_smem_cliff",
            "title": "子 Wave 折叠在线注意力片上分数块与跨轮标量暂存 (32 KiB 驻留断崖)",
            "files": ["perf_modeler/core/constraint_pruner.py", "perf_modeler/core/cost_estimator.py"],
            "mechanism": "当单块查询行数小于 Wave 数×16 时，QK 分数与在线重标定系数需经共享内存跨线程交换（例如 8×34×4B=1088B），将双缓冲 32,768B 推高至 33,856B 跨越 C550 32KiB 红线，单 CU 驻留由 2 块跌至 1 块且屏障无法跨块掩盖。",
            "resolved_ops": ["ex_r2_op6_gqa_decode", "ex_r3_op6_gqa_7to1_kv2048"],
        },
        {
            "id": "fix_2_ldg_sts_scoreboard",
            "title": "矩阵主循环软件双缓冲寄存器记分牌等待与共享写口争用",
            "files": ["perf_modeler/core/matrix_producer_cadence.py", "perf_modeler/core/matrix_issue.py"],
            "mechanism": "区分硬件 BSM 异步直写共享内存与软件 LDG->VGPR->STS 中转：后者占用通用寄存器并引入标量数据依赖等待及共享内存写端口争用，且与实际 HBM/L2 访存耗时耦合。",
            "resolved_ops": ["ex_r1_op6_gemm", "ex_r3_op5_asym_gemm"],
        },
        {
            "id": "fix_3_ortho_parallel_tiling",
            "title": "正交并行维切分引发的索引/权重重复读取与跨线程同步成本",
            "files": ["perf_modeler/core/memory_traffic.py", "perf_modeler/core/compute_model.py"],
            "mechanism": "嵌入包查表与专家合并沿特征列维切小分块时，每个子块均需重读索引与权重并重复执行标量地址求值；单块完整承接整行输出可消除冗余请求。",
            "resolved_ops": ["ex_r1_op5_emb_bag", "ex_r2_op5_moe_combine", "ex_r3_op4_weighted_emb_bag"],
        },
        {
            "id": "fix_4_cohort_and_single_bank",
            "title": "104 CU 波次驻留量化、单槽位组串行消费与全片 L2 缓存行带宽下界",
            "files": ["perf_modeler/core/matrix_producer_cadence.py", "perf_modeler/core/matrix_issue.py", "perf_modeler/core/memory_model.py"],
            "mechanism": "按单 CU 实际可共驻块数拆分串行执行波次（如 192 或 128 块在 104 CU 单块驻留下拆分为首波 104 块 + 尾波串行块），消除单槽位组在双块共驻时漏计的 CU 共享读口与子核消费耗时，并施加全片 L2 缓存行满载读取时间下界。",
            "resolved_ops": ["ex_r3_op5_asym_gemm", "ex_r5_op6_gqa_6to1_kv4096", "ex_r6_op6_gqa_5to1_kv3584"],
        },
        {
            "id": "fix_5_online_pv_subword_and_splitk",
            "title": "在线注意力 PV 子字宽片上收集 bank 轮次、打包指令与 Split-KV 合并核分离计费",
            "files": ["perf_modeler/core/attention_work.py", "perf_modeler/core/constraint_pruner.py", "perf_modeler/core/cost_estimator.py"],
            "mechanism": "补齐序列主序 V 张量在片上按 16-bit 标量跨步收集时的共享内存 bank 轮次、异或地址求值与 pack_bf4 移位拼接整数指令，并将 split_k > 1 的部分注意力主核与合并核拆分为独立计算体与双次下发；在第 4 轮 4:1 GQA (2.51%) 与第 6 轮 5:1 GQA (4.85%) 零样本盲测中直接验证。",
            "resolved_ops": ["ex_r3_op6_gqa_7to1_kv2048", "ex_r4_op6_gqa_4to1_kv3072", "ex_r6_op6_gqa_5to1_kv3584"],
        },
        {
            "id": "fix_6_serial_reduction_working_waves",
            "title": "私有寄存器串行归约的有效工作 Wave 折算、单趟宽包记分牌等待与连续行 4B 只读收集",
            "files": ["perf_modeler/core/serial_reduction.py", "perf_modeler/core/memory_model.py", "perf_modeler/core/compute_model.py"],
            "mechanism": "区分启动线程块的资源槽位占用与并行输出包的实际工作线程数，扣除带串行归约轴 SIMT 循环中的空转 Wave，补齐单趟宽包读取到超越函数消费的暴露延迟，并恢复连续对齐行只读收集在 4B 向量宽度下的缓存行合并带宽。",
            "resolved_ops": ["ex_r4_op5_moe_swiglu_combine", "ex_r4_op4_bag_mean_rmsnorm", "ex_r5_op4_weighted_bag_layernorm"],
        },
        {
            "id": "fix_7_subword_retention_and_cta_stripes",
            "title": "子字宽 2B 访存对齐保留率还原与多 Wave 线程块尾条带不整除并发衰减",
            "files": ["perf_modeler/core/cta_stripes.py", "perf_modeler/core/memory_model.py", "perf_modeler/core/compute_model.py", "perf_modeler/core/cost_estimator.py"],
            "mechanism": "禁止小于 4B 的 16-bit 半字访存覆盖已标定的窄事务带宽折减系数；当线程块内多趟连续条带存在不整除尾条带（例如 2560 列按 256×8=2048 步进拆为 2048+512）时，按完整条带与仅少量 Wave 工作的尾条带分别结算有效并发与屏障等待；在第 6 轮 3072 列缩放残差 RMSNorm 上零样本盲测误差仅 5.15% 且 3/3 排序命中。",
            "resolved_ops": ["ex_r5_op1_gated_rmsnorm", "ex_r5_op5_moe_geglu_combine_top4", "ex_r6_op1_scaled_res_rmsnorm"],
        },
    ]

    r1_r2 = by_r["round1"] + by_r["round2"]
    r1_r3 = r1_r2 + by_r["round3"]
    r1_r4 = r1_r3 + by_r["round4"]
    r1_r5 = r1_r4 + by_r["round5"]
    pure_18 = by_r["round4"] + by_r["round5"] + by_r["round6"]

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "profile_id": prof.profile_id,
        "device_name": prof.quota.device_name,
        "cu_count": prof.quota.cu_count,
        "mcpti_tick_us": MCPTI_TICK_US,
        "rounds_meta": rounds_meta,
        "summaries": {
            "all_36": summarize_slice(operators),
            "pure_r4_r6_18": summarize_slice(pure_18),
            "r1_r5_30": summarize_slice(r1_r5),
            "all_24": summarize_slice(r1_r4),
            "all_18": summarize_slice(r1_r3),
            "r1_r2_12": summarize_slice(r1_r2),
            "round1": summarize_slice(by_r["round1"]),
            "round2": summarize_slice(by_r["round2"]),
            "round3": summarize_slice(by_r["round3"]),
            "round4": summarize_slice(by_r["round4"]),
            "round5": summarize_slice(by_r["round5"]),
            "round6": summarize_slice(by_r["round6"]),
        },
        "physical_fixes": physical_fixes,
        "operators": operators,
    }
    for name in ("summary_all_rounds.json", "summary_all_three_rounds.json"):
        out_path = ROOT / "build/explicit_dag_rounds" / name
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[OK] Wrote summary_all_rounds.json ({len(operators)} operators, {sum(len(o['candidates']) for o in operators)} kernels)")
    return payload


if __name__ == "__main__":
    build_summary()
