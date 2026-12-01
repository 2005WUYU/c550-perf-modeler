"""条件 3：有界遗憾极值搜索与建模主控引擎 (PerfModelingPlatform)。

输入：(KernelSpec, HardwareProfile)
输出：ModelingReport（含最优预测耗时、未融合逐阶段参考路径预测耗时、Top-K 等价最优策略簇、
      各候选算法 DAG 横向竞标表、松散下界反转对照项、硬约束剪枝原因及细粒度瓶颈归因）。
"""

from dataclasses import replace
from typing import Dict, List, Optional

from ..schemas.kernel_schema import (
    AlgorithmicDAG,
    KernelSpec,
    ModelingReport,
    PrunedStrategyRecord,
    StrategyEvaluation,
)
from ..schemas.profile_schema import HardwareProfile
from .attribution import build_bottleneck_attribution
from .constraint_pruner import check_constraints_and_occupancy
from .cost_estimator import evaluate_strategy_cost
from .strategy_generator import generate_candidate_strategies
from .stage_graph import is_stage_standalone_kernel
from .materialized_launches import search_materialized_launches
from .unfused_reference_model import (
    evaluate_unfused_reference,
    select_unfused_reference_dag,
)


class PerfModelingPlatform:
    """事前（Ahead-of-Development）白盒 GPU 算子性能建模与实现策略寻优平台。"""

    def __init__(
        self,
        profile: HardwareProfile,
        equivalence_band_pct: float = 5.0,
        top_k_limit: int = 3,
        max_candidates_per_dag: int = 2500,
        price_independent_launches: bool = False,
    ) -> None:
        self.profile = profile
        self.equivalence_band_pct = equivalence_band_pct
        self.top_k_limit = top_k_limit
        self.max_candidates_per_dag = max_candidates_per_dag
        self.price_independent_launches = price_independent_launches

    def _select_unfused_reference_dag(self, spec: KernelSpec) -> AlgorithmicDAG:
        """从候选算法图中定位对应框架/算子库默认未融合参考路径的基准 DAG。"""
        return select_unfused_reference_dag(spec)

    def _evaluate_unfused_reference(
        self,
        spec: KernelSpec,
        dag_lookup: Dict[str, AlgorithmicDAG],
        valid_evals: List[StrategyEvaluation],
        best_eval: StrategyEvaluation,
    ) -> StrategyEvaluation:
        """基于同一套物理子系统评估未融合逐阶段参考路径耗时（串行通信、跨原语边界落盘全局、直接原子）。"""
        return evaluate_unfused_reference(
            spec=spec,
            dag_lookup=dag_lookup,
            valid_evals=valid_evals,
            best_eval=best_eval,
            profile=self.profile,
        )

    def evaluate_kernel(self, spec: KernelSpec) -> ModelingReport:
        """对给定 KernelSpec 执行完整的三条件约束剪枝、非线性耦合评估与极值策略锁定。"""
        tolerances = spec.tags.get("validation_tolerances")
        if tolerances:
            from .roundoff import bind_precision

            # A caller may construct KernelSpec directly, without going through evaluate_source.
            spec = replace(spec, tags=dict(spec.tags), candidate_dags=list(spec.candidate_dags))
            bind_precision(spec, spec.tags, tolerances, self.profile)
        if spec.tags.get("routed_experts"):
            from .routed_expert_service import modeling_report
            return modeling_report(self, spec)
        if spec.tags.get("ragged_grouped_mm") and not spec.candidate_dags:
            raise NotImplementedError("Ragged GEMM has a conditional workload contract; grouped scheduling is unpriced")
        dag_lookup: Dict[str, AlgorithmicDAG] = {d.dag_id: d for d in spec.candidate_dags}
        candidates = generate_candidate_strategies(
            spec=spec,
            max_candidates_per_dag=self.max_candidates_per_dag,
            wave_size=self.profile.quota.wave_size,
            available_units=self.profile.compute.units,
            shared_limit=self.profile.quota.max_shared_mem_per_block_bytes,
            cu_count=self.profile.quota.cu_count,
            matrix_programs=(self.profile.compute.matrix_load_issue or {}).get("arithmetic_programs"),
        )

        for dag in spec.candidate_dags:
            shared = [point for point in candidates if point.dag_id == dag.dag_id]
            candidates.extend(search_materialized_launches(
                spec, dag, shared, self.profile, self.max_candidates_per_dag,
                price_independent_launches=self.price_independent_launches,
            ))

        numerical_candidates = []
        if spec.tags.get("dot_roundoff"):
            from .roundoff import search_evidence
            numerical_candidates = search_evidence(spec,dag_lookup,candidates,self.profile)
        valid_evals: List[StrategyEvaluation] = []
        pruned_records: List[PrunedStrategyRecord] = []
        seen_violation_codes = set()

        for sigma in candidates:
            dag = dag_lookup[sigma.dag_id]
            ok, v_code, v_detail, occ = check_constraints_and_occupancy(
                spec=spec,
                dag=dag,
                strategy=sigma,
                profile=self.profile,
            )
            if not ok or occ is None:
                if v_code not in seen_violation_codes:
                    seen_violation_codes.add(v_code or "UNKNOWN")
                    pruned_records.append(
                        PrunedStrategyRecord(
                            strategy_summary=sigma.short_summary(),
                            violation_code=v_code or "UNKNOWN",
                            violation_detail=v_detail or "",
                        )
                    )
                continue

            pred_us, lb_us, breakdowns = evaluate_strategy_cost(
                spec=spec,
                dag=dag,
                strategy=sigma,
                occ=occ,
                profile=self.profile,
                independent_hardware_launches=(
                    self.price_independent_launches
                    and all(is_stage_standalone_kernel(dag, stage, sigma) for stage in dag.stages)
                ),
            )
            attr = build_bottleneck_attribution(
                spec=spec,
                dag=dag,
                strategy=sigma,
                occ=occ,
                breakdowns=breakdowns,
                total_us=pred_us,
                profile=self.profile,
            )
            valid_evals.append(
                StrategyEvaluation(
                    strategy=sigma,
                    predicted_latency_us=pred_us,
                    naive_lower_bound_us=lb_us,
                    occupancy=occ,
                    stage_breakdowns=breakdowns,
                    attribution=attr,
                )
            )

        if not valid_evals:
            if spec.tags.get("dot_roundoff") and any(s.startswith("ROUNDING_") for s in seen_violation_codes):
                from .roundoff import NoCertifiedStrategy
                raise NoCertifiedStrategy(sorted(s for s in seen_violation_codes if s.startswith("ROUNDING_")), numerical_candidates)
            raise ValueError(
                f"算子 {spec.op_id} ({spec.config_id}) 所有 {len(candidates)} 个候选策略均违反硬件或数值硬约束！"
                f" 典型原因: {[r.violation_code for r in pruned_records[:5]]}"
            )

        valid_evals.sort(
            key=lambda e: (
                round(e.predicted_latency_us, 3),
                round(sum(sb.mem_net_us + sb.comp_net_us for sb in e.stage_breakdowns), 3),
                not bool(e.strategy.launch_strategies),
                e.occupancy.live_registers_per_thread,
                round(sum(sb.hbm_bytes + sb.l2_bytes + sb.smem_bytes for sb in e.stage_breakdowns), 1),
            )
        )
        best_eval = valid_evals[0]

        band_ceiling = best_eval.predicted_latency_us * (1.0 + self.equivalence_band_pct / 100.0)
        top_cluster: List[StrategyEvaluation] = [best_eval]
        for ev in valid_evals[1:]:
            if len(top_cluster) >= self.top_k_limit:
                break
            if ev.predicted_latency_us <= band_ceiling:
                top_cluster.append(ev)
        if len(top_cluster) < min(self.top_k_limit, len(valid_evals)):
            for ev in valid_evals[1:]:
                if ev not in top_cluster:
                    top_cluster.append(ev)
                if len(top_cluster) >= self.top_k_limit:
                    break

        best_arithmetic = {}
        compares_arithmetic = any(ev.strategy.matrix_accumulation != "mma_carry" for ev in valid_evals)
        best_per_dag: Dict[str, float] = {}
        best_points = {}
        for ev in valid_evals:
            did = ev.strategy.dag_id
            if compares_arithmetic and len(ev.stage_breakdowns) == 1 and ev.stage_breakdowns[0].matrix_loop:
                stage = ev.stage_breakdowns[0]
                mode = ev.strategy.for_stage(stage.stage_id).matrix_accumulation
                if mode not in best_arithmetic or ev.predicted_latency_us < best_arithmetic[mode].predicted_latency_us:
                    best_arithmetic[mode] = ev
            if did not in best_per_dag or ev.predicted_latency_us < best_per_dag[did]:
                best_per_dag[did] = ev.predicted_latency_us
                best_points[did] = ev.strategy

        naive_choice: Optional[StrategyEvaluation] = min(
            valid_evals,
            key=lambda e: (e.naive_lower_bound_us, -e.occupancy.live_registers_per_thread),
        )

        # Framework lowering creates fresh stage IDs. Its reference follows that
        # graph's dispatch rules rather than borrowing an optimized placement.
        reference_candidates = [ev for ev in valid_evals if not ev.strategy.launch_strategies]
        unfused_ref_eval = self._evaluate_unfused_reference(
            spec=spec,
            dag_lookup=dag_lookup,
            valid_evals=reference_candidates or valid_evals,
            best_eval=reference_candidates[0] if reference_candidates else best_eval,
        )

        return ModelingReport(
            op_id=spec.op_id,
            op_name=spec.name,
            config_id=spec.config_id,
            domain=spec.domain.value,
            difficulty=spec.difficulty.value,
            profile_id=self.profile.profile_id,
            total_candidates_generated=len(candidates),
            valid_candidates_evaluated=len(valid_evals),
            pruned_candidates_count=len(candidates) - len(valid_evals),
            optimal_latency_us=best_eval.predicted_latency_us,
            optimal_strategy=best_eval,
            top_k_equivalent_cluster=top_cluster,
            best_per_dag_comparison=best_per_dag,
            best_per_dag_points=best_points,
            best_matrix_arithmetic=best_arithmetic,
            launch_search_us={
                scope: min(values) for scope, uses_local in (("shared_parameters", False), ("independent_launches", True))
                if (values := [e.predicted_latency_us for e in valid_evals
                               if bool(e.strategy.launch_strategies) == uses_local])
            },
            naive_lb_selected_eval=naive_choice,
            pruned_samples=pruned_records[:12],
            numerical_candidates=numerical_candidates,
            unfused_reference_latency_us=unfused_ref_eval.predicted_latency_us,
            unfused_reference_eval=unfused_ref_eval,
        )
