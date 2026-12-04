"""Source-derived service and work conservation on independent GPU geometries."""
from dataclasses import replace
from math import ceil
import unittest

from fitters.h200_profile_fitter import build_hardware_profile_from_calibrator_json
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.schemas.kernel_schema import StrategyPoint
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import DType, MovementEngine, ReductionPolicy, SwizzleMode, WaitPolicy
from perf_modeler.tests.test_round_98996_gqa_physics import PROFILES, contract, online


class DenseAttentionPanelPhysics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c550 = HardwareProfile.load_json(str(PROFILES / "c550_operator_profile.json"))
        cls.decode, cls.dag = online(*contract(batch=8, heads=(32, 4, 4), lengths=(1, 1536),
                                              widths=(128, 128)))

    def price(self, spec, dag, profile, point):
        ok, reason, detail, occupancy = check_constraints_and_occupancy(spec, dag, point, profile)
        self.assertTrue(ok, (reason, detail))
        _, _, (stage,) = evaluate_strategy_cost(spec, dag, point, occupancy, profile,
                                                 independent_hardware_launches=True)
        return stage, stage.matrix_loop["attention_issue"]

    def test_independent_value_stripes_issue_qk_and_pay_whole_cohorts(self):
        axes = self.dag.stages[0].active_axes
        point = StrategyPoint(self.dag.dag_id, tuple(zip(axes, (1, 8, 1, 32, 32))), 512,
                              pipeline_stages=2, group_m=8, wait_policy=WaitPolicy.DEFERRED,
                              movement_engine=MovementEngine.BSM_DIRECT, swizzle_mode=SwizzleMode.GLOBAL_SRC_XOR,
                              mul_dtype=DType.BF16, split_k=4, reduction_policy=ReductionPolicy.SPLIT_K_DETERMINISTIC)
        narrow, work = self.price(self.decode, self.dag, self.c550, point)
        service = work["shared_panel_attention_service"]
        self.assertEqual(service["kv_wave_requests_per_panel"], {"K": 8, "V": 2})
        self.assertEqual(service["chip_kv_wave_requests"], {"K": 49152, "V": 12288})
        self.assertEqual((service["qk_fragment_owners_per_cta"], service["pv_fragment_owners_per_cta"]), (2, 2))
        self.assertEqual(service["v_scalar_wave_reads_per_panel"], 16)
        self.assertEqual(service["cta_barriers_per_panel"], 3)
        self.assertEqual([(c["ctas_per_cu"], c["repetitions"]) for c in service["cohorts"]], [(3, 1), (2, 1)])
        self.assertEqual(narrow.work_by_unit["mma_bf16"], work["qk_issued_flops"] + work["pv_issued_flops"])
        self.assertEqual(narrow.work_by_unit["mma_bf16"], 1006632960)
        body = narrow.stage_total_us - narrow.launch_sync_us
        self.assertTrue(60 <= body <= 72, body)

        full, wide_work = self.price(self.decode, self.dag, self.c550,
                                     replace(point, tile_sizes=tuple(zip(axes, (1, 8, 1, 128, 32)))))
        self.assertEqual(work["useful_flops"], wide_work["useful_flops"])
        self.assertEqual(work["qk_issued_flops"], 4 * wide_work["qk_issued_flops"])
        self.assertEqual(work["pv_issued_flops"], wide_work["pv_issued_flops"])
        self.assertLess(full.stage_total_us - full.launch_sync_us, body)

    def test_sampled_stripes_have_a_full_value_width_counterpart(self):
        value_axis = self.dag.stages[0].active_axes[-2]
        width = self.dag.axis_map()[value_axis].extent
        points = set(generate_candidate_strategies(
            replace(self.decode, candidate_dags=[self.dag]), max_candidates_per_dag=128,
            wave_size=self.c550.quota.wave_size, available_units=self.c550.compute.units,
            shared_limit=self.c550.quota.max_shared_mem_per_block_bytes,
        ))
        narrow = [point for point in points if point.tile_dict()[value_axis] < width]
        self.assertTrue(narrow)
        for point in narrow:
            tiles = tuple((axis, width if axis == value_axis else size) for axis, size in point.tile_sizes)
            wide = replace(point, tile_sizes=tiles)
            # Deeper cooperative windows require their full KV tile to fit.
            legal, _, _, _ = check_constraints_and_occupancy(self.decode, self.dag, wide, self.c550)
            if legal:
                self.assertTrue(wide in points, wide.short_summary())

    def test_causal_prefill_uses_all_native_row_and_column_fragment_owners(self):
        c600 = HardwareProfile.load_json(str(PROFILES / "c600_xcore1600_profile.json"))
        hopper = build_hardware_profile_from_calibrator_json({
            "device_meta": {"name": "NVIDIA H200", "compute_capability": "9.0a", "sm_count": 132, "warp_size": 32}
        })
        for profile in (self.c550, c600, hopper):
            with self.subTest(profile=profile.profile_id):
                spec, dag = online(*contract(batch=3, heads=(6, 3, 3), lengths=(67, 81), widths=(48, 80),
                                             causal=True), wave=profile.quota.wave_size)
                point = StrategyPoint(dag.dag_id, tuple(zip(dag.stages[0].active_axes, (1, 2, 32, 16, 16))),
                                      256, movement_engine=MovementEngine.LDG_STS,
                                      mul_dtype=DType.BF16, vector_width_bytes=8)
                _, work = self.price(spec, dag, profile, point)
                panel = work["shared_panel_attention_service"]
                m, n, _ = profile.compute.units["mma_bf16"].mma_tile_mnk
                owners = min(256 // profile.quota.wave_size, ceil(64 / m) * ceil(16 / n))
                self.assertEqual(work["matrix_rows_per_tile"], 64)
                self.assertEqual(panel["qk_fragment_owners_per_cta"], owners)
                self.assertEqual(panel["pv_fragment_owners_per_cta"], owners)
                self.assertEqual(panel["panels_on_longest_partition"], ceil(67 / 16))
                self.assertGreater(panel["service_us"], 0)

    def test_causal_tail_and_cross_wave_score_partials(self):
        # Four GQA heads share a KV panel. Each row of the 4x128 score
        # tile uses two waves; the CTA's two owners visit eight wave jobs.
        spec, dag = online(*contract(batch=1, heads=(4, 1, 1), lengths=(131, 147),
                                     widths=(16, 24), causal=True))
        point = StrategyPoint(dag.dag_id, tuple(zip(dag.stages[0].active_axes, (1, 4, 1, 16, 128))),
                              128, movement_engine=MovementEngine.LDG_STS, mul_dtype=DType.BF16,
                              split_k=2, reduction_policy=ReductionPolicy.SPLIT_K_DETERMINISTIC)
        _, work = self.price(spec, dag, self.c550, point)
        panel = work["shared_panel_attention_service"]
        self.assertEqual(panel["softmax_owners_per_cta"], 2)
        self.assertEqual(panel["softmax_wave_jobs_per_panel"], 8)
        self.assertEqual(panel["softmax_cross_wave_merge_levels"], 1)
        self.assertEqual(panel["softmax_cross_wave_barriers_per_panel"], 2)
        self.assertEqual(panel["softmax_wave_partials_per_tree"], 8)
        self.assertEqual(panel["cta_barriers_per_panel"], 5)
        chip = {"K": 0, "V": 0}
        for query in range(131):
            for start in range(0, query + 1, 128):
                live = min(128, query + 1 - start)
                for columns in (16, 8):
                    chip["K"] += ceil(live * 16 * 2 / (64 * 16))
                    chip["V"] += ceil(live * columns * 2 / (64 * 16))
        self.assertEqual(panel["chip_kv_wave_requests"], chip)


class MaterializedRowPhysics(unittest.TestCase):
    source = """def normalize(signal, residual, gain):
    dist.all_reduce(signal)
    lanes = signal.float() + residual.float()
    scale = torch.rsqrt((lanes * lanes).mean(-1, keepdim=True) + 1e-6)
    return (lanes * scale * gain.float()).to(signal.dtype)
"""

    @staticmethod
    def operands(rows, columns):
        return {name: {"shape": [columns] if name == "gain" else [rows, columns], "dtype": "bf16"}
                for name in ("signal", "residual", "gain")}

    def test_collective_and_complete_row_are_separate_selected_launches(self):
        from perf_modeler.operator_entry import evaluate_source

        rows, columns = 512, 3584
        report = evaluate_source(self.source, self.operands(rows, columns), deployment={"world_size": 2})
        selected = report["selected"]
        comm, row = selected["stages"]
        comm_launch, row_launch = selected["launches"]
        self.assertEqual(tuple(comm_launch["stages"]), (comm["stage_id"],))
        self.assertEqual(tuple(row_launch["stages"]), (row["stage_id"],))
        self.assertEqual(dict(row_launch["strategy"]["tile_sizes"]), {"rows": 1, "columns": columns})
        self.assertEqual(row_launch["occupancy"]["grid_blocks"], rows)
        self.assertEqual(row["grid_blocks"], rows)
        self.assertEqual(row["wave_reduction"]["panels_per_row"], 1)
        self.assertEqual(row["work_by_unit"]["cvt"], 4 * rows * columns)
        self.assertEqual(comm["primitive_ids"] + row["primitive_ids"], [op["id"] for op in report["primitive_contracts"]])
        self.assertAlmostEqual(report["device_body_us"], comm["comm_net_us"] + row["stage_total_us"] - row["launch_sync_us"], places=3)

    def test_pointwise_prefix_keeps_its_grid_and_buffers_before_transport(self):
        from perf_modeler.operator_entry import evaluate_source

        rows, columns = 43, 1009
        code = self.source.replace("dist.all_reduce(signal)", "scaled = signal * 0.5\n    dist.all_reduce(scaled)")
        code = code.replace("lanes = signal.float()", "lanes = scaled.float()")
        report = evaluate_source(code, self.operands(rows, columns), deployment={"world_size": 2},
                                 include_kernel_spec=True)
        selected = report["selected"]
        candidates = report["kernel_spec"]["candidate_dags"]
        eager = next(d for d in candidates if d["is_framework_baseline"])
        composed = next(d for d in candidates if d["dag_id"] == selected["dag"])
        self.assertEqual(composed["stages"][:2], eager["stages"][:2])
        self.assertEqual(composed["edges"][0], eager["edges"][0])
        producer, transport, row = composed["stages"]
        input_edge = composed["edges"][1]
        self.assertEqual((input_edge["src_stage_id"], input_edge["dst_stage_id"]),
                         (transport["stage_id"], row["stage_id"]))
        self.assertEqual(input_edge["consumer_layout"], eager["edges"][1]["consumer_layout"])
        self.assertEqual(input_edge["indexed_axes"], row["active_axes"])
        eager_axes = {a["name"]: a for a in eager["axes"]}
        for axis in composed["axes"]:
            if axis["name"] in producer["active_axes"]:
                self.assertEqual(axis, eager_axes[axis["name"]])
        scale_stage, comm_stage, row_stage = selected["stages"]
        self.assertIsNone(scale_stage["wave_reduction"])
        self.assertGreater(comm_stage["comm_net_us"], 0)
        self.assertEqual(row_stage["wave_reduction"]["columns"], columns)
        scale_launch, _, row_launch = selected["launches"]
        self.assertEqual(scale_stage["grid_blocks"], scale_launch["occupancy"]["grid_blocks"])
        self.assertEqual(row_stage["grid_blocks"], rows)
        self.assertEqual(dict(row_launch["strategy"]["tile_sizes"]), {"rows": 1, "columns": columns})

    def test_materialized_peer_and_dma_on_an_unseen_row_shape(self):
        from perf_modeler.core.engine import PerfModelingPlatform
        from perf_modeler.core.materialized_launches import local_resources, serial_compute_groups
        from perf_modeler.extractor import extract_kernel_spec
        from perf_modeler.extractor.source_reader import read_tensor_function
        from perf_modeler.schemas.types import CommOrderPolicy, ExecutionMode, ResidencePolicy, StageKind

        rows, columns = 37, 773
        c550 = HardwareProfile.load_json(str(PROFILES / "c550_operator_profile.json"))
        c600 = HardwareProfile.load_json(str(PROFILES / "c600_xcore1600_profile.json"))
        h200 = build_hardware_profile_from_calibrator_json({
            "device_meta": {"name": "NVIDIA H200", "compute_capability": "9.0a", "sm_count": 132, "warp_size": 32}
        })
        for profile in (c550, c600, h200):
            for transfer in (StageKind.P2P_RDMA, StageKind.DMA_COPY):
                with self.subTest(profile=profile.profile_id, transfer=transfer):
                    code, inputs = self.source, self.operands(rows, columns)
                    if transfer == StageKind.DMA_COPY:
                        code = code.replace("residual, gain):", "residual, gain, incoming):")
                        code = code.replace("dist.all_reduce(signal)", "signal.copy_(incoming)")
                        inputs["incoming"] = inputs["signal"]
                    spec = extract_kernel_spec(read_tensor_function(code), inputs, deployment={"world_size": 2},
                                               execution_mode=ExecutionMode.STREAM_AMORTIZED, wave_size=profile.quota.wave_size)
                    dag = next(d for d in spec.candidate_dags if d.dag_id == "serial_row_epilogue")
                    transport, row = dag.stages
                    if transfer == StageKind.P2P_RDMA:
                        transport = replace(transport, kind=transfer, comm_primitive="p2p_uni")
                        dag = replace(dag, stages=[transport, row])
                    self.assertEqual(transport.kind, transfer)
                    edge, = dag.edges
                    self.assertEqual(edge.allowed_residences, (ResidencePolicy.MATERIALIZE_GLOBAL,))
                    self.assertEqual(edge.producer_layout, edge.consumer_layout)
                    self.assertEqual(edge.consumer_layout[0], (rows, columns))
                    spec = replace(spec, candidate_dags=[dag])
                    best = PerfModelingPlatform(profile).evaluate_kernel(spec).optimal_strategy
                    point = best.strategy
                    groups = serial_compute_groups(dag, point)
                    self.assertEqual(groups, ((transport.stage_id,), (row.stage_id,)))
                    self.assertFalse(serial_compute_groups(dag, replace(point, comm_pipeline_chunks=2)))
                    self.assertFalse(serial_compute_groups(dag, replace(point, comm_order_policy=CommOrderPolicy.COMPUTE_FIRST)))
                    resources = local_resources(spec, dag, point, profile, groups)[3]
                    self.assertEqual(resources[row.stage_id].grid_blocks, rows)
                    tiles = point.for_stage(row.stage_id).tile_dict()
                    self.assertEqual((tiles["rows"], tiles["columns"]), (1, columns))
                    network, compute = best.stage_breakdowns
                    self.assertGreater(network.comm_net_us, 0)
                    self.assertEqual(compute.grid_blocks, rows)

    def test_column_cast_is_owned_by_the_native_row_reduction(self):
        from perf_modeler.core.materialized_launches import bound_launches, search_materialized_launches
        from perf_modeler.core.stage_graph import compute_stage_grid_blocks, fused_row_owner
        from perf_modeler.extractor import extract_kernel_spec
        from perf_modeler.extractor.source_reader import read_tensor_function
        from perf_modeler.schemas.types import ExecutionMode, ResidencePolicy, StageKind

        code = """def normalize(signal, residual, gain):
    dist.all_reduce(signal)
    return F.rms_norm(signal.float() + residual.float(), (3584,), gain.float(), 1e-6).to(signal.dtype)
"""
        profile = HardwareProfile.load_json(str(PROFILES / "c550_operator_profile.json"))
        spec = extract_kernel_spec(read_tensor_function(code), self.operands(512, 3584),
                                   execution_mode=ExecutionMode.STREAM_AMORTIZED, deployment={"world_size": 2})
        dag = next(d for d in spec.candidate_dags if d.dag_id == "fused_kernel")
        base = StrategyPoint(dag.dag_id, tuple((a.name, a.tile_candidates[0]) for a in dag.axes), 256,
                             edge_residences=tuple((e.edge_id, e.allowed_residences[0]) for e in dag.edges),
                             mul_dtype=DType.FP32)
        selected, = search_materialized_launches(spec, dag, [base], profile, 32)
        groups = [group for group, _ in selected.launch_strategies]
        _, (_, _, local_dag, local) = bound_launches(spec, dag, selected, groups)
        reducer, = [s for s in local_dag.stages if s.kind == StageKind.REDUCTION_LOOP]
        cast, = [s for s in local_dag.stages if len(s.active_axes) == 1]
        edge, = [e for e in local_dag.edges if e.src_stage_id == cast.stage_id]
        self.assertEqual(local.residence_dict()[edge.edge_id], ResidencePolicy.REGISTER_RETAIN)
        self.assertEqual(fused_row_owner(local_dag, cast, local), reducer)
        self.assertEqual({compute_stage_grid_blocks(local_dag, s, local) for s in local_dag.stages}, {512})
        self.assertEqual(tuple(local.tile_dict()[axis] for axis in reducer.active_axes), (1, 3584))


class SubwaveTopKPhysics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles = (
            HardwareProfile.load_json(str(PROFILES / "c550_operator_profile.json")),
            HardwareProfile.load_json(str(PROFILES / "c600_xcore1600_profile.json")),
            build_hardware_profile_from_calibrator_json({
                "device_meta": {"name": "NVIDIA H200", "compute_capability": "9.0a",
                                "sm_count": 132, "warp_size": 32}}),
        )

    def price(self, profile, rows, columns, k, dtype="bf16", resident_blocks=None, expression=None):
        from perf_modeler.core.row_topk_service import row_topk_service
        from perf_modeler.extractor import extract_kernel_spec
        from perf_modeler.extractor.source_reader import read_tensor_function

        expr = expression or "arg.float().softmax(-1)"
        source = f"def f(arg): return torch.topk({expr}, {k})"
        spec = extract_kernel_spec(read_tensor_function(source), {"arg": {"shape": [rows, columns], "dtype": dtype}},
                                   wave_size=profile.quota.wave_size)
        dag = next(d for d in spec.candidate_dags if d.dag_id == "row_resident_topk")
        point = next(p for p in generate_candidate_strategies(
            replace(spec, candidate_dags=[dag]), wave_size=profile.quota.wave_size)
                     if p.block_threads == 64)
        ok, reason, _, occ = check_constraints_and_occupancy(spec, dag, point, profile)
        self.assertTrue(ok, reason)
        if resident_blocks is not None:
            occ = replace(occ, blocks_per_cu_residency=resident_blocks)
        program = spec.tags["row_resident_topk"]
        result = row_topk_service(program, point, occ, profile)
        self.assertEqual(occ.grid_blocks, result["effective_grid_blocks"])
        self.assertEqual(program["selection_elem_bytes"], 4)
        return result

    def test_packed_softmax_order_register_scan_and_both_result_stores(self):
        for profile in self.profiles:
            with self.subTest(profile=profile.profile_id):
                rows, columns, k = 275, 63, 7
                low = self.price(profile, rows, columns, k)
                wide = self.price(profile, rows, columns, k, dtype="fp32")
                elems = ceil(columns / low["group_lanes"])
                self.assertEqual((low["ordering_key_bytes"], low["shfls_per_hop"]), (2, 1))
                self.assertEqual(wide["shfls_per_hop"], 2)
                self.assertEqual((low["slot_compares_per_pick"], low["slot_selects_per_pick"]), (elems, 2 * elems))
                row_wave = profile.quota.wave_size // low["group_lanes"]
                self.assertEqual(low["predicated_wave_store_requests"], 2 * k * ceil(rows / row_wave))
                self.assertEqual(low["scalar_stores"], 2 * rows * k)
                self.assertGreater(low["strided_store_service_us"], 0)
                self.assertEqual(low["store_completion_us_per_cohort"], profile.memory.hbm_zero_load_latency_ns / 1000)

    def test_tails_require_another_residency_cohort_and_single_slots_are_immediate(self):
        for profile in self.profiles:
            with self.subTest(profile=profile.profile_id):
                # Each 64-thread CTA holds four 16-lane rows. One extra row
                # beyond exactly two CTAs/CU needs a third CTA on the busiest CU.
                limit = 2 * profile.quota.cu_count * 4
                before = self.price(profile, limit, 13, 3, resident_blocks=2)
                after = self.price(profile, limit + 1, 13, 3, resident_blocks=2)
                self.assertEqual((before["residency_cohorts"], after["residency_cohorts"]), (1, 2))
                self.assertEqual(after["slot_compares_per_pick"] + after["slot_selects_per_pick"], 0)
                self.assertGreater(after["dependent_path_us"], before["dependent_path_us"])

    def test_key_tracks_the_actual_selection_input(self):
        profile = self.profiles[0]
        changed = self.price(profile, 7, 64, 6, expression="arg.float().softmax(-1).sin()")
        self.assertEqual(changed["shfls_per_hop"], 2)
        wide_logits = self.price(profile, 7, 64, 6, expression="(arg.float() * 2).softmax(-1)")
        self.assertEqual(wide_logits["ordering_key_bytes"], 4)


class MatrixOwnerPhysics(unittest.TestCase):
    def price(self, profile, columns, tile_n, *, depth=512, tile_k=64, stages=2, slots=1, threads=256):
        from perf_modeler.extractor import extract_kernel_spec
        from perf_modeler.extractor.source_reader import read_tensor_function

        tensors = {key: {"shape": shape, "dtype": "bf16", "alignment_bytes": 128}
                   for key, shape in (("x", [5, depth]), ("w", [columns, depth]), ("bias", [columns]))}
        spec = extract_kernel_spec(read_tensor_function("def f(x,w,bias): return F.linear(x,w,bias)"),
                                   tensors, wave_size=profile.quota.wave_size)
        dag = spec.candidate_dags[0]
        mover = MovementEngine.BSM_DIRECT if profile.quota.supports_bsm_direct_copy else MovementEngine.LDG_STS
        point = StrategyPoint(dag.dag_id, tuple(zip((axis.name for axis in dag.axes), (5, tile_n, tile_k))),
                              threads, pipeline_stages=stages, panel_group_size=slots, wait_policy=WaitPolicy.DEFERRED,
                              movement_engine=mover, swizzle_mode=SwizzleMode.GLOBAL_SRC_XOR, mul_dtype=DType.BF16)
        ok, reason, detail, occ = check_constraints_and_occupancy(spec, dag, point, profile)
        self.assertTrue(ok, (reason, detail))
        _, _, priced = evaluate_strategy_cost(spec, dag, point, occ, profile)
        return priced[0].matrix_loop

    def test_fused_bias_uses_only_operand_panels_and_physical_owner_waves(self):
        profile = HardwareProfile.load_json(str(PROFILES / "c550_operator_profile.json"))
        narrow = self.price(profile, 3584, 16, depth=3584, tile_k=128, stages=4, threads=512)
        broad = self.price(profile, 3584, 32, depth=3584, tile_k=128, stages=2, threads=512)
        for ledger, owners, loading_waves in ((narrow, 1, 4), (broad, 2, 8)):
            self.assertEqual(ledger["mma_waves_per_cta"], owners)
            self.assertEqual(ledger["panel_load_waves_per_cta"], loading_waves)
            rates = ledger["global_load_issue_rate"]
            active_blocks = min(ledger["resident_blocks_on_busiest_cu"], ledger["grid_blocks"] / profile.quota.cu_count)
            self.assertEqual(rates["resident_waves_per_active_cu"], loading_waves * active_blocks)
            self.assertEqual(rates["operand_rates"]["x"]["16"]["resident_waves_per_active_cu"], 2 * active_blocks)
            self.assertEqual(len(ledger["packed_global_wave_loads_per_operand"]), 2)
            self.assertGreater(ledger["producer_cohort_service"]["grid_service_us"], 0)
            operand = ledger["shared_operand_issue"]
            self.assertEqual(operand["one_cta_issue_fraction"], owners / profile.quota.subcores_per_cu)
            group = ledger["panel_group_service"]
            self.assertGreaterEqual(group["grid_service_us"], group["one_cta_us"])
        self.assertEqual(narrow["mma_wave_instructions"], broad["mma_wave_instructions"])

    def test_sparse_grid_prices_issuing_waves_per_operand_and_bank_endpoints(self):
        profile = HardwareProfile.load_json(str(PROFILES / "c550_operator_profile.json"))
        # Five complete and one short K panel in a three-group, two-bank pipeline.
        work = self.price(profile, 128, 16, depth=352, tile_k=64, stages=4, slots=2, threads=512)
        rates = work["global_load_issue_rate"]
        self.assertEqual(rates["active_cu_fraction"], 8 / profile.quota.cu_count)
        self.assertEqual(rates["resident_waves_per_active_cu"], 2)
        self.assertEqual(rates["operand_rates"]["x"]["16"]["waves_per_cta"], 1)
        g = work["panel_group_service"]
        self.assertAlmostEqual(g["first_group_producer_us"], g["producer_baseline_us"] * 2 / 5)
        self.assertGreater(g["last_group_consumer_us"], 0)
        self.assertGreaterEqual(g["grid_service_us"], g["grid_producer_service_us"] + g["last_group_consumer_us"])

    def test_dependent_handoff_and_bank_retirement_include_the_last_cohort(self):
        measured = HardwareProfile.load_json(str(PROFILES / "c550_operator_profile.json"))
        profile = replace(measured, quota=replace(measured.quota, max_blocks_per_cu=2))
        blocks = 4 * profile.quota.cu_count + 1
        ledger = self.price(profile, blocks * 16, 16, slots=2)
        group = ledger["panel_group_service"]
        handoff = ledger["bsm_dependent_handoff"]
        self.assertEqual(ledger["tail_cohort_blocks"], 1)
        self.assertEqual(group["residency_cohorts"], 3)
        self.assertEqual(handoff["residency_cohorts"], 3)
        windows = ledger["producer_schedule"]["cta_ready_waits"]
        self.assertAlmostEqual(handoff["grid_handoff_us"], handoff["applied_mean_ns"] * windows * 3 / 1000)
        self.assertGreaterEqual(group["grid_service_us"], 3 * group["one_cta_us"])

    def test_owner_and_residency_geometry_without_matrix_probes(self):
        c600 = HardwareProfile.load_json(str(PROFILES / "c600_xcore1600_profile.json"))
        hopper = build_hardware_profile_from_calibrator_json({
            "device_meta": {"name": "NVIDIA H200", "compute_capability": "9.0a", "sm_count": 132, "warp_size": 32}
        })
        for hardware in (c600, hopper):
            with self.subTest(profile=hardware.profile_id):
                profile = replace(hardware, quota=replace(hardware.quota, max_blocks_per_cu=2))
                atom_m, atom_n, _ = profile.compute.units["mma_bf16"].mma_tile_mnk
                columns = 16 * (4 * profile.quota.cu_count + 1)
                ledger = self.price(profile, columns, 16)
                self.assertEqual(ledger["mma_waves_per_cta"],
                                 min(256 // profile.quota.wave_size, ceil(5 / atom_m) * ceil(16 / atom_n)))
                self.assertEqual(ledger["residency_cohorts_on_busiest_cu"], 3)
                self.assertEqual(ledger["tail_cohort_blocks"], 1)
                self.assertNotIn("producer_cohort_service", ledger)

