"""Working lanes, packet liveness and HBM service on a calibrated C550."""
from dataclasses import replace
from math import prod
from pathlib import Path
import unittest

from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy, derive_stage_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.memory_model import evaluate_memory_subsystem_duration
from perf_modeler.core.memory_traffic import compute_stage_traffic
from perf_modeler.core.stage_graph import resolve_stage_axes
from perf_modeler.schemas.kernel_schema import (
    AlgorithmicDAG, AxisSpec, KernelSpec, StageNode, StageOpCounts,
    StrategyPoint, TensorAccessSpec, TensorContract, TensorEdge,
)
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import (
    AxisRole, Difficulty, Domain, DType, MovementEngine, ReductionPolicy, ResidencePolicy, StageKind,
)
from perf_modeler.tests.test_round_98996_gqa_physics import contract, online


def serial_sweep(rows, steps, width, tile, threads, vec, prefix=""):
    row, step, col, x, y, weight, out = [prefix + s for s in ("u", "v", "w", "x", "y", "a", "z")]
    domain = (row, step, col)
    tensors = [TensorContract(name, (rows, steps, width), DType.BF16) for name in (x, y)]
    tensors += [TensorContract(weight, (rows, steps), DType.FP32),
                TensorContract(out, (rows, width), DType.BF16, role="output")]
    stage = StageNode(prefix + "stage", "", StageKind.SIMT_LOOP, domain,
                      StageOpCounts({"sfu_exp2": 1, "sfu_rcp": 1, "vfma_f32": 2, "cvt": 2}),
                      [TensorAccessSpec(x, "read", domain), TensorAccessSpec(y, "read", domain),
                       TensorAccessSpec(weight, "read", (row, step)), TensorAccessSpec(out, "write", (row, col))],
                      reduction_axes=(step,))
    axes = [AxisSpec(row, rows, AxisRole.PARALLEL), AxisSpec(step, steps, AxisRole.REDUCTION),
            AxisSpec(col, width, AxisRole.PARALLEL)]
    dag = AlgorithmicDAG(prefix + "dag", "", "", axes, [stage])
    spec = KernelSpec(prefix + "op", "", Domain.AIGC, Difficulty.SIMPLE, prefix + "config", "", tensors, [dag])
    point = StrategyPoint(dag.dag_id, ((row, 1), (step, steps), (col, tile)), threads,
                          vector_width_bytes=vec, mul_dtype=DType.FP32)
    return spec, dag, point


class RoundFivePrepPhysics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        profile_path = Path(__file__).resolve().parents[2] / "profiles/c550_operator_profile.json"
        cls.profile = HardwareProfile.load_json(str(profile_path))

    def occupancy(self, spec, dag, point):
        valid, reason, detail, occ = check_constraints_and_occupancy(spec, dag, point, self.profile)
        self.assertTrue(valid, (reason, detail))
        return occ

    def memory(self, spec, dag, point, occ, profile):
        stage, = dag.stages
        par, red = resolve_stage_axes(dag, stage, point)
        args = dict(spec=spec, dag=dag, stage=stage, strategy=point, occ=occ, profile=profile)
        traffic, _ = compute_stage_traffic(**args, par_axes=par, red_axes=red,
                                           par_vol=prod(ax.extent for ax in par),
                                           red_vol=prod(ax.extent for ax in red),
                                           token_chunk_mult=1, split_merge_already_settled=False)
        return evaluate_memory_subsystem_duration(
            **args, traffic=traffic, clk_ghz=profile.quota.active_clock_mhz_burst / 1000)

    def test_serial_steps_do_not_fill_idle_waves(self):
        q = self.profile.quota
        tile = q.wave_size * 8  # Exactly one wave of eight-element BF16 packets.
        for steps in (3, 11):
            compute_by_block = []
            for launched_waves in (2, 4):
                spec, dag, point = serial_sweep(17, steps, tile * 3, tile, launched_waves * q.wave_size, 16)
                for vec in (4, 16):
                    with self.subTest(steps=steps, launched_waves=launched_waves, vec=vec):
                        plan = replace(point, vector_width_bytes=vec)
                        occ = self.occupancy(spec, dag, plan)
                        mem = self.memory(spec, dag, plan, occ, self.profile)
                        work_waves = min(launched_waves, 16 // vec)
                        self.assertEqual(occ.grid_blocks, 17 * 3)
                        self.assertEqual(occ.active_waves_per_cu, launched_waves)
                        self.assertEqual(mem.active_waves_chip, occ.grid_blocks * work_waves)
                        self.assertLessEqual(occ.blocks_per_cu_residency * launched_waves, q.max_waves_per_cu)
                _, _, (stage,) = evaluate_strategy_cost(
                    spec, dag, point, self.occupancy(spec, dag, point), self.profile)
                compute_by_block.append(stage.comp_net_us)
            # There is one CTA per active CU and one working wave per CTA for the wide plan.
            self.assertEqual(*compute_by_block)

    def test_live_packets_and_identifier_renaming(self):
        wave = self.profile.quota.wave_size
        results = []
        for prefix in ("", "renamed_"):
            by_width = []
            for vec in (4, 16):
                spec, dag, point = serial_sweep(157, 7, 24 * wave, 8 * wave, 2 * wave, vec, prefix)
                occ = self.occupancy(spec, dag, point)
                duration, _, (st,) = evaluate_strategy_cost(spec, dag, point, occ, self.profile)
                by_width.append((occ.live_registers_per_thread, duration, st.comp_net_us, st.mem_net_us,
                                 st.effective_hbm_bw_gbs, st.work_by_unit))
            # A wide packet adds six FP32 accumulators and six widened values per full-domain input.
            self.assertGreaterEqual(by_width[1][0] - by_width[0][0], 3 * (8 - 2))
            self.assertEqual(by_width[0][-1], by_width[1][-1])
            results.append(by_width)
        self.assertEqual(*results)

    def test_materialized_producer_preserves_packet_registers(self):
        wave = self.profile.quota.wave_size
        spec, dag, point = serial_sweep(137, 5, 24 * wave, 8 * wave, 2 * wave, 16)
        direct = self.occupancy(spec, dag, point)
        original, = dag.stages
        *loads, store = original.accesses
        producer = replace(original, accesses=loads)
        columns = store.indexed_axes
        bias = TensorContract("bias", (spec.tensors[-1].shape[-1],), DType.BF16)
        consumer = StageNode("apply", "", StageKind.SIMT_LOOP, columns, StageOpCounts({"valu_f32": 1}),
                             [TensorAccessSpec(bias.name, "read", columns[-1:]), store], reduction_axes=())
        residence = ResidencePolicy.MATERIALIZE_GLOBAL
        edge = TensorEdge("intermediate", producer.stage_id, consumer.stage_id, columns, DType.BF16,
                          allowed_residences=(residence,))
        graph = replace(dag, stages=[producer, consumer], edges=[edge])
        inputs = replace(spec, tensors=[*spec.tensors, bias], candidate_dags=[graph])
        plan = replace(point, edge_residences=((edge.edge_id, residence),))
        whole = self.occupancy(inputs, graph, plan)
        local = derive_stage_occupancy(graph, producer, plan, whole, self.profile, spec=inputs)
        self.assertEqual(local.live_registers_per_thread, direct.live_registers_per_thread)
        self.assertEqual(local.allocated_registers_per_thread, direct.allocated_registers_per_thread)

    def test_packet_scoreboard_requires_a_single_pass_and_dependent_full_streams(self):
        wave = self.profile.quota.wave_size
        spec, dag, point = serial_sweep(163, 7, 32 * wave, 8 * wave, 2 * wave, 16)
        stage, = dag.stages
        row, step, column = stage.active_axes

        def price(inputs=spec, body=stage, plan=point):
            graph = replace(dag, stages=[body])
            inputs = replace(inputs, candidate_dags=[graph])
            occ = self.occupancy(inputs, graph, plan)
            _, _, (priced,) = evaluate_strategy_cost(inputs, graph, plan, occ, self.profile)
            return priced

        single = price()
        self.assertGreater(single.pipe_fill_drain_us, 0)
        self.assertLessEqual(single.pipe_fill_drain_us, min(single.comp_net_us, single.mem_net_us))
        # A second independent output pass can issue while the first packet waits.
        multi = replace(point, tile_sizes=((row, 1), (step, 7), (column, 32 * wave)))
        self.assertEqual(price(plan=multi).pipe_fill_drain_us, 0)
        narrow = replace(point, tile_sizes=((row, 1), (step, 7), (column, 2 * wave)), vector_width_bytes=4)
        self.assertEqual(price(plan=narrow).pipe_fill_drain_us, 0)
        arithmetic = replace(stage, op_counts=StageOpCounts({"vfma_f32": 2, "cvt": 2}))
        self.assertEqual(price(body=arithmetic).pipe_fill_drain_us, 0)

        # Keep both source reads but project the second across the output lanes.
        first, second, scale, store = stage.accesses
        x, y, weights, out = spec.tensors
        broadcast = replace(stage, accesses=[first, replace(second, indexed_axes=(row, step)), scale, store])
        inputs = replace(spec, tensors=[x, replace(y, shape=y.shape[:2]), weights, out])
        self.assertEqual(price(inputs=inputs, body=broadcast).pipe_fill_drain_us, 0)

    def test_partial_residency_cohort_has_lower_mean_bandwidth(self):
        q = self.profile.quota
        tile = 8 * q.wave_size

        def bandwidth(rows):
            spec, dag, point = serial_sweep(rows, 7, tile, tile, 2 * q.wave_size, 16)
            occ = self.occupancy(spec, dag, point)
            mem = self.memory(spec, dag, point, occ, self.profile)
            return q.cu_count * occ.blocks_per_cu_residency, mem.eff_hbm_bw_reported_gbs

        capacity, _ = bandwidth(q.cu_count * q.max_blocks_per_cu)
        _, full = bandwidth(capacity)
        _, partial = bandwidth(capacity + q.cu_count)
        self.assertLess(partial, full)

    def test_aligned_read_only_gather_uses_directional_bandwidth(self):
        profile = self.profile
        q = profile.quota
        rows, picks, width = q.cu_count * 7, 32, q.wave_size * 4
        axes = [AxisSpec("r", rows, AxisRole.PARALLEL), AxisSpec("i", picks, AxisRole.REDUCTION),
                AxisSpec("d", width, AxisRole.PARALLEL)]
        stage = StageNode("lookup", "", StageKind.GATHER_SCATTER, ("r", "i", "d"),
                          accesses=[TensorAccessSpec("addresses", "read", ("r", "i")),
                                    TensorAccessSpec("values", "read", ("r", "i", "d"), is_indirect_gather=True)],
                          reduction_axes=("i",))
        dag = AlgorithmicDAG("g", "", "", axes, [stage])
        spec = KernelSpec("read_rows", "", Domain.SEARCH_REC, Difficulty.SIMPLE, "p", "",
                          [TensorContract("addresses", (rows, picks), DType.INT32),
                           TensorContract("values", (rows * picks * 2, width), DType.BF16)], [dag])
        plan = StrategyPoint(dag.dag_id, (("r", 1), ("i", picks), ("d", width)), q.wave_size)
        # Only the scalar 1R1W calibration changes. It cannot cap an aligned full-line row read.
        half_scalar = replace(profile, memory=replace(
            profile.memory, hbm_peak_bw_1r1w_scalar_gbs=profile.memory.hbm_peak_bw_1r1w_scalar_gbs / 2))
        rates = {}
        for vec in (4, 16):
            point = replace(plan, vector_width_bytes=vec)
            occ = self.occupancy(spec, dag, point)
            rates[vec] = self.memory(spec, dag, point, occ, profile).eff_hbm_bw_reported_gbs
            perturbed = self.memory(spec, dag, point, occ, half_scalar).eff_hbm_bw_reported_gbs
            self.assertAlmostEqual(rates[vec], perturbed)
        self.assertLess(rates[4], rates[16])

        addresses, values = spec.tensors
        unaligned = replace(spec, tensors=[addresses, replace(values, alignment_bytes=4)])
        point = replace(plan, vector_width_bytes=4)
        occ = self.occupancy(unaligned, dag, point)
        reference = self.memory(unaligned, dag, point, occ, profile)
        slower = self.memory(unaligned, dag, point, occ, half_scalar)
        self.assertLess(slower.eff_hbm_bw_reported_gbs, reference.eff_hbm_bw_reported_gbs)

    def test_single_buffer_attention_keeps_cohort_transfer_and_final_drain(self):
        q = self.profile.quota
        batch, groups, splits = q.cu_count // 6, 3, 2
        for panel_count in (1, 5):
            with self.subTest(panel_count=panel_count):
                length = 32 * panel_count * splits
                spec, dag = online(*contract(batch=batch, heads=(4 * groups, groups, groups),
                                             lengths=(1, length), widths=(96, 64)))
                tiles = tuple(zip(dag.stages[0].active_axes, (1, 4, 1, 64, 32)))
                point = StrategyPoint(dag.dag_id, tiles, 4 * q.wave_size, movement_engine=MovementEngine.LDG_STS,
                                      mul_dtype=DType.BF16, split_k=splits,
                                      reduction_policy=ReductionPolicy.SPLIT_K_DETERMINISTIC)
                occ = self.occupancy(spec, dag, point)
                _, _, (stage,) = evaluate_strategy_cost(spec, dag, point, occ, self.profile)
                panel = stage.matrix_loop["attention_issue"]["shared_panel_attention_service"]
                cohort, = panel["cohorts"]
                self.assertEqual(cohort["ctas_per_cu"], 1)
                self.assertEqual(cohort["grid_ctas"], batch * groups * splits)
                self.assertEqual(panel["panels_on_longest_partition"], panel_count)
                self.assertEqual(cohort["kv_hbm_bytes"], batch * groups * length * (96 + 64) * 2)
                hbm = cohort["kv_hbm_us_per_panel"]
                local_load = cohort["one_cta_kv_hbm_us_per_panel"]
                self.assertEqual(cohort["cu_kv_hbm_us_per_panel"], local_load)
                self.assertLess(local_load, hbm)
                # The last CTA pays the initial cohort queue once across its train.
                self.assertAlmostEqual(cohort["one_cta_dependency_us"] - cohort["local_train_us"], hbm - local_load)
                self.assertGreaterEqual(cohort["service_us"], panel_count * hbm + panel["one_cta_consumer_us"])
