"""C550 sub-dword LSU service and partial CTA stripes."""
from dataclasses import replace
from math import prod
from pathlib import Path
import unittest

from perf_modeler.core.compute_model import evaluate_compute_waves_duration
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.cta_stripes import cta_stripe_phases
from perf_modeler.core.engine import PerfModelingPlatform
from perf_modeler.core.memory_model import evaluate_memory_subsystem_duration
from perf_modeler.core.memory_traffic import compute_stage_traffic
from perf_modeler.core.stage_graph import resolve_stage_axes
from perf_modeler.schemas.kernel_schema import (
    AlgorithmicDAG, AxisSpec, KernelSpec, NumericalContract, StageNode, StageOpCounts, StrategyPoint,
    TensorAccessSpec, TensorContract, TensorEdge,
)
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import AxisRole, Difficulty, Domain, DType, ReductionPolicy, ResidencePolicy, StageKind
from perf_modeler.tests.test_round_99000_round5_prep_physics import serial_sweep


class SubDwordCoalescing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[2] / "profiles/c550_operator_profile.json"
        cls.profile = HardwareProfile.load_json(str(path))

    def stream_estimates(self, profile, input_dtype=DType.BF16, prefix=""):
        q = profile.quota
        threads = 4 * q.wave_size
        columns = threads * 8
        spec, dag, _ = serial_sweep(7 * q.cu_count, 7, columns, columns, threads, 16, prefix)
        row, step, col = dag.axes
        plan = replace(dag, axes=[row, replace(step, tile_candidates=(step.extent,)),
                                  replace(col, tile_candidates=(columns // 4, columns))],
                       block_threads_candidates=(threads,), vector_width_bytes_candidates=(2, 4, 16),
                       mul_dtype_candidates=(DType.FP32,), acc_dtype_candidates=(DType.FP32,))
        a, b, weight, output = spec.tensors
        spec = replace(spec, candidate_dags=[plan],
                       tensors=[replace(a, dtype=input_dtype), replace(b, dtype=input_dtype), weight, output])
        report = PerfModelingPlatform(profile, top_k_limit=6).evaluate_kernel(spec)
        estimates = {}
        for entry in report.top_k_equivalent_cluster:
            point = entry.strategy
            stage, = entry.stage_breakdowns
            key = (point.tile_dict()[col.name], point.vector_width_bytes)
            estimates[key] = (entry.predicted_latency_us, stage.effective_hbm_bw_gbs)
        self.assertEqual(len(estimates), 6)
        return estimates

    def test_dual_stream_schedule_order_survives_identifier_renaming(self):
        estimates = self.stream_estimates(self.profile)
        self.assertEqual(estimates, self.stream_estimates(self.profile, prefix="renamed_"))
        columns = 32 * self.profile.quota.wave_size
        wide, _ = estimates[columns, 16]
        narrow, _ = estimates[columns // 4, 4]
        halfword, _ = estimates[columns, 2]
        self.assertLess(wide, narrow)
        self.assertLess(narrow, halfword)

    def test_independent_flat_packets_share_hbm_but_pay_copy_and_ldg_service(self):
        profile = self.profile
        threads = 4 * profile.quota.wave_size
        points = 32 * profile.quota.cu_count * threads
        axis = AxisSpec("index", points, AxisRole.PARALLEL, (threads, 2 * threads))
        inputs = [TensorContract(name, (points,), DType.BF16) for name in ("left", "middle", "right")]
        output = TensorContract("result", (points,), DType.BF16, role="output")
        axes = (axis.name,)
        accesses = [TensorAccessSpec(t.name, "read", axes) for t in inputs]
        stage = StageNode("apply", "", StageKind.SIMT_LOOP, axes, StageOpCounts({"valu_f32": 2}),
                          [*accesses, TensorAccessSpec(output.name, "write", axes)])
        dag = AlgorithmicDAG("add", "", "", [axis], [stage], block_threads_candidates=(threads,),
                             vector_width_bytes_candidates=(2,), mul_dtype_candidates=(DType.FP32,))
        spec = KernelSpec("flat_sum", "", Domain.AIGC, Difficulty.SIMPLE, "", "", [*inputs, output], [dag],
                          NumericalContract(DType.FP32, DType.FP32))

        def bandwidth(hw):
            report = PerfModelingPlatform(hw, top_k_limit=2).evaluate_kernel(spec)
            return {entry.strategy.tile_dict()[axis.name] // threads: entry.stage_breakdowns[0].effective_hbm_bw_gbs
                    for entry in report.top_k_equivalent_cluster}

        baseline = bandwidth(profile)
        self.assertGreater(baseline[2], baseline[1])
        lut = {key: rate / 2 if key.startswith("2__") else rate
               for key, rate in profile.memory.width_alignment_retention_lut.items()}
        narrow_copy = bandwidth(replace(profile, memory=replace(profile.memory, width_alignment_retention_lut=lut)))
        self.assertAlmostEqual(narrow_copy[1], baseline[1] / 2, delta=0.01)
        self.assertLess(narrow_copy[2], baseline[2])
        self.assertGreater(narrow_copy[2], narrow_copy[1])

        issue = profile.compute.matrix_load_issue
        rates = issue["requests_per_us"]
        halfword = {waves: rate / 4 for waves, rate in rates["ldg"]["2"].items()}
        issue = {**issue, "requests_per_us": {**rates, "ldg": {**rates["ldg"], "2": halfword}}}
        narrow_ldg = bandwidth(replace(profile, compute=replace(profile.compute, matrix_load_issue=issue)))
        self.assertLess(narrow_ldg[2], narrow_copy[2])

    def test_halfword_calibration_affects_reads_and_stores_by_lane_width(self):
        memory = self.profile.memory
        lut = {key: rate / 2 if key.startswith("2__") else rate
               for key, rate in memory.width_alignment_retention_lut.items()}
        slower = replace(self.profile, memory=replace(memory, width_alignment_retention_lut=lut))
        columns = 32 * self.profile.quota.wave_size
        for dtype in (DType.BF16, DType.FP32):
            with self.subTest(input_dtype=dtype):
                before = self.stream_estimates(self.profile, dtype)
                after = self.stream_estimates(slower, dtype)
                self.assertEqual(before[columns, 4], after[columns, 4])
                latency, bw = before[columns, 2]
                slow_latency, slow_bw = after[columns, 2]
                self.assertGreater(slow_latency, latency)
                if dtype == DType.BF16:
                    # Both directions use halfword lanes. Reported bandwidth is rounded to 0.01 GB/s.
                    self.assertAlmostEqual(slow_bw, bw / 2, delta=0.01)
                else:
                    # The FP32 loads retain their dword rate. Only the BF16 store slows down.
                    self.assertGreater(slow_bw, bw / 2)
                    self.assertLess(slow_bw, bw)


class CtaStripePhases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[2] / "profiles/c550_operator_profile.json"
        cls.profile = HardwareProfile.load_json(str(path))
        cls.wave = cls.profile.quota.wave_size
        cls.threads = 4 * cls.wave

    def row_program(self, columns, prefix=""):
        rows = 3 * self.profile.quota.cu_count
        row, col, x, y, out, fold, apply, edge = [prefix + s for s in
            ("r", "c", "x", "y", "out", "fold", "apply", "row_value")]
        domain = (row, col)
        tensors = [TensorContract(name, (rows, columns), DType.BF16) for name in (x, y)]
        tensors.append(TensorContract(out, (rows, columns), DType.BF16, role="output"))
        producer = StageNode(fold, "", StageKind.REDUCTION_LOOP, domain,
                             StageOpCounts({"sfu_exp2": 1, "sfu_rcp": 1, "vfma_f32": 2}),
                             [TensorAccessSpec(name, "read", domain) for name in (x, y)],
                             reduction_axes=(col,))
        consumer = StageNode(apply, "", StageKind.SIMT_LOOP, domain, StageOpCounts({"valu_f32": 1}),
                             [TensorAccessSpec(out, "write", domain)], reduction_axes=())
        keep = ResidencePolicy.REGISTER_RETAIN
        axes = [AxisSpec(row, rows, AxisRole.PARALLEL, (1,)),
                AxisSpec(col, columns, AxisRole.REDUCTION, (columns,))]
        dag = AlgorithmicDAG(prefix + "graph", "", "", axes, [producer, consumer],
                             [TensorEdge(edge, fold, apply, (row,), DType.FP32, allowed_residences=(keep,))],
                             block_threads_candidates=(self.threads,), vector_width_bytes_candidates=(4, 8),
                             mul_dtype_candidates=(DType.FP32,), acc_dtype_candidates=(DType.FP32,))
        spec = KernelSpec(prefix + "op", "", Domain.AIGC, Difficulty.SIMPLE, prefix + "cfg", "",
                          tensors, [dag], NumericalContract(DType.FP32, DType.FP32))
        point = StrategyPoint(dag.dag_id, ((row, 1), (col, columns)), self.threads, vector_width_bytes=8,
                              mul_dtype=DType.FP32, edge_residences=((edge, keep),))
        return spec, dag, point

    def producer_services(self, columns):
        spec, dag, point = self.row_program(columns)
        stage = dag.stages[0]
        profile = self.profile
        valid, reason, detail, occ = check_constraints_and_occupancy(spec, dag, point, profile)
        self.assertTrue(valid, (reason, detail))
        par, red = resolve_stage_axes(dag, stage, point)
        common = dict(spec=spec, dag=dag, stage=stage, strategy=point, occ=occ, profile=profile)
        axes = dict(par_axes=par, red_axes=red, par_vol=prod(a.extent for a in par),
                    red_vol=prod(a.extent for a in red), token_chunk_mult=1)
        traffic, _ = compute_stage_traffic(**common, **axes, split_merge_already_settled=False)
        clock = profile.quota.active_clock_mhz_burst / 1000
        mem = evaluate_memory_subsystem_duration(**common, traffic=traffic, clk_ghz=clock)
        comp = evaluate_compute_waves_duration(**common, **axes, traffic=traffic, mem_res=mem,
                                               is_sustained=False, clk_ghz=clock)
        return spec, dag, point, traffic, mem, comp

    def test_multiple_full_stripes_and_partial_last_wave(self):
        # Two complete CTA trips plus one full wave and a quarter of a second wave.
        packet = 4
        tail_lanes = self.wave + self.wave // 4
        columns = (2 * self.threads + tail_lanes) * packet
        _, _, _, _, mem, comp = self.producer_services(columns)
        full, tail = mem.stripe_phases
        self.assertEqual((full.trips, full.lanes), (2, self.threads))
        self.assertEqual((tail.trips, tail.lanes, tail.packet_elements), (1, tail_lanes, packet))
        self.assertAlmostEqual(tail.work_fraction, tail_lanes * packet / columns)
        self.assertAlmostEqual(full.work_fraction + tail.work_fraction, 1)
        # Compare service per unit of logical work; the full phase has more issuers.
        for total, terminal in ((mem.t_mem_net_us, mem.tail_memory_us),
                                (comp.t_comp_net_us, comp.tail_compute_us)):
            self.assertGreater(terminal / tail.work_fraction, (total - terminal) / full.work_fraction)
        self.assertGreater(comp.tail_drain_us, 0)

    def test_initial_partial_single_wave_staging_and_packet_width(self):
        packet = 4
        *_, mem, comp = self.producer_services(self.wave * packet)
        initial, = mem.stripe_phases
        self.assertEqual((initial.lanes, initial.work_fraction), (self.wave, 1))
        self.assertEqual(comp.tail_drain_us, 0)
        spec, dag, point, traffic, _, _ = self.producer_services((self.threads + self.threads // 2) * packet)
        stage = dag.stages[0]
        for plan, transfer in ((replace(point, block_threads=self.wave), traffic),
                               (point, replace(traffic, smem_stage_load_bytes=128)),
                               (replace(point, vector_width_bytes=4), replace(traffic, stage_vec_bytes=16))):
            with self.subTest(plan=plan, transfer=transfer.stage_vec_bytes):
                self.assertEqual(cta_stripe_phases(spec, dag, stage, plan, transfer, self.wave), ())
        *_, aligned, arithmetic = self.producer_services(3 * self.threads * packet)
        self.assertEqual(aligned.stripe_phases, ())
        self.assertEqual(arithmetic.tail_drain_us, 0)

    def test_same_work_and_renamed_edge_through_strategy_search(self):
        columns = (self.threads + self.threads // 2) * 4
        results = []
        for prefix in ("", "renamed_"):
            spec, _, _ = self.row_program(columns, prefix)
            report = PerfModelingPlatform(self.profile, top_k_limit=2).evaluate_kernel(spec)
            by_width = {e.strategy.vector_width_bytes: e for e in report.top_k_equivalent_cluster}
            self.assertEqual(set(by_width), {4, 8})
            narrow, wide = (by_width[w].stage_breakdowns for w in (4, 8))
            for left, right in zip(narrow, wide):
                self.assertEqual((left.hbm_bytes, left.l2_bytes, left.logical_flops, left.work_by_unit),
                                 (right.hbm_bytes, right.l2_bytes, right.logical_flops, right.work_by_unit))
                self.assertEqual(left.pipe_fill_drain_us, 0)
                self.assertGreater(right.pipe_fill_drain_us, 0)
            results.append([(by_width[w].predicted_latency_us,
                             [(s.comp_net_us, s.mem_net_us, s.pipe_fill_drain_us, s.stage_total_us)
                              for s in by_width[w].stage_breakdowns]) for w in (4, 8)])
        self.assertEqual(*results)

    def test_reduction_stripes_follow_the_owned_split(self):
        packet = 4
        columns = 3 * self.threads * packet
        spec, dag, point, traffic, original, _ = self.producer_services(columns)
        self.assertEqual(original.stripe_phases, ())
        split = replace(point, reduction_policy=ReductionPolicy.SPLIT_K_DETERMINISTIC, split_k=2)
        full, tail = cta_stripe_phases(spec, dag, dag.stages[0], split, traffic, self.wave)
        self.assertEqual((full.trips, full.lanes, tail.lanes), (1, self.threads, self.threads // 2))
        self.assertAlmostEqual(tail.work_fraction, 1 / 3)

    def test_split_merge_epilogue_uses_its_already_priced_launch(self):
        spec, dag, point = self.row_program(3 * self.threads * 4)
        source, = dag.edges
        replay = ResidencePolicy.REREAD_SOURCE
        dag = replace(dag, edges=[replace(source, allowed_residences=(replay,))])
        spec = replace(spec, candidate_dags=[dag])
        point = replace(point, split_k=2, reduction_policy=ReductionPolicy.SPLIT_K_DETERMINISTIC,
                        edge_residences=((source.edge_id, replay),))
        valid, reason, detail, occ = check_constraints_and_occupancy(spec, dag, point, self.profile)
        self.assertTrue(valid, (reason, detail))
        _, _, (reducer, epilogue) = evaluate_strategy_cost(spec, dag, point, occ, self.profile)
        self.assertEqual((reducer.device_kernel_launches, epilogue.device_kernel_launches), (2, 0))
        self.assertEqual(epilogue.launch_sync_us, 0)
