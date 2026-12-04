"""Deep shared rings use measured hardware geometry and price actual producer groups."""

from dataclasses import replace
from math import ceil
from pathlib import Path
import unittest

from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cooperative_panels import cooperative_panel_candidates
from perf_modeler.core.matrix_issue import panel_group_service, single_bank_chain_cost
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import ExecutionMode, MovementEngine, WaitPolicy

ROOT = Path(__file__).resolve().parents[2]


class CooperativePanelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = HardwareProfile.load_json(str(ROOT / "profiles/c550_operator_profile.json"))
        source = read_tensor_function("def mm(a, b): return a @ b.T")
        cls.spec = extract_kernel_spec(
            source,
            {"a": {"shape": [512, 400], "dtype": "bf16"}, "b": {"shape": [768, 400], "dtype": "bf16"}},
            execution_mode=ExecutionMode.STREAM_AMORTIZED,
        )
        (cls.dag,) = cls.spec.candidate_dags
        shallow = replace(cls.dag, pipeline_stages_candidates=(1, 2))
        candidates = generate_candidate_strategies(
            replace(cls.spec, candidate_dags=[shallow]), available_units=cls.profile.compute.units
        )
        base = next(
            c
            for c in candidates
            if c.pipeline_stages == 2
            and c.movement_engine == MovementEngine.BSM_DIRECT
            and c.wait_policy == WaitPolicy.DEFERRED
            and c.vector_width_bytes == 16
        )
        cls.base = replace(
            base, tile_sizes=(("M0_512", 64), ("N1_768", 256), ("K2_400", 64)), block_threads=256
        )

    def test_balancing_preserves_output_area_and_four_full_panels_fit(self):
        points = cooperative_panel_candidates(self.dag, [self.base], self.profile.compute.units, 65536)
        fitting = replace(self.base, tile_sizes=(("M0_512", 64), ("N1_768", 64), ("K2_400", 64)))
        same_tile = cooperative_panel_candidates(self.dag, [fitting], self.profile.compute.units, 65536)
        self.assertIn(replace(fitting, panel_group_size=1), same_tile)
        balanced = [
            p for p in points if list(p.tile_dict().values()) == [128, 128, 32] and p.pipeline_stages == 4
        ]
        self.assertEqual({p.panel_group_size for p in balanced}, {1, 2})
        for p in balanced:
            ok, _, _, occ = check_constraints_and_occupancy(self.spec, self.dag, p, self.profile)
            self.assertTrue(ok)
            self.assertEqual(occ.shared_mem_bytes_per_block, 65536)
        smaller = cooperative_panel_candidates(self.dag, [self.base], self.profile.compute.units, 32768)
        self.assertTrue(
            any(list(p.tile_dict().values()) == [128, 128, 16] and p.pipeline_stages == 4 for p in smaller)
        )

    def test_wait_frequency_depends_on_issued_group_including_odd_tail(self):
        point = replace(
            self.base, tile_sizes=(("M0_512", 128), ("N1_768", 128), ("K2_400", 32)), pipeline_stages=4
        )
        ledgers = []
        for gr in (1, 2):
            local = replace(point, panel_group_size=gr)
            ok, _, why, occ = check_constraints_and_occupancy(self.spec, self.dag, local, self.profile)
            self.assertTrue(ok, why)
            _, _, stages = evaluate_strategy_cost(self.spec, self.dag, local, occ, self.profile)
            ledgers.append(stages[0].matrix_loop["producer_schedule"])
        self.assertEqual([s["shared_slots"] for s in ledgers], [4, 4])
        self.assertEqual([s["cta_ready_waits"] for s in ledgers], [13, ceil(13 / 2)])

    def test_two_slot_abstract_window_records_reuse_barrier_with_odd_tail(self):
        # K=400 leaves thirteen K32 panels. Seven readiness waits expose all
        # of them, and six distinct retirements protect the shared slots.
        point = replace(self.base, pipeline_stages=2, panel_group_size=None,
                        tile_sizes=(("M0_512", 64), ("N1_768", 64), ("K2_400", 32)))
        ok, _, _, occ = check_constraints_and_occupancy(self.spec, self.dag, point, self.profile)
        self.assertTrue(ok)
        _, _, stages = evaluate_strategy_cost(self.spec, self.dag, point, occ, self.profile)
        sched = stages[0].matrix_loop["producer_schedule"]
        self.assertEqual(sched, dict(shared_slots=2, panels_per_wait=2, cta_ready_waits=7,
                                     cta_release_barriers=6, schedule="single_bank_groups"))

    def test_single_bank_excludes_the_last_outstanding_mma_in_each_group(self):
        probe = {"by_cta_waves": {"4": {"empty_wait_ns_per_panel": 20.}}}
        cost = single_bank_chain_cost(probe, 4, 12, 120, 35, 5, 20, 1000.)
        self.assertEqual(cost["dependent_mma_edges"], 30)
        self.assertAlmostEqual(cost["one_cta_us"], 1.2 + .6)
        self.assertIsNone(single_bank_chain_cost(probe, 8, 12, 120, 35, 5, 20, 1000.))

    def test_only_the_reused_bank_serializes_operand_reads_with_its_next_producer(self):
        ledger = dict(wave_size=64, grid_blocks=104,
                      cache_line_footprint=dict(line_bytes=128, operands={"x":{"extra_row_phase_lines":[1040, 1040]}}),
                      shared_operand_issue=dict(one_cta_service_us=3.0))
        results = []
        for slots, mapping in ((2, "single_bank_groups"), (4, "double_buffered_groups")):
            ledger["producer_schedule"] = dict(panels_per_wait=2, shared_slots=slots, schedule=mapping)
            results.append(panel_group_service(ledger, self.profile, 8, 10, 220., 20., 1.0))
        single, double = results
        self.assertAlmostEqual(single["producer_baseline_us"], 2.)
        self.assertGreater(single["row_phase_service_us"], 0.)
        self.assertAlmostEqual(single["one_cta_us"], 5.)
        self.assertAlmostEqual(single["serial_producer_limit_us"], 2. + single["row_phase_service_us"])
        # Five two-panel groups take 0.4 us to fill the first producer bank
        # followed by the five 0.6 us consumer intervals.
        self.assertAlmostEqual(double["one_cta_us"], 3.4)
        old_issue_profile = dict(self.profile.compute.matrix_load_issue)
        old_issue_profile.pop("bsm_panel_line_service")
        old_profile = replace(self.profile, compute=replace(self.profile.compute, matrix_load_issue=old_issue_profile))
        self.assertIsNone(panel_group_service(ledger, old_profile, 8, 10, 220., 20., 1.0))
