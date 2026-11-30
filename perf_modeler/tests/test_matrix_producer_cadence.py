"""Grid-wide producer service preserves real panel reuse and wait frequency."""
import unittest
from types import SimpleNamespace

from perf_modeler.core.matrix_producer_cadence import _sample, panel_source_fraction, producer_cohort_service


class ProducerCadenceTest(unittest.TestCase):
    def test_archival_profile_without_any_matrix_load_probes(self):
        profile = SimpleNamespace(compute=SimpleNamespace(matrix_load_issue=None))
        self.assertIsNone(producer_cohort_service({},profile,16))

    def test_source_fraction_weights_shared_batched_operand(self):
        axes = [SimpleNamespace(name=k,extent=n) for k,n in (("B",3),("M",32),("N",64))]
        red = SimpleNamespace(name="K")
        operands = [
            ("A", [], {"B","M","K"}, ["K"], 2),
            ("W", [], {"N","K"}, ["K"], 2),
        ]
        # 3x2 different A panels share across the four N tiles. Only four W
        # panels, shared across both M tiles and all three batches.
        fraction = panel_source_fraction(operands,axes,red,{"B":1,"M":16,"N":16},1,
                                         {"A":{16:48},"W":{16:24}},24)
        self.assertAlmostEqual(fraction,(6*48 + 4*24)/(24*72))

    def test_lookup_interpolates_without_repeating_a_cohort_cost(self):
        axis = {"1":{"4":20., "8":36.},"2":{"4":24.,"8":40.}}
        self.assertEqual(_sample(axis,(1.5,6)),30.)
        self.assertIsNone(_sample(axis,(0.5,6)))
        self.assertIsNone(_sample(axis,(1.5,9)))

    def test_competing_resource_bound_uses_whole_grid_once(self):
        curve = {"8":{"8":{"1":{"2":400.,"32":700.}}}}
        table = dict(source="independent probe", wave_size=64, bytes_per_lane=16,
                     min_source_period=2,max_source_period=32,a_groups=[8,1],
                     ring_cadence_ns={"2/1":{"8":curve,"1":curve}})
        profile = SimpleNamespace(compute=SimpleNamespace(matrix_load_issue={"bsm_producer_cohorts":table}),
                                  quota=SimpleNamespace(cu_count=104))
        ledger = dict(wave_size=64,waves_per_cta=8, producer_schedule=dict(shared_slots=2,panels_per_wait=1),
                      grid_blocks=104, full_panel_bsm_wave_requests=8,k_iterations_per_cta=17,
                      cache_line_footprint={"operands":{"A":{"outer_stride_bytes":128}}},
                      distinct_panel_source_fraction=.2)
        cost = producer_cohort_service(ledger,profile,16)
        self.assertEqual(cost["grid_service_us"],8.8)
        ledger["producer_schedule"]["panels_per_wait"] = 2
        self.assertIsNone(producer_cohort_service(ledger,profile,16))
