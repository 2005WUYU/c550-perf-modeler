import unittest
from pathlib import Path

from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.profile_schema import HardwareProfile


class TransientProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = HardwareProfile.load_json(str(Path(__file__).resolve().parents[2] / "profiles/c550_operator_profile.json"))

    def test_activity_window_is_one_total_or_one_increment(self):
        profile = self.profile
        row, = profile.transient_observations("panel_handoff", block_threads=64, grid_ctas=1,
                                              cache_preparation="pre_read", panels=4)
        conditions = row["conditions"]
        self.assertEqual(profile.transient_activity_us("panel_handoff", conditions, "combined"),
                         row["activity_median_us"]["combined"])
        self.assertEqual(profile.transient_activity_us("panel_handoff", conditions, "combined", relative_to="barrier"), None)
        self.assertEqual(profile.transient_activity_us("panel_handoff", conditions, "combined", relative_to="scaffold"),
                         row["paired_delta_us"]["combined - scaffold"])
        self.assertIsNone(profile.transient_activity_us("panel_handoff", {**conditions, "outstanding_panels":2}, "combined"))

    def test_wave_pricing_uses_exact_or_bounded_grid_interpolation_once(self):
        profile = self.profile
        measured, = profile.transient_observations("native_activity", block_threads=512, grid_ctas=149)
        self.assertEqual(profile.native_activity_envelope(512,149)["estimate_us"], measured["activity_median_us"]["empty"])
        observed = profile.native_activity_envelope(256,75)
        self.assertEqual(observed["source"], "interpolated_between_measured_grids")
        (lo, a), (hi, b) = observed["observations"]
        self.assertAlmostEqual(observed["estimate_us"], a+(b-a)*(75-lo)/(hi-lo))
        result = evaluate_source("def f(x):\n    return x.mean(-1)", {"x":{"shape":[20,77], "dtype":"fp32"}})
        wave = result["selected"]["stages"][0]["wave_reduction"]
        self.assertEqual(wave["empty_activity_observation"]["estimate_us"], wave["empty_kernel_body_us"])
        self.assertAlmostEqual(wave["body_us"], wave["empty_kernel_body_us"]+wave["in_kernel_service_us"])

    def test_profile_without_probe_does_not_inherit_c550_timings(self):
        raw = self.profile.to_dict()
        raw["supplement"] = None
        other = HardwareProfile.from_dict(raw)
        self.assertEqual(other.transient_observations("native_activity"), [])
        self.assertEqual(other.native_activity_envelope(512,149)["source"], "unmeasured")
        self.assertIsNone(other.transient_activity_us("panel_handoff", {}, "combined"))
