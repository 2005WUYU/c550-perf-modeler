from dataclasses import replace
from pathlib import Path
import math
import unittest

from perf_modeler.calibration.math_library import tanh_library_profile
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.profile_schema import HardwareProfile


ROOT = Path(__file__).resolve().parents[2]


class MathLibraryService(unittest.TestCase):
    def test_independent_library_calibration_is_separate_from_hardware_strategy(self):
        profile = HardwareProfile.load_json(str(ROOT/'profiles/c550_operator_profile.json'))
        calibration = profile.compute.math_library_service
        self.assertEqual(calibration, tanh_library_profile(calibration['source']))
        plain = replace(profile, compute=replace(profile.compute, math_library_service=None))
        for shape in ([47, 389], [3, 17, 181]):
            source = 'def f(x):\n    return (x * 0.125).tanh()'
            args = {'x':{'shape':shape, 'dtype':'bf16'}}
            base = evaluate_source(source, args, profile=plain)
            with_service = evaluate_source(source, args, profile=profile)
            self.assertEqual(base['predicted_us'], with_service['predicted_us'])
            self.assertEqual(base['selected']['strategy'], with_service['selected']['strategy'])
            row, = [s['implementation_math_service'] for s in with_service['selected']['stages']
                    if s['implementation_math_service']]
            calls = math.prod(shape)
            self.assertEqual(row['semantic_evaluations'], calls)
            slow = min(p['marginal_evaluations_per_us'] for p in calibration['measurements'])
            self.assertAlmostEqual(row['saturated_marginal_service_us'][1], calls/slow)
