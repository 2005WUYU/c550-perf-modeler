import unittest

from scripts.vllm_pool_comparison import compare_pools


class PoolComparisonTest(unittest.TestCase):
    def test_paired_references_threshold_and_missing_forecasts(self):
        def row(key, p, native):
            return dict(id=key, op="gather", calls=3, current_us=p,
                        native_us=native, fixed_reference_us=200)
        previous = [row("a", 100, 90), row("b", None, 100), row("c", 215, 200)]
        current = [row("c", 220, 200), row("b", 115, 100), row("a", None, 100)]
        result = compare_pools(previous, current)
        overall = result["native"]["overall"]
        self.assertEqual((overall["total"], overall["calls"], overall["unpriced"]), (3,9,1))
        self.assertEqual((overall["previous"],overall["current"],overall["retained"]), (2,2,1))
        self.assertEqual((overall["entered"],overall["exited"],overall["changed_references"]), (1,1,1))
        self.assertEqual(overall["median_abs_us"],17.5)
        self.assertEqual(result["fixed"]["operators"]["gather"]["current"],1)
