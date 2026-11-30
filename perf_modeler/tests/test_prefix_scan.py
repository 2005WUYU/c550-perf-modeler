"""Source-level scan contracts and their physical prefix dependencies."""
import unittest

from perf_modeler.operator_entry import evaluate_source


def predict(code, shape, dtype="int32", output_dtype=None, strides=None):
    inputs = {"x":{"shape":shape,"dtype":dtype}}
    if strides is not None:
        inputs["x"]["strides"] = strides
    outputs = {"shape":shape,"dtype":output_dtype} if output_dtype else None
    return evaluate_source("import torch\ndef op(x):\n    return "+code,inputs,outputs=outputs)


class PrefixScanTest(unittest.TestCase):
    def test_prefixes_keep_scanned_axis_and_promote_integers(self):
        p = predict("torch.cumsum(input=x, dim=-2)",[3,35,7],output_dtype="int64")
        self.assertEqual(p["outputs"][0]["shape"],[3,35,7])
        selected = p["prefix_scans"][0]["selected"]
        self.assertEqual((selected["axis"], selected["scan_input_stride"]), (1,7))
        self.assertEqual((selected["leaf_shuffle_levels"],selected["grid_blocks"]), (6,21))
        self.assertEqual(selected["acc_dtype"],"int64")

    def test_scalar_empty_and_explicit_dtype(self):
        scalar = predict("x.cumsum(-1)",[],"bool","int64")
        self.assertEqual(scalar["prefix_scans"][0]["selected"]["leaf_shuffle_levels"],0)
        empty = predict("x.cumsum(0)",[0,12])
        self.assertEqual(empty["device_body_us"],0)
        explicit = predict("torch.cumsum(x,1,dtype=torch.float32)",[3,5],"bf16","float32")
        self.assertEqual(explicit["prefix_scans"][0]["selected"]["acc_dtype"],"fp32")
        with self.assertRaises(ValueError):
            predict("x.cumsum(2)",[3,5])

    def test_longer_than_block_and_transposed_input(self):
        p = predict("x.cumsum(1)",[8,4099],"float32","float32",strides=[1,8])
        priced = p["prefix_scans"][0]
        self.assertEqual(priced["selected"]["scan_input_stride"],8)
        self.assertEqual(priced["selected"]["scan_output_stride"],1)
        self.assertTrue(any(r["barriers_per_row"] for r in priced["candidates"]))
        global_plan = next(r for r in priced["conditional"] if r.get("method")=="global_block_totals")
        self.assertEqual(global_plan["totals_per_row_by_level"],[5])

    def test_composition_and_unpriced_double(self):
        mixed = predict("torch.cumsum(x + 1, dim=0) + 1",[19],"int32","int64")
        self.assertGreater(mixed["device_body_us"],0)
        self.assertTrue(any(s["prefix_scan"] for s in mixed["selected"]["stages"]))
        p = predict("x.cumsum(0)",[20],"float64","float64")
        self.assertIsNone(p["device_body_us"])
        self.assertEqual(p["prefix_scans"][0]["conditional"][0]["missing_units"],["valu_f64"])


if __name__ == "__main__":
    unittest.main()
