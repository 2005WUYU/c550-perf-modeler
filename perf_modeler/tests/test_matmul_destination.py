import unittest

from perf_modeler.operator_entry import evaluate_source


class MatrixDestination(unittest.TestCase):
    def test_projection_writes_preallocated_strided_output_once(self):
        inputs = {"a": {"shape": [5, 11], "dtype": "bf16"},
                  "b": {"shape": [11, 7], "dtype": "bf16"},
                  "y": {"shape": [5, 7], "strides": [9, 1], "offset_elements": 1, "dtype": "bf16"}}
        r = evaluate_source("def project(a,b,y): return torch.mm(a,b,out=y)", inputs,
                            outputs={"shape":[5,7], "dtype":"bf16"}, precision={}, include_kernel_spec=True)
        self.assertEqual(r["outputs"][0]["aliases_input"], "y")
        self.assertEqual(r["outputs"][0]["strides"], [9, 1])
        self.assertEqual([p["op"] for p in r["primitive_contracts"]], ["matmul"])
        physical = r["kernel_spec"]["candidate_dags"][0]["stages"][0]["accesses"]
        self.assertTrue(any(a["tensor_name"]=="y" and a["access_mode"]=="write" for a in physical))

    def test_following_read_depends_on_matrix_write(self):
        inputs = {name: {"shape":[5,5], "dtype":"fp32"} for name in ("a", "b", "y")}
        r = evaluate_source("def f(a,b,y):\n    torch.mm(a,b,out=y)\n    return y+y", inputs)
        self.assertEqual(r["primitive_contracts"][1]["input_producers"], [0, 0])
