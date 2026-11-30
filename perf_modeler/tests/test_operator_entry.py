import json
import importlib.util
from contextlib import redirect_stdout
from io import StringIO
from http.server import ThreadingHTTPServer
from pathlib import Path
import threading
from tempfile import TemporaryDirectory
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from perf_modeler.operator_entry import evaluate_function, evaluate_source
from perf_modeler.cli import main as cli_main
from perf_modeler.validation.operator_prediction import predict_operator
from perf_modeler.webui import create_workbench_handler


PROFILE = Path(__file__).resolve().parents[2] / "profiles/c550_measured_profile.json"
INPUTS = {"x": {"shape": [17, 31], "dtype": "fp32"}, "b": {"shape": [31], "dtype": "fp32"}}
SOURCE = """
import torch

def activate(x):
    return x.tanh()

def residual(x, b):
    return activate(x + b)
"""


class OperatorEntryTest(unittest.TestCase):
    def test_collective_dispatch_from_process_group_and_buffer_extents(self):
        shard = {"shape": [1, 5120], "dtype": "bf16"}
        ar = """import torch.distributed as dist
def reduce(x):
    group = dist.new_group(ranks=[0, 1, 2, 3])
    dist.all_reduce(x, op=dist.ReduceOp.SUM, group=group)
    return x
"""
        r = evaluate_source(ar, {"x": shard}, outputs=shard, deployment={"world_size": 8})
        self.assertEqual(r["communication_groups"][0]["world_size"], 4)
        self.assertEqual(r["selected"]["stages"][0]["comm_protocol"], "fc_ll")
        self.assertEqual(r["selected"]["occupancy"], {})
        self.assertEqual(r["device_body_us"], 5.801)
        self.assertEqual(r["primitive_contracts"][0]["input_producers"], [None])
        self.assertGreater(r["predicted_us"], r["device_body_us"])
        with self.assertRaises(TypeError):
            evaluate_source("def f(x):\n dist.all_reduce(x, world_size=4)\n return x", {"x": shard})

        ag = """import torch
import torch.distributed as dist
def gather(x):
    out = torch.empty((dist.get_world_size(), *x.shape), dtype=x.dtype, device=x.device)
    dist.all_gather_into_tensor(out, x)
    return out
"""
        shard = {"shape": [1, 37984], "dtype": "bf16"}
        out = {"shape": [4, 1, 37984], "dtype": "bf16"}
        r = evaluate_source(ag, {"x": shard}, outputs=out)
        self.assertEqual(r["communication_groups"][0]["per_rank_bytes"], 75968)
        self.assertEqual(r["communication_groups"][0]["world_size_source"], "declared AllGather output/input extent")
        self.assertEqual(r["selected"]["stages"][0]["comm_protocol"], "fc_ll")
        self.assertEqual(r["device_body_us"], 8.692)
        self.assertEqual(r["outputs"][0]["shape"], out["shape"])

    def test_mixed_compute_and_copy_body(self):
        tensor = {"shape":[19,37],"dtype":"bf16"}
        # The caller sees both buffers, so the producer cannot fold its sole
        # output store into dst and eliminate this independent D2D.
        code = "def op(x, dst):\n    value = x + 1\n    dst.copy_(value)\n    return dst, value"
        result = evaluate_source(code, {"x":tensor,"dst":tensor})
        self.assertEqual(result["outputs"][0]["aliases_input"], "dst")
        stages = result["selected"]["stages"]
        transfer, = [stage for stage in stages if stage["comm_net_us"] > 0]
        compute, = [stage for stage in stages if not stage["comm_net_us"]]
        self.assertAlmostEqual(result["device_body_us"], transfer["comm_net_us"] + compute["stage_total_us"]
                               - compute["launch_sync_us"], places=3)

    def test_scalar_access_on_offset_views(self):
        for dtype, width in (("uint8", 1), ("bf16", 2)):
            with self.subTest(dtype=dtype):
                result = evaluate_source("def add(x): return x + x",
                                         {"x":{"shape":[79],"dtype":dtype,"offset_elements":1}})
                self.assertEqual(result["selected"]["strategy"]["vector_width_bytes"], width)

    def test_row_owned_epilogue_uses_one_activity_envelope(self):
        contract = {"shape":[23,704],"dtype":"bf16"}
        result = evaluate_source(
            "def op(x, y): return (x.float()*y.float().mean(-1,keepdim=True).sigmoid()).to(x.dtype)",
            {"x":contract,"y":contract},outputs=contract)
        selected = result["selected"]
        self.assertEqual(len(selected["stages"]), 1)
        stage, = selected["stages"]
        row = stage["wave_reduction"]
        self.assertEqual(row["rows"], 23)
        self.assertEqual(row["panels_per_row"], 1)
        self.assertAlmostEqual(row["empty_kernel_body_us"] + row["in_kernel_service_us"],
                               result["device_body_us"], places=3)

    def test_single_fused_body_retains_internal_sync(self):
        inputs = {"x": {"shape": [37, 627], "dtype": "fp32"},
                  "gate": {"shape": [627], "dtype": "fp32"}}
        result = evaluate_source("def f(x, gate): return x * gate.sigmoid()", inputs)
        stages = result["selected"]["stages"]
        self.assertEqual([stage["device_kernel_launches"] for stage in stages], [1, 0])
        self.assertGreater(stages[1]["launch_sync_us"], 0.0)
        self.assertAlmostEqual(result["device_body_us"],
                               result["predicted_us"] - stages[0]["launch_sync_us"], places=3)

    def test_composed_function_and_contract(self):
        source = evaluate_source(
            SOURCE, INPUTS, fn_name="residual", outputs=INPUTS["x"],
            precision={"min_acc_dtype": "fp32", "atol": 1e-5},
        )
        eager = evaluate_function(lambda x, b: (x + b).tanh(), INPUTS)
        self.assertEqual(source["selected"], eager["selected"])
        self.assertEqual(source["inputs"][0]["shape"], [17, 31])
        self.assertEqual(source["measurement"], "static_prediction")
        self.assertEqual(source["numerical_validation"], "pending_device_comparison")
        self.assertEqual(source["validation_tolerances"], {"atol": 1e-5})
        self.assertGreater(source["predicted_us"], source["device_body_us"])
        self.assertGreater(source["selected"]["stages"][0]["hbm_bytes"], 0)
        with self.assertRaisesRegex(ValueError, "输出 0"):
            evaluate_source(SOURCE, INPUTS, fn_name="residual", outputs={"shape": [31], "dtype": "fp32"})

    def test_physical_launch_accounting_matches_profiler_prediction(self):
        source = "def f(x): return x.softmax(-1)"
        physical_shape = [2, 3, 113, 128]
        public = evaluate_source(source, {"x": {"shape": physical_shape, "dtype": "bf16"}})
        physical = predict_operator("softmax", [physical_shape], "bf16", PROFILE)
        self.assertEqual(public["device_body_us"], physical["predicted_us"])
        self.assertEqual(public["outputs"][0]["shape"], physical_shape)

    def test_multiple_views_preserve_order_with_no_dispatch(self):
        result = evaluate_source("def views(x): return x.transpose(0,1), x", {"x": INPUTS["x"]})
        self.assertEqual([t["shape"] for t in result["outputs"]], [[31, 17], [17, 31]])
        self.assertEqual(result["predicted_us"], 0.0)
        self.assertEqual(result["selected"]["stages"], [])

    def test_http_uses_tensor_expression_reader(self):
        handler = create_workbench_handler(str(PROFILE))
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            address = f"http://127.0.0.1:{server.server_port}/api/evaluate-op"
            def post(code, name):
                return urlopen(Request(address, data=json.dumps({
                    "code": code, "inputs": INPUTS, "fn_name": name,
                }).encode(), headers={"Content-Type": "application/json"}), timeout=10)
            try:
                with post(SOURCE, "residual") as response:
                    report = json.load(response)
                self.assertEqual(report["outputs"][0]["dtype"], "fp32")
                with self.assertRaises(HTTPError) as exc:
                    post("import calendar\ndef f(x, b): return x+b", "f")
                self.assertEqual(exc.exception.code, 400)
                self.assertIn("calendar", json.load(exc.exception)["error"])
            finally:
                server.shutdown()
                worker.join()

    def test_matrix_projection_promotion_and_shared_branch(self):
        x = {"shape": [7, 17], "dtype": "bf16"}
        w = {"shape": [17, 13], "dtype": "bf16"}
        b = {"shape": [13], "dtype": "fp16"}
        report = evaluate_source("def f(x,w,b): return (x @ w) + b", {"x": x, "w": w, "b": b},
                                 outputs={"shape": [7, 13], "dtype": "fp32"})
        self.assertEqual([p["output_dtypes"] for p in report["primitive_contracts"]], [["bf16"], ["fp32"]])
        with self.assertRaisesRegex(ValueError, "matching tensor dtypes"):
            evaluate_source("def f(x,w): return x @ w", {"x": x, "w": {**w, "dtype": "fp16"}})
        fork = evaluate_source("def fork(x):\n h=x*x\n return h+x, h-x", {"x": x})
        self.assertEqual([p["input_producers"] for p in fork["primitive_contracts"]], [[None, None], [0, None], [0, None]])
        self.assertEqual([t["dtype"] for t in fork["outputs"]], ["bf16", "bf16"])

    def test_reduction_dtype_dimensions_and_value_dependent_branch(self):
        inputs = {"x": {"shape": [2, 5, 13], "dtype": "int32"}}
        source = "def reduce(x):\n if x.shape[0] > 1:\n  return torch.sum(x,-1,True)\n return x.sum()"
        report = evaluate_source(source, inputs, outputs={"shape": [2, 5, 1], "dtype": "int64"})
        self.assertEqual(report["selected"]["strategy"]["acc_dtype"], "int64")
        with self.assertRaisesRegex(ValueError, "floating"):
            evaluate_source("def bad(x): return x.mean()", inputs)
        with self.assertRaisesRegex(ValueError, "out of range"):
            evaluate_source("def bad(x): return x.sum(5)", inputs)
        with self.assertRaisesRegex(ValueError, "张量值"):
            evaluate_source("def gate(x): return x if x.sum() > 0 else -x", inputs)

    def test_cli_collective_default_group_comes_from_deployment(self):
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "reduce.py"
            path.write_text("import torch.distributed as dist\ndef reduce(x):\n dist.all_reduce(x)\n return x")
            output = Path(scratch) / "report.json"
            with redirect_stdout(StringIO()):
                status = cli_main(["evaluate-op", f"{path}:reduce", "--inputs", json.dumps({"x": INPUTS["x"]}),
                                   "--deployment", '{"world_size":4}', "--report-out", str(output)])
            self.assertEqual(status, 0)
            group, = json.loads(output.read_text())["communication_groups"]
            self.assertEqual(group["world_size"], 4)
            self.assertEqual(group["per_rank_bytes"], 17 * 31 * 4)

    def test_scalar_precedence_and_multiply_add_rounding(self):
        x = {"shape": [33], "dtype": "fp16"}
        report = evaluate_source("def f(x,b): return x+b", {"x": x, "b": {"shape": [], "dtype": "bf16"}})
        self.assertEqual(report["outputs"][0]["dtype"], "fp16")
        separate = evaluate_source("def f(x): return x*x+x", {"x": x}, precision={"min_acc_dtype": "bf16"})
        fused = evaluate_source("def f(x): return torch.addcmul(x,x,x)", {"x": x})
        self.assertEqual([op["op"] for op in separate["primitive_contracts"]], ["mul", "add"])
        self.assertEqual([op["op"] for op in fused["primitive_contracts"]], ["addcmul"])
        self.assertEqual(separate["precision"]["min_acc_dtype"], "fp32")
        self.assertEqual(separate["numerical_validation"], "pending_device_comparison")

    def test_native_eager_pointwise_boundary_survives_complex_arithmetic(self):
        inputs = {"a": {"shape": [29, 127], "dtype": "fp32"},
                  "b": {"shape": [1, 127], "dtype": "fp32"}}
        result = evaluate_source("def f(a,b): return torch.where(a > 0, a.sigmoid(), a*b)", inputs)
        eager = result["eager_reference"]
        self.assertEqual([s["stage_name"] for s in eager["stages"]], ["gt_0", "sigmoid_1", "mul_2", "where_3"])
        self.assertAlmostEqual(eager["device_body_us"], sum(s["stage_total_us"] - s["launch_sync_us"]
                                                            for s in eager["stages"]), places=3)
        oversized = evaluate_source("def f(x): return x.sigmoid()", {"x": {"shape": [800_000_000], "dtype": "fp32"}})
        split_stage, = oversized["eager_reference"]["stages"]
        ordinary_dispatch = eager["stages"][1]["launch_sync_us"]
        self.assertGreater(split_stage["launch_sync_us"], ordinary_dispatch)
        self.assertIsNone(oversized["eager_reference"]["device_body_us"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires local PyTorch for the arithmetic oracle")
    def test_eager_bfloat16_intermediate_changes_result(self):
        import torch
        x = torch.tensor([1.0078125], dtype=torch.bfloat16)
        b = torch.tensor([-1.015625], dtype=torch.bfloat16)
        def ordered(x, b):
            return x * x + b
        def contracted(x, b):
            return torch.addcmul(b, x, x)
        self.assertEqual(ordered(x, b).item(), 0.0)
        self.assertEqual(contracted(x, b).item(), 2 ** -14)
        for fn, names in ((ordered, ["mul", "add"]), (contracted, ["addcmul"])):
            result = evaluate_function(fn, [x, b], outputs=fn(x, b))
            self.assertEqual([op["op"] for op in result["primitive_contracts"]], names)


if __name__ == "__main__":
    unittest.main()
