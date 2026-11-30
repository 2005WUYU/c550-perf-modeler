import unittest

from perf_modeler.extractor.pytorch_extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.types import StageKind, StorageSpace


class HostScalarTest(unittest.TestCase):
    def test_directional_dma_uses_only_its_own_small_transfer_probe(self):
        from perf_modeler.core.host_dma import host_activity_us
        from perf_modeler.core.comm_overlap_model import estimate_comm_device_kernel_us
        from perf_modeler.schemas.kernel_schema import StageNode
        from perf_modeler.schemas.profile_schema import HardwareProfile
        from pathlib import Path

        root = Path(__file__).resolve().parents[2]
        for filename in ("c550_measured_profile.json", "c550_operator_profile.json"):
            hw = HardwareProfile.load_json(str(root / "profiles" / filename))
            for direction, path in (("h2d", "pinned_host_to_device"), ("d2h", "device_to_pinned_host")):
                observed = hw.transient_activity_us("pinned_" + direction, {"payload_bytes": 8}, path)
                if observed is None:
                    observed = host_activity_us(hw, direction, False, 8)
                expected = hw.quota.launch_overhead_device_us if observed is None else observed
                stage = StageNode(
                    "s", direction, StageKind.DMA_COPY, (), comm_primitive=direction, comm_Payload_bytes=8
                )
                self.assertAlmostEqual(estimate_comm_device_kernel_us(stage, 8, hw), expected)

    def test_python_return_and_pcie_bound(self):
        for dtype, py_type, size in [
            ("bool", "bool", 1),
            ("bf16", "float", 2),
            ("int32", "int", 4),
            ("int64", "int", 8),
        ]:
            inputs = {"x": {"shape": [1, 1], "strides": [12, 3], "offset_elements": 9, "dtype": dtype}}
            outputs = {"kind": "python_scalar", "type": py_type}
            result = evaluate_source("def op(x):\n    return x.item()", inputs, outputs=outputs)
            (read,) = result["host_scalar_reads"]
            self.assertEqual(result["outputs"][0]["type"], py_type)
            self.assertEqual(read["payload_bytes"], size)
            self.assertAlmostEqual(
                read["payload_lower_bound_us"] * 1000 * read["payload_bandwidth_gbs"], size
            )
            self.assertIsNone(read["host_wait_us"])
            self.assertNotIn("aliases_input", result["outputs"][0])

    def test_device_producer_materializes_before_host_read(self):
        fn = read_tensor_function("def op(x):\n    return x.sum().item()")
        inputs = {"x": {"shape": [73], "dtype": "fp32"}}
        spec = extract_kernel_spec(fn, inputs)
        dag = spec.candidate_dags[0]
        (transfer,) = [s for s in dag.stages if s.kind == StageKind.DMA_COPY]
        self.assertEqual(transfer.comm_primitive, "d2h")
        self.assertEqual(transfer.comm_Payload_bytes, 4.0)
        self.assertTrue(any(e.dst_stage_id == transfer.stage_id for e in dag.edges))
        self.assertEqual(next(t for t in spec.tensors if t.name == "out").storage, StorageSpace.HOST_PINNED)
        result = evaluate_source("def op(x):\n    return x.sum().item()", inputs)
        transfer_us = result["host_scalar_reads"][0]["device_activity_us"]
        if transfer_us is not None:
            self.assertGreater(result["optimal_us"], transfer_us)
        self.assertIsNone(result["host_scalar_reads"][0]["host_wait_us"])

    def test_python_type_and_single_element(self):
        result = evaluate_source(
            "def op(x):\n    return x.item()", {"x": {"shape": [], "dtype": "int32"}}, outputs=17
        )
        self.assertEqual(result["outputs"][0]["type"], "int")
        with self.assertRaises(ValueError):
            evaluate_source("def op(x):\n    return x.item()", {"x": {"shape": [2], "dtype": "int32"}})
        with self.assertRaises(ValueError):
            evaluate_source(
                "def op(x):\n    return x.item()",
                {"x": {"shape": [], "dtype": "int32"}},
                outputs={"kind": "python_scalar", "type": "float"},
            )


if __name__ == "__main__":
    unittest.main()
