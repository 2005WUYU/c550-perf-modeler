"""Kineto device-copy service and standalone Event timing have distinct startup terms."""
import unittest
from pathlib import Path

from perf_modeler.core.comm_overlap_model import estimate_comm_stage_us
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.kernel_schema import StageNode
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import StageKind
from perf_modeler.validation.qwen_inference_model import QwenInferenceModel


class ActiveStreamCopy(unittest.TestCase):
    def test_source_distinguishes_a_contiguous_copy_and_a_broadcast(self):
        code = "def update(dst, src):\n    dst.copy_(src)\n    return dst"
        dst = {"shape": [32, 64], "dtype": "fp32"}
        direct = evaluate_source(code, {"dst": dst, "src": dst})
        stage = direct["selected"]["stages"][0]
        self.assertEqual(stage["dominant_compute_unit"], "d2d")
        self.assertEqual(stage["hbm_bytes"], 2 * 32 * 64 * 4)
        self.assertEqual(direct["device_body_us"], stage["comm_net_us"])
        broadcast = evaluate_source(code, {"dst": dst, "src": {"shape": [64], "dtype": "fp32"}})
        self.assertNotEqual(broadcast["selected"]["stages"][0]["dominant_compute_unit"], "d2d")

    def test_device_activity_and_event_envelope(self):
        file = Path(__file__).resolve().parents[2] / "profiles/c550_measured_profile.json"
        profile = HardwareProfile.load_json(str(file))
        model = QwenInferenceModel(str(file))
        n = 131072
        stage = StageNode("copy", "copy", StageKind.DMA_COPY, (), comm_primitive="d2d")
        envelope = estimate_comm_stage_us(stage, n, profile)
        res = model.predict({"op": "[device memcpy]"}, activities=[
            {"kind": "gpu_memcpy", "name": "Memcpy HtoA (Device -> Device)", "bytes": n}])
        self.assertEqual(res["geometry"]["direction"], "d2d")
        self.assertAlmostEqual(res["predicted_us"], envelope, places=3)
        self.assertLess(res["device_body_us"], envelope)
        self.assertAlmostEqual(res["device_body_us"] + res["launch_us"], envelope, places=3)
        host = model.predict({"op": "[device memcpy]"}, activities=[
            {"kind": "gpu_memcpy", "name": "Memcpy HtoA (Host -> Device)", "bytes": n}])
        self.assertEqual(host["geometry"]["direction"], "h2d")
