import unittest
from pathlib import Path

from perf_modeler.core.engine import PerfModelingPlatform
from perf_modeler.operator_entry import _kernel_body, evaluate_source
from perf_modeler.schemas.kernel_schema import KernelSpec
from perf_modeler.schemas.profile_schema import HardwareProfile


class GraphSubmissionTest(unittest.TestCase):
    def test_direct_optimum_and_requested_replay_use_distinct_activity(self):
        root = Path(__file__).resolve().parents[2]
        hardware = HardwareProfile.load_json(str(root / "profiles/c550_operator_profile.json"))
        meta = {"shape": [8192], "dtype": "uint8"}
        report = evaluate_source(
            "def cp(dst, src):\n    return dst.copy_(src)",
            {"dst": meta, "src": meta},
            outputs=meta,
            profile=hardware,
            include_kernel_spec=True,
        )
        spec = KernelSpec.from_dict(report["kernel_spec"])
        spec.tags["dma_submission"] = "graph_replay"
        replay = PerfModelingPlatform(hardware).evaluate_kernel(spec)
        us, scope = _kernel_body(spec.candidate_dags[0], replay.optimal_strategy, hardware)
        measured = dict(hardware.supplement["d2d_graph_activity"]["points"])[8192]
        self.assertAlmostEqual(us, measured, places=3)
        self.assertIn("图重放", scope)
        self.assertGreater(us, report["device_body_us"])
