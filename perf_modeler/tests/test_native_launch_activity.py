from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest

from perf_modeler.core.cost_estimator import _empty_grid_floor, apply_native_activity_envelopes
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.profile_schema import HardwareProfile


class NativeLaunchActivityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = HardwareProfile.load_json(
            str(
                Path(__file__).resolve().parents[2]
                / "profiles/c550_operator_profile.json"
            )
        )

    def test_each_physical_grid_pays_once_and_keeps_its_existing_costs(self):
        def stage(name, launches, **updates):
            base = dict(
                stage_id=name,
                device_kernel_launches=launches,
                prefix_scan=None,
                comm_protocol=None,
                wave_reduction=None,
                pointwise_memory_issue=None,
                row_lookup=None,
                native_activity_envelope=None,
                grid_blocks=1,
                stage_total_us=3.0,
                launch_sync_us=0.0,
            )
            return SimpleNamespace(**{**base, **updates})

        records = [
            stage("first", 1),
            stage("shared", 0),
            stage("dma", None, comm_protocol="d2d"),
            stage("second", 1),
            stage("inclusive", 1),
            stage("release", 0, wave_reduction={"empty_kernel_body_us": 1.28}),
        ]
        grid = lambda n: SimpleNamespace(grid_blocks=n)
        policy = SimpleNamespace(for_stage=lambda _: SimpleNamespace(block_threads=512))
        times = {s.stage_id: 3.0 for s in records}
        apply_native_activity_envelopes(
            records,
            times,
            policy,
            self.profile,
            set(),
            {"first": grid(149), "second": grid(1)},
            grid(150),
        )
        self.assertEqual(
            records[0].native_activity_envelope,
            self.profile.native_activity_envelope(512, 149),
        )
        self.assertEqual(
            records[3].native_activity_envelope,
            self.profile.native_activity_envelope(512, 1),
        )
        for i in (1, 2, 4, 5):
            self.assertIsNone(records[i].native_activity_envelope)
            self.assertEqual(times[records[i].stage_id], 3.0)

    def test_larger_unmeasured_grid_retains_only_same_width_endpoint(self):
        profile=replace(self.profile,supplement={"empty_grid_service":{"by_block_threads":{"64":[[100,2],[200,4]]}}})
        self.assertEqual(_empty_grid_floor(profile,64,300),(4,[[200,4]]))
        self.assertEqual(_empty_grid_floor(profile,128,300),(0.0,[]))
        self.assertEqual(_empty_grid_floor(profile,64,50),(0.0,[]))

    def test_empty_grid_floor_overlaps_body_and_fused_entry_exit(self):
        profile = replace(self.profile, supplement={**self.profile.supplement, "empty_grid_service": {
            "by_block_threads": {"128": [[1200, 4.0], [2400, 8.0]]}
        }})
        grid = SimpleNamespace(grid_blocks=1800)
        policy = SimpleNamespace(for_stage=lambda _: SimpleNamespace(block_threads=128))

        def run(kernel_us, child_us):
            common = dict(prefix_scan=None, comm_protocol=None, wave_reduction=None,
                          pointwise_memory_issue=None, row_lookup=None, native_activity_envelope=None,
                          grid_blocks=1800)
            owner = SimpleNamespace(**common, stage_id="owner", device_kernel_launches=1, launch_sync_us=3.0,
                                    stage_total_us=3.0 + kernel_us)
            child = SimpleNamespace(**common, stage_id="child", device_kernel_launches=0,
                                    launch_sync_us=0.0, stage_total_us=child_us)
            times = {"owner": owner.stage_total_us, "child": child.stage_total_us}
            apply_native_activity_envelopes([owner, child], times, policy, profile, {"child"}, {}, grid)
            return sum(times.values()), owner, child

        # Interpolated complete body is 6 us. Both stages already price 4 us including entry/exit.
        total, owner, child = run(1.0, 3.0)
        self.assertEqual(total, 3.0 + 6.0)
        self.assertEqual(owner.native_activity_envelope["additional_grid_service_us"], 2.0)
        self.assertIsNone(child.native_activity_envelope)
        self.assertEqual(run(5.0, 3.0)[0], 3.0 + 8.0)

    def test_fused_feature_cross_uses_the_physical_launch_grid(self):
        x = {"shape": [11, 70], "dtype": "fp32"}
        source = "def f(x):\n    left,right=x.chunk(2,-1)\n    return torch.cat((left*right,left-right),dim=-1)"
        selected = evaluate_source(source, {"x": x}, outputs=x, profile=self.profile)[
            "selected"
        ]
        charges = [
            s["native_activity_envelope"]
            for s in selected["stages"]
            if s["native_activity_envelope"]
        ]
        self.assertEqual(
            [row["grid_ctas"] for row in charges],
            [selected["occupancy"]["grid_blocks"]],
        )

    def test_views_and_zero_work_have_no_kernel(self):
        for n in (0, 3):
            data = {"x": {"shape": [n, 7], "dtype": "bf16"}}
            out = {"shape": [7, n], "dtype": "bf16"}
            result = evaluate_source(
                "def f(x):\n    return x.transpose(0,1)",
                data,
                outputs=out,
                profile=self.profile,
            )
            self.assertEqual(result["device_body_us"], 0)
            self.assertEqual(result["selected"]["stages"], [])

    def test_d2d_stays_on_dma_engine(self):
        x = {"shape": [17, 31], "dtype": "bf16"}
        out = evaluate_source(
            "def f(dst,x):\n    dst.copy_(x)\n    return dst",
            {"dst": x, "x": x},
            outputs=x,
            profile=self.profile,
        )
        stages = out["selected"]["stages"]
        self.assertTrue(stages)
        self.assertTrue(all(s["native_activity_envelope"] is None for s in stages))
