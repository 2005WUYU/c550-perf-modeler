"""Tests for PPU-ZW810E, Kunlunxin P800, and Huawei Ascend 910C calibration & M6 blind validation."""

import ast
import json
from pathlib import Path
import unittest

from perf_modeler.calibration.domestic_fitter import (
    export_domestic_calibration_artifacts,
    strip_module6_keys,
)
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.validation.domestic_module6_blind_validator import (
    run_domestic_module6_blind_validation,
)

WS_ROOT = Path(__file__).resolve().parents[2]


class TestDomesticAcceleratorsCalibration(unittest.TestCase):
    def test_zero_module6_leakage_in_domestic_fitter(self) -> None:
        src = (WS_ROOT / "perf_modeler/calibration/domestic_fitter.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("validation", alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                self.assertNotIn("validation", mod)
                for alias in node.names:
                    self.assertNotIn("validation", alias.name)

    def test_ppu_zw810e_calibration_and_blind_validation(self) -> None:
        raw_path = WS_ROOT / "domestic_gpu_calibrator/ppu_zw810e/ppu_native_results.json"
        lib_path = WS_ROOT / "domestic_gpu_calibrator/ppu_zw810e/ppu_lib_comm_results.json"
        sup_path = WS_ROOT / "domestic_gpu_calibrator/ppu_zw810e/ppu_supplement_results.json"
        out_raw = WS_ROOT / "profiles/ppu_zw810e_raw_microprobes_m0_m5.json"
        out_prof = WS_ROOT / "profiles/ppu_zw810e_profile.json"

        prof = export_domestic_calibration_artifacts(
            "ppu", str(raw_path), str(out_raw), str(out_prof), str(lib_path), str(sup_path)
        )
        self.assertEqual(prof.quota.cu_count, 64)
        self.assertEqual(prof.quota.wave_size, 32)
        self.assertEqual(prof.quota.shared_mem_per_cu_bytes, 262144)
        self.assertEqual(prof.quota.l2_cache_total_bytes, 67108864)
        self.assertAlmostEqual(prof.memory.hbm_peak_bw_read_only_vec4_gbs, 2294.71, places=2)
        self.assertAlmostEqual(prof.memory.hbm_peak_bw_1r1w_vec4_gbs, 2109.84, places=2)
        self.assertAlmostEqual(prof.memory.l2_hot_read_bw_gbs, 4510.00, places=2)
        self.assertAlmostEqual(prof.compute.units["mma_f16"].peak_rate_tops_burst, 134.99, places=2)

        saved_m0_m5 = json.loads(out_raw.read_text(encoding="utf-8"))
        self.assertNotIn("module6_custom_operators", saved_m0_m5)
        reloaded = HardwareProfile.load_json(str(out_prof))
        res = run_domestic_module6_blind_validation(reloaded, str(raw_path), str(lib_path))
        self.assertEqual(res["flip_accuracy_pct"], 100.0)
        self.assertGreaterEqual(res["spearman_rho"], 0.85)

    def test_ascend_910c_calibration_and_blind_validation(self) -> None:
        raw_path = WS_ROOT / "domestic_gpu_calibrator/ascend_910c/ascend910c_results.json"
        sup_path = WS_ROOT / "domestic_gpu_calibrator/ascend_910c/ascend910c_supplement.json"
        out_raw = WS_ROOT / "profiles/ascend_910c_raw_microprobes_m0_m5.json"
        out_prof = WS_ROOT / "profiles/ascend_910c_profile.json"

        prof = export_domestic_calibration_artifacts(
            "ascend910c", str(raw_path), str(out_raw), str(out_prof), None, str(sup_path)
        )
        self.assertEqual(prof.quota.cu_count, 48)
        self.assertEqual(prof.quota.l2_cache_total_bytes, 201326592)
        self.assertAlmostEqual(prof.memory.hbm_peak_bw_1r1w_vec4_gbs, 1272.15, places=2)
        self.assertAlmostEqual(prof.memory.l2_hot_read_bw_gbs, 3224.01, places=2)
        self.assertAlmostEqual(prof.compute.units["mma_f16"].peak_rate_tops_burst, 321.01, places=2)

        saved_m0_m5 = json.loads(out_raw.read_text(encoding="utf-8"))
        self.assertNotIn("module6_operators", saved_m0_m5)
        self.assertNotIn("triton_gather_4x1m_us", saved_m0_m5.get("supplement_m1_m2", {}))
        self.assertNotIn("triton_scatter_4x1m_us", saved_m0_m5.get("supplement_m1_m2", {}))

        reloaded = HardwareProfile.load_json(str(out_prof))
        res = run_domestic_module6_blind_validation(reloaded, str(raw_path), None, str(sup_path))
        self.assertEqual(res["flip_accuracy_pct"], 100.0)
        self.assertGreaterEqual(res["spearman_rho"], 0.85)

    def test_kunlun_p800_calibration_and_blind_validation(self) -> None:
        raw_path = WS_ROOT / "domestic_gpu_calibrator/kunlun_p800/p800_results.json"
        out_raw = WS_ROOT / "profiles/kunlun_p800_raw_microprobes_m0_m5.json"
        out_prof = WS_ROOT / "profiles/kunlun_p800_xpu3_profile.json"

        m0_m5 = strip_module6_keys(json.loads(raw_path.read_text(encoding="utf-8")))
        self.assertNotIn("module6_operators", m0_m5)

        prof = export_domestic_calibration_artifacts(
            "p800", str(raw_path), str(out_raw), str(out_prof)
        )
        self.assertEqual(prof.quota.cu_count, 12)
        self.assertEqual(prof.quota.wave_size, 64)
        self.assertEqual(prof.quota.l2_cache_total_bytes, 100663296)
        self.assertAlmostEqual(prof.memory.hbm_peak_bw_1r1w_vec4_gbs, 2230.36, places=2)
        self.assertAlmostEqual(prof.compute.units["mma_f16"].peak_rate_tops_burst, 305.54, places=2)

        reloaded = HardwareProfile.load_json(str(out_prof))
        res = run_domestic_module6_blind_validation(reloaded, str(raw_path))
        self.assertEqual(res["flip_accuracy_pct"], 100.0)
        self.assertGreaterEqual(res["spearman_rho"], 0.88)


if __name__ == "__main__":
    unittest.main()
