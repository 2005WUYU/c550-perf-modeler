"""Regression and silicon verification checks for Round 98993 (whitebox replays + Qwen3-VL-30B MoE routes)."""

import ast
import gzip
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_C550_PROFILE_SHA256 = "94d67b3324fbc2ffde0f4e75227f88d376294b42d95bd55b3760c8da3f430dc5"
ACCURATE_CATEGORIES = {
    "cat1_strategy_match",
    "cat2_faster_verified",
    "cat3_closed_time_match",
    "cat4_non_strategy_limit",
}


class Round98993SiliconVerifyTest(unittest.TestCase):
    def test_eval_98993_whitebox_and_real_moe_routes(self):
        payload = json.loads((ROOT / "build/operator_rounds/eval-98993.json").read_text(encoding="utf8"))
        self.assertEqual(payload["round_id"], "eval-98993")
        replay_cases = payload["replay_cases"]
        self.assertEqual(len(replay_cases), 65)
        self.assertTrue(all(c["precision_verified"] for c in replay_cases))

        unseen = [c for c in replay_cases if c["is_unseen"]]
        self.assertEqual(len(unseen), 7)
        self.assertTrue(all(c["precision_verified"] for c in unseen))

        by_id = {c["case_id"]: c for c in replay_cases}
        kv_187 = by_id["kv_vllm_m187"]
        self.assertTrue(kv_187["aligned_geometry"])
        self.assertLess(kv_187["aligned_us"], kv_187["native_replay_us"])
        self.assertLess(kv_187["predicted_us"], kv_187["native_replay_us"])

        fused_rms = by_id["fused_rms_vllm_8x2048"]
        self.assertTrue(fused_rms["aligned_geometry"])
        self.assertGreater(fused_rms["aligned_us"], fused_rms["native_replay_us"])

        moe_summary = payload["moe_route_capture_summary"]
        self.assertEqual(moe_summary["model"], "Qwen3-VL-30B-A3B-Instruct")
        self.assertEqual(moe_summary["captured_calls_count"], 1440)
        self.assertEqual(moe_summary["total_paired"], 12)
        self.assertGreaterEqual(moe_summary["within_15_pct"], 10)
        self.assertLess(moe_summary["decode_mean_ape_pct"], 15.0)
        self.assertLess(moe_summary["prefill_mean_ape_pct"], 20.0)

        moe_cases = [c for c in payload["cases"] if c["op"] == "vllm::mctlassEx_fused_moe_bf16_gemm"]
        self.assertEqual(len(moe_cases), 12)
        for mc in moe_cases:
            ct = mc["contract"]
            self.assertEqual(ct["row_block"], 16)
            self.assertEqual(sum(ct["histogram"]), ct["assignments"])

    def test_vllm_pool_98993_upgrades_and_zero_regressions(self):
        p92 = json.loads(gzip.decompress((ROOT / "build/operator_evidence/vllm-pool-98992.json.gz").read_bytes()))
        p93 = json.loads(gzip.decompress((ROOT / "build/operator_evidence/vllm-pool-98993.json.gz").read_bytes()))

        self.assertEqual(p93["summary"]["round_number"], 98993)
        fc93 = p93["summary"]["five_categories"]
        self.assertEqual(fc93["total_contracts"], 1565)
        self.assertGreater(fc93["accurate_contracts"], p92["summary"]["five_categories"]["accurate_contracts"])
        self.assertEqual(fc93["accurate_contracts"], 1367)
        self.assertGreaterEqual(fc93["accurate_calls"], p92["summary"]["five_categories"]["accurate_calls"])

        r92 = {r["id"]: r for r in p92["rows"]}
        r93 = {r["id"]: r for r in p93["rows"]}
        regressions = [
            (cid, r92[cid]["op"], r92[cid]["category"], r93[cid]["category"])
            for cid in r92
            if r92[cid]["category"] in ACCURATE_CATEGORIES and r93[cid]["category"] not in ACCURATE_CATEGORIES
        ]
        self.assertEqual(regressions, [])

        kv_rows = [r for r in p93["rows"] if r["family"] == "KV cache 写入"]
        self.assertEqual(len(kv_rows), 864)
        self.assertTrue(all(r["category"] == "cat2_faster_verified" for r in kv_rows))

        fused_rms_rows = [r for r in p93["rows"] if r["op"] == "_C::fused_add_rms_norm" and "8 × 2048" in r["shape"]]
        self.assertTrue(fused_rms_rows)
        self.assertTrue(all(r["category"] == "cat5a_wrong_prediction" for r in fused_rms_rows))

        moe_rows = [r for r in p93["rows"] if r["op"] == "vllm::mctlassEx_fused_moe_bf16_gemm"]
        self.assertEqual(len(moe_rows), 40)
        self.assertTrue(all(r["category"] == "cat5b_unmodeled" for r in moe_rows))

    def test_zero_overfitting_and_repository_invariants(self):
        sha = hashlib.sha256((ROOT / "profiles/c550_measured_profile.json").read_bytes()).hexdigest()
        self.assertEqual(sha, EXPECTED_C550_PROFILE_SHA256)

        for path in sorted((ROOT / "perf_modeler/core").glob("unfused_*.py")):
            lines = path.read_text(encoding="utf8").splitlines()
            self.assertLessEqual(len(lines), 400, f"{path.name} exceeded 400 lines ({len(lines)})")

        forbidden = (
            "_C_cache_ops::",
            "mctlassEx_fused_moe_bf16_gemm",
            "Qwen3-VL-30B",
            "vllm-pool-",
            "eval-98993",
            "b9badb7c",
        )
        for folder in (ROOT / "perf_modeler/core", ROOT / "perf_modeler/schemas"):
            for py_file in sorted(folder.rglob("*.py")):
                tree = ast.parse(py_file.read_text(encoding="utf8"), filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Constant) and isinstance(node.value, str):
                        for token in forbidden:
                            self.assertNotIn(token, node.value, f"Hardcoded {token!r} in {py_file}")


if __name__ == "__main__":
    unittest.main()
