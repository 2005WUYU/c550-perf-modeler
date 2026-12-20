"""Check the public summaries against archived plans without a compiler or a GPU."""
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / "validation/plan_check/r3"


def test_signed_failures_and_positive_diagnostics_remain_separate():
    audit = json.loads((DATA / "validation.json").read_bytes())
    with (DATA / "measurements.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 38
    assert len(audit["cases"]) == 6
    for case, result in audit["cases"].items():
        forecast = gzip.decompress((DATA / (case + ".json.gz")).read_bytes())
        assert sha256(forecast).hexdigest() == result["forecast_sha256"]
        plans = json.loads(forecast)["records"]
        primary = [r for r in rows if r["case"] == case and r["scope"] == "primary"]
        assert [r["plan_sha256"] for r in primary[:3]] == [p["plan_hash"] for p in plans]
        if case.startswith("reduce"):
            assert len(primary) == 3
            assert all(r["status"] == "numeric_pass" for r in primary)
            valid, scope = primary, "primary"
        else:
            probe = json.loads((DATA / "precision" / (case.split("_")[0] + "_nt.json")).read_bytes())
            assert probe["direct"]["fp32_sha256"] == result["matched_signed_trace_sha256"]
            assert len(primary) == 4 and primary[-1]["role"] == "library"
            for row in primary:
                assert row["status"] == "numeric_failed" and int(row["mismatches"]) > 0
                assert not row["rotate_all_us"] and not row["reuse_us"]
                assert row["reference_sha256"] == probe["separate_signs"]["bf16_sha256"]
                if row["role"] != "library":
                    assert row["output_sha256"] == probe["direct"]["bf16_sha256"]
            scope = "absolute_diagnostic"
            valid = [r for r in rows if r["case"] == case and r["scope"] == scope]
            assert [r["host_sha256"] for r in valid] == [r["host_sha256"] for r in primary]
            assert all(r["output_sha256"] == r["reference_sha256"] for r in valid)
            assert result["primary"]["rotate_all"]["fastest_slot"] is None
        for mode in ("rotate_all", "reuse"):
            fastest = min(valid[:3], key=lambda r: float(r[mode + "_us"]))
            assert result[scope][mode]["fastest_slot"] == fastest["slot"]
            assert result[scope][mode]["pick_us"] == float(valid[0][mode + "_us"])


def test_new_dimensions_count_all_failures_and_rank_only_measured_implementations():
    from statistics import median
    from math import isclose

    root = DATA / "folds"
    cases = json.loads((root / "results.json").read_bytes())
    with (root / "read_paths.csv").open(newline="") as stream:
        paths = {(r["case"], r["slot"]): r for r in csv.DictReader(stream)}
    assert len(paths) == 18
    assert sum(case["prospective"] for case in cases.values()) == 4
    for case, result in cases.items():
        src = gzip.decompress((root / (case + ".json.gz")).read_bytes())
        assert sha256(src).hexdigest() == result["forecast_sha256"]
        frozen = json.loads(src)
        assert frozen["args"] == result["shape"]
        assert frozen["coverage"]["evaluated_unique_count"] == result["evaluated"]
        assert [r["role"] for r in result["records"]] == ["pick", "control", "control"]
        for r, forecast in zip(result["records"], frozen["records"], strict=True):
            assert r["status"] == "numeric_pass"
            assert r["plan_hash"] == forecast["plan_hash"]
            assert r["predicted_us"] == forecast["evaluated"]["composition"]["timing"]["T_stream_chained_us"]
            assert r["rotate_all_us"] == median(r["samples_us"])
            row = paths[(case, r["slot"])]
            assert abs(float(row["measured_chained_us"]) - r["rotate_all_us"]) < 1e-6
            assert abs(float(row["diagnostic_ape_pct"]) - 100*abs(r["predicted_us"]/r["rotate_all_us"]-1)) < 1e-4
            if r["requested_issue_width"]:
                assert r["issue_check"] and r["first_loads_before_wait"] == r["requested_issue_width"]
        values = [r["rotate_all_us"] for r in result["records"]]
        assert isclose(result["selection_loss_pct"], 100*(values[0]/min(values)-1))
