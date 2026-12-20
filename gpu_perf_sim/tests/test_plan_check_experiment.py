"""CPU-only contracts for sealed forecasts, independent references and scoring."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from gpu_perf_sim.spec import evaluate_workload
from gpu_perf_sim.validation.plan_check import backend, experiment, freeze


def _unpack_bf16(raw, shape):
    words = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
    return (words << 16).view(np.float32).reshape(shape)


def test_bf16_rounds_halfway_to_even_for_both_signs_and_carry():
    words = np.array([
        0x3F807FFF, 0x3F808000, 0x3F808001, 0x3F818000,
        0xBF808000, 0xBF818000, 0x3FFF8000, 0x80000000,
    ], dtype=np.uint32)
    expected = np.array([
        0x3F80, 0x3F80, 0x3F81, 0x3F82, 0xBF80, 0xBF82, 0x4000, 0x8000,
    ], dtype=np.uint16)
    actual = experiment.bf16_bits(words.view(np.float32))
    np.testing.assert_array_equal(actual, expected)
    assert experiment.check_output(actual.tobytes(), expected)["passed"]
    actual[2] -= 1
    check = experiment.check_output(actual.tobytes(), expected)
    assert not check["passed"] and check["mismatches"] == 1
    assert check["first_mismatch"] == 2 and check["max_abs"] == 1 / 128
    actual[1] = 0x7FC0
    check = experiment.check_output(actual.tobytes(), expected)
    assert check["first_mismatch"] == 1 and check["mismatches"] == 2 and check["max_abs"] is None
    with pytest.raises(ValueError, match="output size"):
        experiment.check_output(actual.tobytes()[:-1], expected)


@pytest.mark.parametrize("absolute", [False, True])
def test_inputs_match_interpreted_formula_in_both_storage_layouts(monkeypatch, absolute):
    m, n, k = 3, 5, 7
    for nt in (False, True):
        monkeypatch.setitem(freeze.CASES, "small", dict(m=m, n=n, k=k, nt=nt))
        a, b, y = experiment.inputs("small", absolute=absolute)
        x = _unpack_bf16(a, (m, k))
        w = _unpack_bf16(b, (n, k) if nt else (k, n))
        scalar = evaluate_workload(freeze.workload("small"), {"A": x, "B": w})["Y"]
        np.testing.assert_array_equal(_unpack_bf16(y, (m, n)), scalar)
        assert bool((x >= 0).all() and (w >= 0).all()) == absolute
        if not nt:
            first = x, w, y
        else:
            for lhs, rhs in zip(first, (x, w.T, y)):
                np.testing.assert_array_equal(lhs, rhs)
    monkeypatch.setitem(freeze.CASES, "small", dict(m=1, n=1, k=2**24 // 31**2 + 1, nt=False))
    with pytest.raises(ValueError, match="exact FP32"):
        experiment.inputs("small")


def test_fold_reference_uses_only_one_mathematical_input(monkeypatch):
    monkeypatch.setitem(freeze.CASES, "small", dict(rows=5, width=11))
    a, placeholder, y = experiment.inputs("small")
    assert placeholder == bytes(4)
    x = np.frombuffer(a, dtype=np.float32).reshape(5, 11)
    scalar = evaluate_workload(freeze.workload("small"), {"X": x})["Y"]
    np.testing.assert_array_equal(y, scalar)
    with pytest.raises(ValueError, match="matrix inputs"):
        experiment.inputs("small", absolute=True)


@pytest.fixture(scope="module")
def sealed(tmp_path_factory):
    directory = tmp_path_factory.mktemp("forecasts")
    digest = freeze.save_forecast("reduce", directory)
    return directory / "reduce.json", digest


def test_sealed_pick_and_two_distinct_controls_round_trip_without_overwriting(sealed):
    path, digest = sealed
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    data = experiment.read_forecast(path, digest)
    assert freeze.encode(data) == raw
    assert data["context"]["timing_mode"] == "stream_amortized"
    assert data["context"]["cache_protocol"] == "rotate_all"
    assert all("_ms" not in key for key in data["coverage"])
    records = data["records"]
    assert [r["role"] for r in records] == ["pick", "control", "control"]
    assert len({r["plan_hash"] for r in records}) == 3
    assert len({r["evaluated"]["plan"]["plan_id"] for r in records}) == 3
    assert all(r["legality_certificate"] for r in records)
    with pytest.raises(FileExistsError):
        freeze.write_new(path, b"replacement")
    assert path.read_bytes() == raw
    with pytest.raises(ValueError):
        freeze.encode({"latency": float("nan")})


def test_reject_changed_bytes_stale_context_missing_pick_and_modified_plan(sealed, tmp_path):
    original, digest = sealed
    path = tmp_path / "altered.json"
    path.write_bytes(original.read_bytes() + b" ")
    with pytest.raises(ValueError, match="forecast digest"):
        experiment.read_forecast(path, digest)

    # Exercise the inner checks even if a new outer digest is supplied.
    for field in ("math", "seed", "args", "profile_hash", "context", "role", "plan"):
        data = json.loads(original.read_bytes())
        pick = data["records"][0]
        if field == "plan":
            pick["evaluated"]["plan"]["plan_id"] += "-changed"
        elif field == "role":
            pick["role"] = "control"
        elif field == "context":
            data[field]["cache_protocol"] = "reuse"
        elif field == "args":
            data[field]["width"] -= 1
        else:
            data[field] = "changed"
        raw = freeze.encode(data)
        path.write_bytes(raw)
        with pytest.raises(ValueError, match="changed|pick and controls"):
            experiment.read_forecast(path, freeze.digest(raw))


def test_driver_preserves_failed_pick_uses_chained_time_and_never_overwrites(sealed, tmp_path, monkeypatch):
    path, digest = sealed
    forecast = experiment.read_forecast(path, digest)
    slots = []

    def fake_compile(source, directory, **kwargs):
        slots.append(directory.name)
        if directory.name == "0":
            raise ValueError("cannot realize pick")
        return {
            "profile_sha256": forecast["profile_hash"], "runnable": False,
            "static_shared_bytes": 0, "dynamic_shared_bytes": kwargs["shared_bytes"],
        }

    monkeypatch.setattr(backend, "compile_kernel", fake_compile)
    monkeypatch.setattr(experiment, "measure", lambda *a: pytest.fail("unexpected measurement"))
    work = tmp_path / "case"
    with pytest.raises(ValueError, match="measurement budget"):
        experiment.run_case(path, digest, work, rounds=0)
    assert not work.exists()
    result = experiment.run_case(path, digest, work)
    rows = result["rows"]
    assert slots == ["0", "1", "2"]
    assert [r["status"] for r in rows] == ["compile_failed", "resource_rejected", "resource_rejected"]
    assert result["summary"]["pick_status"] == "compile_failed"
    assert result["summary"]["attempts"] == 3 and result["summary"]["numeric_pass"] == 0
    for row, record in zip(rows, forecast["records"]):
        timing = record["evaluated"]["composition"]["timing"]
        assert row["plan_hash"] == record["plan_hash"]
        assert row["predicted_us"] == timing["T_stream_chained_us"] != timing["T_kernel_pure_us"]
    with pytest.raises(FileExistsError):
        experiment.run_case(path, digest, work)
    assert (work / "report.json").read_bytes() == freeze.encode(result)
    assert slots == ["0", "1", "2"]


def _row(slot, role, warm, cold):
    runs = [
        dict(cache_protocol=scope, timing_scope="stream_amortized", samples_us=[t - 0.5, t, t + 0.5],
             numeric={"passed": True})
        for scope, t in (("reuse", warm), ("rotate_all", cold))
    ]
    return {
        "slot": slot, "role": role, "runs": runs, "status": "compiled", "predicted_us": 15,
        "emission": {"differences": []}, "shared_matches": True,
        "binary": dict(device_sha256=slot, grid=[4, 1, 1], threads=128, dynamic_shared_bytes=0),
    }


def test_score_excludes_numeric_failures_without_promoting_a_control():
    pick = _row("0", "pick", 2, 3)
    pick["status"] = "numeric_failed"
    pick["runs"][0]["numeric"]["passed"] = False
    rows = [pick, _row("1", "control", 5, 8), _row("2", "control", 6, 9)]
    summary = experiment.score(rows, rounds=1)
    assert summary["attempts"] == 3 and summary["numeric_pass"] == 2
    assert summary["pick_status"] == "numeric_failed" and pick["role"] == "pick"
    assert "diagnostic_ape_pct" not in pick and "fastest_observed_slot" not in summary
    assert summary["diagnostic_regret_pct"] is None
    assert summary["same_plan_ape_pct"] is summary["same_plan_regret_pct"] is None


def test_score_cold_diagnostics_exclude_library_and_report_launch_aliases():
    pick, direct, shared = _row("0", "pick", 2, 12), _row("1", "control", 5, 8), _row("2", "control", 6, 10)
    direct["binary"] = pick["binary"].copy()
    direct["emission"]["differences"].append("different schedule")
    shared["shared_matches"] = False
    library = _row("lib", "library", 1, 1)
    summary = experiment.score([pick, direct, shared, library], rounds=1)
    assert summary["attempts"] == summary["numeric_pass"] == 3
    assert summary["unverified"] == 1 and summary["known_differences"] == 2
    assert pick["identical_launch_slots"] == ["1"] and direct["identical_launch_slots"] == ["0"]
    assert pick["reuse"]["median_us"] == 2 and pick["rotate_all"]["median_us"] == 12
    assert pick["diagnostic_ape_pct"] == pytest.approx(25)
    assert summary["diagnostic_regret_pct"] == pytest.approx(50)
    assert summary["fastest_observed_slot"] == "1" and "diagnostic_ape_pct" not in library
    assert summary["same_plan_ape_pct"] is summary["same_plan_regret_pct"] is None


@pytest.mark.parametrize("bad", ["timing_scope", "numeric", "missing"])
def test_invalid_observations_cannot_enter_score(bad):
    row = _row("0", "pick", 2, 12)
    if bad == "missing":
        row["runs"].pop()
    elif bad == "numeric":
        row["runs"][1]["numeric"]["passed"] = False
    else:
        row["runs"][1]["timing_scope"] = "graph_replay"
    with pytest.raises(ValueError, match="timing observation"):
        experiment.score([row], rounds=1)
