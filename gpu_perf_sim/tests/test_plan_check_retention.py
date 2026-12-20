"""No hardware execution. Use an independent CPU oracle and inspect offline MACA builds."""
import json

import numpy as np
import pytest

from gpu_perf_sim.validation.plan_check import retention


@pytest.mark.parametrize("width", [128, 1024, 4096])
def test_normalization_is_exact_in_either_order(width):
    a, b, y = retention.inputs(11, width)
    x = np.frombuffer(a, np.float32).reshape(y.shape)
    assert b == bytes(4) and x.shape == (11, width) and y.dtype == np.float32
    assert (x > 0).any() and (x < 0).any() and (x != 0).all()
    assert a == retention.inputs(11, width)[0] != retention.inputs(11, width, seed=3)[0]
    for t in (64, 256):
        if t > width:
            continue
        sums = np.abs(x).reshape(11, -1, t).sum(axis=1)
        while sums.shape[1] > 1:
            sums = sums[:, ::2] + sums[:, 1::2]
        assert np.all(np.frexp(sums)[0] == 0.5) and np.unique(sums).size > 1
        np.testing.assert_array_equal(x * np.reciprocal(sums), y)
        np.testing.assert_array_equal(np.abs(y).sum(axis=1), np.ones(11))


@pytest.mark.parametrize("threads,width", [(128, 1024), (64, 257), (256, 256)])
def test_invalid_launch_rejected_before_compile(tmp_path, threads, width):
    with pytest.raises(ValueError):
        retention.compile_pair(tmp_path, width=width, threads=threads)
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("threads", [64, 256])
def test_matching_device_elf_and_volatile_read_counts(tmp_path, threads):
    if not retention.backend.DEFAULT_MXCC_PATH.exists():
        pytest.skip("offline integration requires the MACA toolkit")
    pytest.importorskip("msgpack")
    pair = retention.compile_pair(tmp_path, threads=threads)
    assert json.loads(json.dumps(pair)) == pair
    assert pair["scope"] == "paired_mechanism_only" and pair["verified"]
    count = 4096 // threads
    for variant in ("retain", "reload"):
        row = pair[variant]
        assert row["verified"] and len(row["store_lines"]) == count
        assert len(row["first_load_lines"]) == count
        assert len(row["second_load_lines"]) == (count if variant == "reload" else 0)
        assert row["first_load_lines"][-1] < row["shuffle_lines"][0]
        if variant == "reload":
            assert row["second_load_lines"][0] > row["barrier_lines"][-1]
        meta = row["binary"]
        assert meta["mt_regs"] > 0 and meta["static_shared_bytes"] == (16 if threads == 256 else 0)
        assert meta["private_bytes"] == meta["isa"]["instruction_counts"]["spill_ops"] == 0
        assert meta["grid"] == [1024, 1, 1] and meta["threads"] == threads
    assert pair["retain"]["binary"]["device_sha256"] != pair["reload"]["binary"]["device_sha256"]


def test_recorded_controls_bind_the_frozen_accesses_and_measured_images():
    import json
    from pathlib import Path
    from statistics import median

    from gpu_perf_sim.validation.plan_check.freeze import digest
    from gpu_perf_sim.validation.plan_check.retention import inputs
    from gpu_perf_sim.validation.plan_check.retention_forecast import _accesses
    from gpu_perf_sim.op_sim.plans import ProgramPlan

    d = Path(__file__).resolve().parents[1] / "validation" / "plan_check" / "retention"
    report = json.loads((d / "report.json").read_bytes())
    assert report["forecast_sha256"] == digest((d / "forecast.json").read_bytes())
    assert report["pair_sha256"] == digest((d / "pair.json").read_bytes())
    pair = json.loads((d / "pair.json").read_bytes())
    forecast = json.loads((d / "forecast.json").read_bytes())
    modes = {"retain": "retained_register", "shared": "retained_shared", "reload": "two_pass_recompute"}
    assert pair["verified"] and len(report["rows"]) == len(modes)
    x, b, ref = inputs()
    assert report["reference_sha256"] == digest(ref.tobytes())
    hx, hb = digest(x), digest(b)
    for row in report["rows"]:
        tag = row["slot"]
        plan = ProgramPlan.from_dict(forecast["records"][tag]["plan"])
        access = _accesses(plan, modes[tag])
        assert access["issued_read_bytes"] == (2 if tag == "reload" else 1) * ref.nbytes
        assert row["status"] == "numeric_pass" and row["binary"] == pair[tag]["binary"]
        assert pair[tag]["verified"] and pair[tag]["image"]["source_verified"]
        assert len(pair[tag]["second_load_lines"]) == (16 if tag == "reload" else 0)
        for obs in [row["preflight"], *row["runs"]]:
            assert (obs["a_sha256"], obs["b_sha256"]) == (hx, hb)
            assert obs["device_sha256"] == row["binary"]["device_sha256"]
            assert obs["output_sha256"] == report["reference_sha256"]
        for scope in ("rotate_all", "reuse"):
            times = [t for r in row["runs"] if r["cache_protocol"] == scope for t in r["samples_us"]]
            assert len(times) == 28 and median(times) == row[scope]["median_us"]
