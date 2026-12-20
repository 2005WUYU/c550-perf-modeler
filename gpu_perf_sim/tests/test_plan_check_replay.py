"""Round-trip and negative controls for the CPU side of the measurement archive."""
import io

import numpy as np
import pytest

from gpu_perf_sim.validation.plan_check import evidence, experiment, replay


@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
def test_archive_round_trip_keeps_zero_signs_and_nonfinite_payloads(dtype):
    ref = np.array([0.0, 1., -1., 42.], dtype=np.float32)
    actual = np.array([-0., 1., -1., np.nan], dtype=np.float32)
    if dtype == np.uint16:
        ref, actual = map(experiment.bf16_bits, (ref, actual))
    pristine = ref.copy()
    for a in (actual, ref):
        buf = replay.pack_output(ref, a.tobytes())
        assert replay.restore_output(ref, buf) == a.tobytes()
    assert np.array_equal(ref, pristine)
    assert experiment.check_output(actual.tobytes(), ref)["mismatches"] == 1
    with pytest.raises(ValueError, match="extent"):
        replay.pack_output(ref, actual.tobytes()[:-1])


@pytest.mark.parametrize("locations", [[3], [1, 1], [2, 1]])
def test_archive_rejects_out_of_bounds_or_noncanonical_patch(locations):
    buf = io.BytesIO()
    np.savez(buf, index=np.uint32(locations), value=np.ones(len(locations), np.uint16))
    with pytest.raises(ValueError, match="patch"):
        replay.restore_output(np.zeros(3, np.uint16), buf.getvalue())


def test_no_forged_score_from_changed_executable_or_missing_samples():
    meta = dict(entry="mcblasGemmEx", host_sha256="h", device_sha256=None)
    run = dict(**meta, a_sha256="a", b_sha256="b", device=0, pci_bus_id="pcidev",
               rings=1, batch=16, timing_scope="stream_amortized", cache_protocol="reuse",
               samples_us=[1.], numeric={"mismatches": 0, "passed": True})
    row = dict(role="library", binary=meta, preflight=run, runs=[], status="numeric_pass")
    report = dict(device=0, repeats=1, rounds=1)
    with pytest.raises(ValueError, match="round"):
        evidence._observations(row, report, ("a", "b"), set())
    row.update(runs=[run.copy(), dict(run, rings=2, cache_protocol="rotate_all")],
               rotate_all=dict(median_us=1.), reuse=dict(median_us=1.))
    evidence._observations(row, report, ("a", "b"), set())
    row["runs"][1]["host_sha256"] = "substitution"
    with pytest.raises(ValueError, match="executable"):
        evidence._observations(row, report, ("a", "b"), set())
