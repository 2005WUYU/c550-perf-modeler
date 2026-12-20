"""Check serial time and dataflow against an independently joined device plan."""
from dataclasses import replace
from pathlib import Path

import pytest

from gpu_perf_sim.analysis.affine_folds import proves_full_store
from gpu_perf_sim.composition import simulate_serial
from gpu_perf_sim.op_sim.profile import HardwareProfile, compile_profile
from gpu_perf_sim.spec import ConstInt, ax

pytest.importorskip("islpy")
from validation.serial_experiment import consume, row_sum
from validation.serial_reference import compare_joined


@pytest.fixture(scope="module")
def profile():
    path = Path(__file__).resolve().parents[1] / "profiles/metax/c550_hw_profile_v1_3.json"
    return compile_profile(HardwareProfile.from_json(path.read_text()))


@pytest.fixture(scope="module")
def pair():
    return row_sum(128, 32), consume(128, "Y", "Z")


def test_one_capture_and_separate_calls_agree(profile, pair):
    run = simulate_serial(pair, profile)
    check = compare_joined(run.results, profile)
    assert check["matched"], check
    assert check["intermediate_bytes"] == {"Y": 512}
    assert run.peak_transient_bytes == run.peak_intermediate_bytes == 512
    assert run.peak_workspace_bytes == 0
    assert len(run.kernel_pure_us) == 2
    assert run.timing.T_kernel_pure_us == pytest.approx(sum(run.kernel_pure_us))
    assert run.timing.graph_segments == 1
    assert run.contexts[1].input_l2_warm_bytes == {"Y": 512}
    assert run.results[1].operator_result.composition.l2.input_l2_warm_bytes_applied == {"Y": 512}
    assert [p.kernel_id.split("/")[0] for p in run.phases] == ["0", "0", "1"]
    assert run.phases[-1].start_us == pytest.approx(run.kernel_pure_us[0])
    assert run.phases[-1].end_us <= run.timing.T_kernel_pure_us + 1e-10
    assert not compare_joined(tuple(reversed(run.results)), profile)["supported"]


def test_cold_counterfactual_detects_lost_link(profile, pair):
    cold = simulate_serial(pair, profile, carry_outputs=False)
    assert "1:Y:cold_assumption" in cold.limitations
    comparison = compare_joined(cold.results, profile)
    assert comparison["supported"] and not comparison["matched"]
    assert comparison["delta"]["hbm_read_bytes"] == -512


def test_transient_lifetimes_and_relabeling(profile):
    def run(names):
        return simulate_serial(tuple(consume(128, a, b) for a, b in zip(names, names[1:])), profile,
                               evaluation_budget=4)
    first = run("ABCDE")
    other = run("ZYXWV")
    for result in (first, other):
        assert result.peak_intermediate_bytes == 1024  # two live, not three allocated over time
        assert result.peak_transient_bytes == 1024
        assert compare_joined(result.results, profile)["matched"]
    assert first.kernel_pure_us == other.kernel_pure_us
    assert first.timing.T_graph_replay_us == other.timing.T_graph_replay_us


@pytest.mark.parametrize("carry", [False, True])
def test_uninitialized_output_not_treated_as_cold(profile, carry):
    spec = row_sum(2, 8)
    x, y = spec.tensors
    partial = replace(spec, tensors=(x, replace(y, shape=(8,))))
    with pytest.raises(ValueError, match="complete initialization"):
        simulate_serial((partial, consume(8, "Y", "Z")), profile, carry_outputs=carry)


def test_isl_store_coverage_checks_coordinates_not_only_extents():
    spec = row_sum(8, 16)
    stmt, = spec.body
    def covers(index):
        return proves_full_store(replace(spec, body=(replace(stmt, indices=(index,)),)), "Y")
    assert covers(7 - ax("i"))
    assert not covers(ConstInt(0))
    assert not covers(ax("i") + 1)


def test_reject_ambiguous_storage_and_invalid_calls(profile, pair):
    with pytest.raises(ValueError, match="Incompatible"):
        simulate_serial((pair[0], consume(256, "Y", "Z")), profile)
    with pytest.raises(ValueError, match="overwrite"):
        simulate_serial((pair[0], pair[0]), profile)
    with pytest.raises(ValueError, match="at least one"):
        simulate_serial((), profile)
    with pytest.raises(ValueError, match="binding"):
        simulate_serial(pair, profile, bindings=())
    with pytest.raises(TypeError, match="ordered"):
        simulate_serial(set(), profile)


def test_device_only_selection_and_bill(pair, profile):
    import json
    from gpu_perf_sim.search import simulate_workload
    from gpu_perf_sim.op_sim.specs import ExecutionContext

    single = simulate_workload(pair[0], profile, ExecutionContext(
        "cold", timing_mode="pure_kernel", cache_protocol="stage2_carried"))
    one = simulate_serial(pair[:1], profile, selection_objective="pure_kernel")
    chain = simulate_serial(pair, profile, selection_objective="pure_kernel")
    assert single.selected_objective_us == pytest.approx(one.T_hw_attainable_us)
    assert one.T_hw_attainable_us == chain.kernel_pure_us[0]
    assert one.resource_bill()["calls"][0] == chain.resource_bill()["calls"][0]
    for run in (one, chain):
        assert all(r.selection_objective == "pure_kernel" and r.selected_objective_us ==
                   pytest.approx(r.operator_result.T_hw_attainable_us) for r in run.results)
        bill = json.loads(json.dumps(run.resource_bill(), allow_nan=False))
        assert bill["T_hw_attainable_us"] == pytest.approx(sum(bill["kernel_pure_us"]))
        assert bill["totals"]["kernel_launches"] == len(bill["kernel_pure_us"])
        for field in ("hbm_read_bytes", "hbm_write_bytes"):
            assert bill["totals"][field] == sum(p[field] for p in bill["phases"])
        assert bill["totals"]["hbm_read_bytes"] == 128 * 32 * 4
        assert bill["peak_workspace_bytes"] == 0
        assert all(p["comm_engine_occupancy"]["nic_egress_frac"] == 0 for p in bill["phases"])
    assert one.peak_transient_bytes == 0
    assert chain.peak_intermediate_bytes == chain.peak_transient_bytes == 512
    assert chain.resource_bill()["calls"][1]["l2"]["input_l2_warm_bytes_applied"] == {"Y": 512}
    assert compare_joined(chain.results, profile)["matched"]
    assert simulate_serial(pair, profile, selection_objective="pure_kernel").resource_bill() == chain.resource_bill()


def test_missing_local_objective_never_priced_as_success(pair, profile, monkeypatch):
    from gpu_perf_sim.composition import serial

    with pytest.raises(ValueError, match="local objective"):
        simulate_serial(pair, profile, selection_objective="graph_replay")
    original = serial.simulate_workload

    def unpriced(*args, **kwargs):
        return replace(original(*args, **kwargs), selected_objective_us=None)

    monkeypatch.setattr(serial, "simulate_workload", unpriced)
    with pytest.raises(ValueError, match="no priced plan"):
        simulate_serial(pair, profile, selection_objective="pure_kernel")
