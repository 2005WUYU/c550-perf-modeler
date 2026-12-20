"""CPU-only checks for a separate two-load row-fold timing control."""
import gzip

import pytest

from gpu_perf_sim.op_sim.plans import ProgramPlan
from gpu_perf_sim.validation.plan_check import fold, fold_overlap as experiment, freeze


def test_archived_forecast_format_and_identity(tmp_path, monkeypatch):
    saved = experiment.read_forecast()
    packed = tmp_path / "r3/reduce_tail.json.gz"
    packed.parent.mkdir()
    packed.write_bytes(gzip.compress(freeze.encode(saved)))
    monkeypatch.setattr(experiment, "DATA", tmp_path)
    assert experiment.read_forecast() == experiment.read_forecast(packed) == saved
    packed.write_bytes(gzip.compress(b"{}"))
    with pytest.raises(ValueError, match="forecast changed"):
        experiment.read_forecast()


def test_issue_pair_preserves_row_geometry_and_tail():
    saved = experiment.read_forecast()
    record = saved["records"][0]
    width = saved["args"]["width"]
    plan = ProgramPlan.from_dict(record["evaluated"]["plan"])
    original, _ = fold.emit_fold(plan, **saved["args"])
    code = experiment.sources(saved)
    assert code["original"] == original
    a = code["immediate"].splitlines()
    b = code["deferred"].splitlines()
    i = a.index("            float x1 = ptr[64];")
    assert a[i-1] == a[i+1] == "            __builtin_mxc_arrive(64);"
    a[i-1], a[i] = a[i], a[i-1]
    assert a == b
    assert "if (lane < 61) acc += fabsf(baseptr[4032]);" in code["immediate"]
    for lane in range(64):
        indices = [k * 128 + d + lane for k in range(31) for d in (0, 64)]
        indices += [3968 + lane] + ([4032 + lane] if lane < 61 else [])
        assert indices == list(range(lane, width, 64))
    record["plan_hash"] = "modified"
    with pytest.raises(ValueError, match="reference plan"):
        experiment.sources(saved)


def test_only_one_adjacent_64_bit_swap_is_accepted():
    a, b = b"0"*8, b"1"*8
    assert experiment.verify_swap(a+a+b+a, a+b+a+a) == 8
    for bad in (a+a+b+a, a+b+a+b, a+b, b+a+a+a):
        with pytest.raises(ValueError):
            experiment.verify_swap(a+a+b+a, bad)


def test_idle_pci_guard():
    log = "| 2 MetaX C550 | 2 Off | 0000:48:00.0 | 0% Disabled |\n| Available |\n| no process found |"
    experiment.check_idle(log)
    for old, new in [("48:", "49:"), ("0%", "10%"), ("Available", "Offline"),
                     ("no process found", "other process")]:
        with pytest.raises(RuntimeError):
            experiment.check_idle(log.replace(old, new))
