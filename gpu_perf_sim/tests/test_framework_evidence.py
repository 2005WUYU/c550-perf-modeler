"""Offline regression for the first sealed framework experiment."""
import hashlib
import json
from pathlib import Path

import pytest

from validation.framework.score import compare, score


ROOT = Path(__file__).resolve().parents[1] / "validation/framework"


@pytest.fixture
def evidence():
    return (ROOT / "forecast.json").read_bytes(), json.loads((ROOT / "measurements.json").read_bytes())


def test_frozen_scores_and_geometry(evidence):
    raw, obs = evidence
    result = score(ROOT)
    assert result["forecast_sha256"] == "4cd260811cd833ac699977bd45e4f2ff50866f01f66b3880f7176279045a3a55"
    assert hashlib.sha256((ROOT / "measurements.json").read_bytes()).hexdigest() == (
        "08bd1a4683869fc51b7df47a52950773a87fd6b2608007a02dfaf96d72de738a"
    )
    obs["cases"].reverse()
    assert compare(raw, obs) == result
    assert len(result["cases"]) == 6
    assert len(result["faster_placement"]) == 3
    for mode, expected in (("eager", 11.9270838816), ("graph", 10.8801194987)):
        assert result["summary"][mode]["scored"] == 6
        assert result["summary"][mode]["mdape_pct"] == pytest.approx(expected)
        for pair in result["faster_placement"]:
            assert pair[mode] == {"predicted": "after", "measured": "after", "match": True}
    for case in result["cases"]:
        assert not case["issues"] and case["kernel_match"] is False
        assert case["faster_mode"] == {"predicted": "eager", "measured": "eager", "match": True}


def test_digest_and_case_guards(evidence):
    raw, obs = evidence
    with pytest.raises(ValueError, match="forecast_sha256"):
        compare(raw + b" ", obs)
    with pytest.raises(ValueError, match="duplicate"):
        compare(raw, dict(obs, cases=obs["cases"] * 2))
    obs["cases"].pop()
    with pytest.raises(ValueError, match="missing"):
        compare(raw, obs)
    # Dropping the same case on both sides still violates the frozen design.
    pred = json.loads(raw)
    pred["cases"].pop()
    shortened = json.dumps(pred).encode()
    obs["forecast_sha256"] = hashlib.sha256(shortened).hexdigest()
    with pytest.raises(ValueError, match="design mismatch"):
        compare(shortened, obs)


@pytest.mark.parametrize("checks", [[True] * 3, [True, False, True, True], [True, True, True, 1]])
def test_invalid_numerics_keep_case_but_exclude_times(evidence, checks):
    raw, obs = evidence
    obs["cases"][0]["checks"] = checks
    result = compare(raw, obs)
    first = result["cases"][0]
    assert first["issues"] and first["faster_mode"]["match"] is None
    for mode in ("eager", "graph"):
        assert result["summary"][mode]["scored"] == 5
        assert first[mode]["device_median_us"] is first[mode]["ape_pct"] is None
        assert result["faster_placement"][0][mode]["measured"] is None


def test_incomplete_rounds_exclude_only_affected_mode(evidence):
    raw, obs = evidence
    obs["cases"][0]["samples"]["graph"].pop()
    result = compare(raw, obs)
    first = result["cases"][0]
    assert first["issues"] and first["graph"]["sample_count"] == 11
    assert first["graph"]["ape_pct"] is None and first["eager"]["ape_pct"] is not None
    assert result["summary"]["graph"]["scored"] == 5
    assert result["summary"]["eager"]["scored"] == 6


def test_kernel_geometry_preserves_multiplicity_and_ignores_enumeration_order(evidence):
    raw, obs = evidence
    calls = json.loads(raw)["cases"][0]["calls"]
    nodes = [{"kind": 0, "grid": k["grid"], "block": [k["threads"] // 2, 2, 1]}
             for call in calls for k in call["kernels"]]
    assert nodes[0] == nodes[1] != nodes[2]
    obs["cases"][0]["nodes"] = nodes
    assert compare(raw, obs)["cases"][0]["kernel_order_match"] is True
    nodes.reverse()
    case = compare(raw, obs)["cases"][0]
    assert case["kernel_match"] is True and case["kernel_order_match"] is False
    nodes.pop()
    assert compare(raw, obs)["cases"][0]["kernel_match"] is False
    obs["cases"][0]["nodes"] = None
    assert compare(raw, obs)["cases"][0]["kernel_match"] is None
