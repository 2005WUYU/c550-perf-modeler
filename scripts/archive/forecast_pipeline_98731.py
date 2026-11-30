"""Record the public four-field GEMM forecast, including every enumerated candidate evaluated by the engine."""

import argparse
from dataclasses import asdict
import gzip
import json
from unittest.mock import patch

from c550_projection_98621 import EVIDENCE
from perf_modeler.core import engine
from source_operator_round import forecast, write_json

ROUND = "pipeline-98731"
SHAPES = {"aligned": (704, 1792, 1536), "more_ctas": (1152, 2304, 1024), "heldout": (640, 2816, 992)}


def manifest():
    cases = []
    for case_id, (m, n, k) in SHAPES.items():
        cases.append(
            {
                "case_id": case_id,
                "code": "def projection(x, weight): return x @ weight.T",
                "inputs": {
                    "x": {"shape": [m, k], "dtype": "bf16"},
                    "weight": {"shape": [n, k], "dtype": "bf16"},
                },
                "outputs": {"shape": [m, n], "dtype": "bf16"},
                "precision": {"min_mul_dtype": "bf16", "min_acc_dtype": "fp32", "atol": 1e-5, "rtol": 0.016},
            }
        )
    return {"seed": 98731, "cases": cases}


def snapshot(version):
    manifest_path = EVIDENCE / f"{ROUND}-manifest.json"
    if not manifest_path.exists():
        write_json(manifest_path, manifest())
    candidates = {}
    check = engine.check_constraints_and_occupancy
    cost = engine.evaluate_strategy_cost

    def record_constraints(*args, **kwargs):
        ok, code, detail, occ = check(*args, **kwargs)
        spec, strategy = kwargs["spec"], kwargs["strategy"]
        shape = tuple(t.shape for t in spec.tensors if t.role != "output")
        candidates.setdefault(shape, {})[strategy] = {"valid": ok, "constraint": code}
        return ok, code, detail, occ

    def record_cost(*args, **kwargs):
        duration, floor, stages = cost(*args, **kwargs)
        spec, strategy = kwargs["spec"], kwargs["strategy"]
        shape = tuple(t.shape for t in spec.tensors if t.role != "output")
        candidates[shape][strategy].update(latency_us=duration, ideal_resource_us=floor)
        return duration, floor, stages

    with patch.object(engine, "check_constraints_and_occupancy", record_constraints), patch.object(
        engine, "evaluate_strategy_cost", record_cost
    ):
        report = forecast(manifest_path)
    write_json(EVIDENCE / f"{ROUND}-{version}.json", report)
    ledger = {
        str(key): [{"strategy": asdict(strategy), **result} for strategy, result in vals.items()]
        for key, vals in candidates.items()
    }
    with gzip.open(EVIDENCE / f"{ROUND}-{version}-candidates.json.gz", "wt") as writer:
        json.dump(ledger, writer, separators=(",", ":"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    snapshot(parser.parse_args().version)
