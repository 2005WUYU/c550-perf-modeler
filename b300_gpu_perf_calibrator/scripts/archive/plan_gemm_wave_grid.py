"""Predict inference projections before measuring alternate accumulator-owner layouts."""
from argparse import ArgumentParser
from pathlib import Path
from random import Random

from c550_projection_98621 import native_config
from source_operator_round import (
    DEFAULT_PROFILE, ROOT, fingerprint, predictor_fingerprint, timestamp, write_json,
)
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.profile_schema import HardwareProfile


def contracts(seed):
    rng = Random(seed)
    dimensions = [(rng.randrange(low, high), 128 * rng.randrange(16, 73),
                   128 * rng.randrange(9, 42))
                  for low, high in ((11, 37), (65, 113), (145, 208), (221, 286), (319, 380), (421, 516))]
    for m, n, k in dimensions:
        def tensor(*shape):
            return {"shape": list(shape), "dtype": "bf16"}

        yield (m, n, k), {
            "code": "def projection(x, weight):\n    return F.linear(x, weight)",
            "inputs": {"x": tensor(m, k), "weight": tensor(n, k)},
            "outputs": tensor(m, n),
            "precision": {"min_acc_dtype": "fp32", "rtol": 0.016, "atol": 1e-5},
        }


def plans(seed):
    profile = HardwareProfile.load_json(str(DEFAULT_PROFILE))
    result = {"round_id": "gemm-wave-grid", "created_at": timestamp(), "seed": seed,
              "model_sha256": predictor_fingerprint(), "profile_sha256": fingerprint(DEFAULT_PROFILE.read_bytes()),
              "cases": []}
    for (m, n, k), contract in contracts(seed):
        forecast = evaluate_source(**contract, profile=profile)
        selected = forecast["selected"]
        strategy = selected["strategy"]
        stage, = selected["stages"]
        issue = stage["matrix_loop"] or {}
        shared = issue.get("shared_operand_issue", {})
        grid = shared.get("wave_owner_grid")
        config = native_config(strategy, (1, m, n, k))
        config.extend([1, strategy["pipeline_stages"] - 1, 0, strategy.get("panel_group_size") or 1])
        edge = config.copy()
        edge[16] = 1
        row_waves = grid[0] if grid else 0
        programs = {
            "linear_full_tile": [*config, 0, 0],
            "linear_live_fragments": [*edge, 0, 0],
            "dynamic_live_fragments": [*edge, row_waves, 0],
            "selected": [*edge, row_waves, 1],
        }
        result["cases"].append({
            "case_id": f"m{m}_n{n}_k{k}", "dims": [m, n, k], "contract": contract,
            "precision": contract["precision"], "programs": programs, "fragment_grid": grid,
            "predicted_us": forecast["device_body_us"], "strategy": strategy,
            "stage": stage,
        })
        print(result["cases"][-1]["case_id"], forecast["device_body_us"], grid, flush=True)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=98847)
    parser.add_argument("--output", type=Path, default=ROOT/"build/operator_evidence/gemm-wave-grid-plans.json")
    args = parser.parse_args()
    write_json(args.output, plans(args.seed))
