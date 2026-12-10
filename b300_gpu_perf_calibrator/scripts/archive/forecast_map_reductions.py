"""Add physical row-ownership and previous-schedule controls to a signed public pool."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from c550_map_reduce_capture import binding,row_program
from forecast_operator_choices import (DEFAULT_PROFILE, ExecutionMode, HardwareProfile, PerfModelingPlatform,
                                      _apply_precision, extract_kernel_spec, pack, read_tensor_function)
from source_operator_round import read_json, timestamp, write_json


def attach_controls(manifest, before, pool, plans, single_cta=False):
    profile = HardwareProfile.load_json(str(DEFAULT_PROFILE))
    for case,old,ranking,row in zip(manifest["cases"],before["cases"],pool,plans["cases"],strict=True):
        spec = extract_kernel_spec(read_tensor_function(case["code"]),case["inputs"],execution_mode=ExecutionMode.STREAM_AMORTIZED)
        _apply_precision(spec.numerical_contract,case["precision"])
        dags = {d.dag_id:d for d in spec.candidate_dags}
        result = PerfModelingPlatform(profile,equivalence_band_pct=float("inf"),top_k_limit=2500*len(dags),
                                      price_independent_launches=True).evaluate_kernel(spec)
        plans_here = row["implementations"]
        selected = row_program(plans_here["selected"])
        original = old["report"]["selected"]["strategy"]
        # Ignore newer fields that are empty by default in a historical strategy.
        def same_earlier(strategy):
            return all(strategy.get(k)==v for k,v in original.items())
        for evaluated,signed in zip(result.top_k_equivalent_cluster,ranking["ranked"],strict=True):
            if json.loads(json.dumps(asdict(evaluated.strategy)))!=signed["strategy"] or evaluated.predicted_latency_us!=signed["predicted_us"]:
                raise ValueError("Current ranking differs from the signed pool")
            physical = next((s.wave_reduction for s in evaluated.stage_breakdowns if s.wave_reduction),None)
            if not physical or any(mode.startswith("smem") for _,mode in evaluated.strategy.edge_residences):
                continue
            label = None
            if "different_row_ownership" not in plans_here and ((physical.get("waves_per_row",1)>1) != (selected.get("waves_per_row",1)>1)):
                label = "different_row_ownership"
            is_single_cta = (single_cta and "single_cta_implementation" not in row
                             and physical.get("joint_register_stream") and physical["grid_blocks"] == 1
                             and all(mode == "register_retain" for _, mode in evaluated.strategy.edge_residences))
            if is_single_cta and label is None:
                label = "single_cta_stream"
            previous = same_earlier(signed["strategy"])
            if not label and not previous:
                continue
            candidate = pack(dags[evaluated.strategy.dag_id],evaluated,profile)
            _, cfg = binding(0, case, candidate)
            match = next((name for name,p in plans_here.items() if binding(0,case,p)[1] == cfg),None)
            name = match or label or "previous"
            if not match:
                plans_here[name] = candidate
            if is_single_cta:
                row["single_cta_implementation"] = name
            if previous:
                row["previous_physical_implementation"] = name
        if single_cta:
            signatures = {}
            aliases = {}
            for name,candidate in list(plans_here.items()):
                _, config = binding(0, case, candidate)
                signature = json.dumps(config,sort_keys=True)
                if signature in signatures:
                    aliases[name] = signatures[signature]
                    del plans_here[name]
                else:
                    signatures[signature] = name
            for field in ("previous_physical_implementation","single_cta_implementation"):
                row[field] = aliases.get(row[field], row[field])
    plans["controls_saved_at"] = timestamp()
    return plans


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","before","pool","plans"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--single-cta",action="store_true")
    a = parser.parse_args()
    write_json(a.plans,attach_controls(*(read_json(p) for p in (a.manifest,a.before,a.pool,a.plans)),single_cta=a.single_cta))
