"""Reprice stored plans under independent changes to CTA ownership and stride scope."""
import argparse
import json
from contextlib import nullcontext
from dataclasses import asdict, replace
from unittest.mock import patch

from source_operator_round import ROOT, read_json, write_json
from perf_modeler.core import cost_estimator
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.stage_graph import is_stage_standalone_kernel
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import _apply_precision
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import AxisRole, ExecutionMode, StageKind


def replay(prefix):
    evidence = ROOT / 'build/operator_evidence'
    case = read_json(evidence / f'{prefix}-manifest.json')['cases'][0]
    archived = [read_json(evidence / f'{prefix}-{version}.json')['cases'][0]['report']
                for version in ('before', 'after')]
    profile = HardwareProfile.load_json(str(ROOT / 'profiles/c550_operator_profile.json'))
    spec = extract_kernel_spec(read_tensor_function(case['code']), case['inputs'],
                               execution_mode=ExecutionMode.STREAM_AMORTIZED)
    _apply_precision(spec.numerical_contract, case['precision'])
    points = generate_candidate_strategies(spec, wave_size=profile.quota.wave_size,
                                           available_units=profile.compute.units)
    known = {json.dumps(asdict(p), sort_keys=True): p for p in points}
    old, new = [known[json.dumps({'stage_tile_sizes': [], **report['selected']['strategy']},
                                 sort_keys=True)] for report in archived]
    dag = next(d for d in spec.candidate_dags if d.dag_id == old.dag_id)
    assert new.dag_id == old.dag_id
    axes = dag.axis_map()
    split_batch = tuple((axis, new.tile_dict()[axis] if axes[axis].role == AxisRole.BATCH else tile)
                        for axis, tile in old.tile_sizes)
    read_stride = max(t.stride_elements for t in spec.tensors if t.role in {'weight', 'input', 'inout'})
    write_stride = max(t.stride_elements for t in spec.tensors if t.role in {'output', 'inout'})
    original_traffic = cost_estimator.compute_stage_traffic

    def global_stride_control(**kwargs):
        # Restore the former graph-wide maximum in its original fallback branch only.
        stats, merged = original_traffic(**kwargs)
        if stats.layout_plan is None and not (kwargs['stage'].kind == StageKind.MMA_LOOP
                                              and stats.smem_stage_load_bytes > 0):
            stats = replace(stats, materialized_read_stride=max(read_stride, stats.materialized_read_stride),
                            materialized_write_stride=max(write_stride, stats.materialized_write_stride))
        return stats, merged

    def price(point, graph_stride=False):
        ok, code, detail, occ = check_constraints_and_occupancy(spec, dag, point, profile)
        if not ok:
            raise ValueError((code, detail))
        independent = all(is_stage_standalone_kernel(dag, s, point) for s in dag.stages)
        with (patch.object(cost_estimator, 'compute_stage_traffic', global_stride_control)
              if graph_stride else nullcontext()):
            total, _, stages = cost_estimator.evaluate_strategy_cost(
                spec, dag, point, occ, profile, force_unfused_stages=independent)
        return {'predicted_us': round(total, 3), 'stages': [
            {'id': s.stage_id, 'grid': s.grid_blocks, 'active_cu': s.active_compute_units,
             'stage_us': s.stage_total_us, 'effective_bw_gbs': s.effective_hbm_bw_gbs}
            for s in stages]}

    scenarios = {
        'old_tiles_graph_wide_stride': price(old, graph_stride=True),
        'old_tiles': price(old),
        'batch_only': price(replace(old, tile_sizes=split_batch)),
        'row_only': price(replace(old, stage_tile_sizes=new.stage_tile_sizes)),
        'batch_and_row': price(replace(old, tile_sizes=split_batch, stage_tile_sizes=new.stage_tile_sizes)),
        'reselected_all': price(new),
        'reselected_graph_wide_stride': price(new, graph_stride=True),
    }
    return {'case_id': case['case_id'], 'scope': 'fixed-policy static same-stream predictions in microseconds',
            'historical_selected_us': [r['predicted_us'] for r in archived],
            'graph_stride_control': {'read_elements': read_stride, 'write_elements': write_stride,
                                     'scope': 'historical fallback only; all other current code identical'},
            'fixed_plan': archived[0]['selected']['strategy'], 'scenarios': scenarios}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', help='prefix of manifest.json, before.json and after.json in operator_evidence')
    parser.add_argument('--out', help='destination for a new model revision')
    args = parser.parse_args()
    destination = args.out or f'build/operator_evidence/{args.prefix}-geometry-attribution.json'
    write_json(ROOT / destination, replay(args.prefix))
