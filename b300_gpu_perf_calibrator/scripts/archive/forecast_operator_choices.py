"""Save ranked source-level strategies and select different executable plans before profiling."""
import argparse
from dataclasses import asdict, replace
import gzip
import json
import math
from pathlib import Path

from source_operator_round import DEFAULT_PROFILE, fingerprint, forecast, read_json, timestamp, write_json
from perf_modeler.core.engine import PerfModelingPlatform
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.stage_graph import compute_stage_grid_blocks, is_stage_standalone_kernel
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import _apply_precision, _kernel_body
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import ExecutionMode, ResidencePolicy


def geometry(s, rows):
    widths = gemm_widths(s)
    groups = min(s['group_m'], math.ceil(rows / widths[0])) if widths else s['group_m']
    return (tuple(tuple(item) for item in s['tile_sizes']), s['block_threads'], groups,
            s['pipeline_stages'], tuple(tuple(item) for item in s['edge_residences']),
            s['row_vector_elements'], s['axis_vector_elements'])


def gemm_widths(s):
    return tuple(size for axis, size in s['tile_sizes'] if axis.startswith(('M', 'N', 'K')))


def pack(dag, ev, profile):
    body, scope = _kernel_body(dag, ev, profile)
    return {'predicted_us': ev.predicted_latency_us, 'device_body_us': body, 'body_scope': scope,
            'strategy': asdict(ev.strategy), 'occupancy': asdict(ev.occupancy),
            'stages': [asdict(s) for s in ev.stage_breakdowns],
            'stage_ctas': [compute_stage_grid_blocks(dag, s, ev.strategy) for s in dag.stages],
            'standalone': [is_stage_standalone_kernel(dag, s, ev.strategy) for s in dag.stages]}


def select(candidates, old_plan, rows):
    # A Triton CTA exposes tile, group, warps and stages. Different abstract memory engines
    # can compile to the same kernel, so they cannot by themselves define another trial.
    chosen = {'selected': candidates[0]}
    selected = candidates[0]['strategy']
    kinds = gemm_widths(selected)
    if kinds:
        old = next((c for c in candidates if c['strategy'] == old_plan), None)
        if old and geometry(old_plan, rows) != geometry(selected, rows):
            chosen['previous'] = old
        for label, predicate in (
            ('alternate_k_panel', lambda s: gemm_widths(s)[-1] != kinds[-1]),
            ('alternate_output_tile', lambda s: gemm_widths(s)[:2] != kinds[:2]),
            ('alternate_grid', lambda s: True),
        ):
            if len(chosen) >= 3:
                break
            existing = {geometry(p['strategy'], rows) for p in chosen.values()}
            alt = next((p for p in candidates if geometry(p['strategy'], rows) not in existing
                        and gemm_widths(p['strategy']) and predicate(p['strategy'])), None)
            if alt:
                chosen[label] = alt
    return chosen


def epilogue_controls(spec, result, dags, candidates, profile):
    def residence(candidate):
        return [policy for _, policy in candidate['strategy']['edge_residences']]
    best_fused = next(c for c in candidates if residence(c) == ['register_retain'])
    best_materialized = next(c for c in candidates if residence(c) == ['materialize_global'])
    best = candidates[0]
    # Keep the accumulator-owned GEMM schedule fixed, including group order, wave
    # count, vector width and pipeline. Change only the lifetime of its output.
    anchor = best if residence(best) in (['register_retain'], ['smem_tile']) else best_fused
    fused_eval = next(ev for ev in result.top_k_equivalent_cluster
                      if json.loads(json.dumps(asdict(ev.strategy))) == anchor['strategy'])
    sigma = fused_eval.strategy
    dag = dags[sigma.dag_id]
    chosen = {'selected':best}
    alternatives = [('same_tile_materialized', ResidencePolicy.MATERIALIZE_GLOBAL),
                    ('same_tile_shared', ResidencePolicy.SMEM_TILE)]
    if residence(anchor) == ['smem_tile']:
        alternatives[1] = ('same_tile_register', ResidencePolicy.REGISTER_RETAIN)
    for name, policy in alternatives:
        match = replace(sigma,edge_residences=tuple((eid,policy) for eid,_ in sigma.edge_residences))
        feasible,_,reason,occ = check_constraints_and_occupancy(spec,dag,match,profile)
        if not feasible:
            raise ValueError(reason)
        total, lower, stages = evaluate_strategy_cost(spec,dag,match,occ,profile,
                                                      force_unfused_stages=policy == ResidencePolicy.MATERIALIZE_GLOBAL)
        chosen[name] = pack(dag,replace(fused_eval,strategy=match,occupancy=occ,predicted_latency_us=total,
                                        naive_lower_bound_us=lower,stage_breakdowns=stages),profile)
    if best != best_fused:
        chosen['best_fused'] = best_fused
    chosen['best_materialized'] = best_materialized
    return chosen


def diverse_controls(spec, result, dags, candidates, profile):
    best = candidates[0]
    if any(e.accumulator_epilogue for dag in dags.values() for e in dag.edges):
        return epilogue_controls(spec, result, dags, candidates, profile)
    s = best['strategy']
    # Keep arithmetic, residency, and communication fixed. Compare a different
    # output-grid shape; if the grid is fixed, compare active threads or inner tile.
    same_family = [c for c in candidates if all(c['strategy'][k] == s[k] for k in
                   ('dag_id','edge_residences','movement_engine','reduction_policy','split_k'))]
    for changes in (lambda c: c['stage_ctas'] != best['stage_ctas'],
                    lambda c: c['strategy']['block_threads'] != s['block_threads'],
                    lambda c: c['strategy']['tile_sizes'] != s['tile_sizes']):
        other = next((c for c in same_family if changes(c)), None)
        if other:
            return {'selected':best, 'alternate_grid':other}
    return {'selected':best}


def plan(manifest_path, before_path, after_path, pool_path, compare_epilogues=False, diverse=False,
         profile_path=DEFAULT_PROFILE, compare_row_vectors=False):
    manifest = read_json(manifest_path)
    before = read_json(before_path)
    after = forecast(manifest_path, profile_path)
    profile = HardwareProfile.load_json(str(profile_path))
    rows, pools = [], []
    for contract, earlier, selected in zip(manifest['cases'], before['cases'], after['cases']):
        source = read_tensor_function(contract['code'])
        spec = extract_kernel_spec(source, contract['inputs'], execution_mode=ExecutionMode.STREAM_AMORTIZED)
        _apply_precision(spec.numerical_contract, contract['precision'])
        dags = {dag.dag_id: dag for dag in spec.candidate_dags}
        engine = PerfModelingPlatform(profile, equivalence_band_pct=float('inf'), top_k_limit=2500 * len(dags),
                                      price_independent_launches=True)
        result = engine.evaluate_kernel(spec)
        candidates = [pack(dags[ev.strategy.dag_id], ev, profile) for ev in result.top_k_equivalent_cluster]
        # Normalize dataclass tuple fields just as the regular public JSON forecast does.
        candidates = json.loads(json.dumps(candidates))
        report = selected['report']
        if candidates[0]['strategy'] != json.loads(json.dumps(report['selected']['strategy'])):
            raise ValueError('public entry and ranked pool chose different strategies')
        pools.append({'case_id': contract['case_id'], 'generated': result.total_candidates_generated,
                      'ranked': [{'strategy': c['strategy'], 'predicted_us': c['predicted_us'],
                                  'device_body_us': c['device_body_us']} for c in candidates]})
        rows_of_x = next(iter(contract['inputs'].values()))['shape'][-2]
        if diverse:
            chosen = diverse_controls(spec,result,dags,candidates,profile)
            if compare_row_vectors:
                winner = candidates[0]['strategy']
                alt = next((c for c in candidates if c['strategy']['dag_id'] == winner['dag_id']
                            and c['strategy']['edge_residences'] == winner['edge_residences']
                            and bool(c['strategy']['row_vector_elements']) != bool(winner['row_vector_elements'])), None)
                if alt and all(alt['strategy'] != v['strategy'] for v in chosen.values()):
                    chosen['alternate_lane_layout'] = alt
            old_strategy = earlier['report']['selected']['strategy']
            if not any(c['strategy'] == old_strategy for c in chosen.values()):
                previous = next((c for c in candidates if c['strategy'] == old_strategy), None)
                if previous:
                    chosen['previous'] = previous
        elif compare_epilogues:
            chosen = epilogue_controls(spec,result,dags,candidates,profile)
        else:
            chosen = select(candidates, earlier['report']['selected']['strategy'], rows_of_x)
        rows.append({'case_id': contract['case_id'], 'implementations': chosen, 'eager': report['eager_reference']})
    write_json(after_path, after)
    with gzip.open(pool_path, 'wt') as stream:
        json.dump(pools, stream, separators=(',', ':'))
    return {'created_at': timestamp(), 'manifest_sha256': after['manifest_sha256'],
            'model_sha256': after['model_sha256'], 'profile_sha256': after['profile_sha256'],
            'before_sha256': fingerprint(before_path.read_bytes()), 'after_sha256': fingerprint(after_path.read_bytes()),
            'pool_sha256': fingerprint(pool_path.read_bytes()), 'cases': rows}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'before', 'after', 'pool', 'plans'):
        p.add_argument(name, type=Path)
    p.add_argument('--epilogues', action='store_true')
    p.add_argument('--diverse', action='store_true')
    p.add_argument('--compare-row-vectors', action='store_true')
    p.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    args = p.parse_args()
    write_json(args.plans, plan(args.manifest, args.before, args.after, args.pool, args.epilogues, args.diverse, args.profile, args.compare_row_vectors))
