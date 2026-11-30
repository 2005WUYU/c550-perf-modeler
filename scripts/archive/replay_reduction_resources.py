"""Record fixed-strategy local occupancy on either side of a reduction cost-model change."""
import argparse
from unittest.mock import patch

from replay_stage_geometry import replay
from source_operator_round import ROOT, write_json
from perf_modeler.core import cost_estimator
from perf_modeler.schemas.types import StageKind


def capture(prefix):
    stages = []
    original = cost_estimator.derive_stage_occupancy

    def observe(dag, stage, *args, **kwargs):
        occ = original(dag, stage, *args, **kwargs)
        if stage.kind == StageKind.REDUCTION_LOOP:
            stages.append({'id': stage.stage_id, 'shared_bytes_per_cta': occ.shared_mem_bytes_per_block,
                           'live_registers_per_thread': occ.live_registers_per_thread,
                           'allocated_registers_per_thread': occ.allocated_registers_per_thread,
                           'resident_ctas_per_cu': occ.blocks_per_cu_residency, 'grid': occ.grid_blocks})
        return occ

    with patch.object(cost_estimator, 'derive_stage_occupancy', observe):
        result = replay(prefix)
    observations = iter(stages)
    observed_ids = {stage["id"] for stage in stages}
    records = {}
    for name, scene in result['scenarios'].items():
        reductions = []
        for stage in scene['stages']:
            if stage['id'] in observed_ids:
                row = next(observations)
                assert row['id'] == stage['id']
                reductions.append({**row, 'stage_us': stage['stage_us']})
        records[name] = {'same_stream_us': scene['predicted_us'], 'reductions': reductions}
    return {'case_id': result['case_id'], 'scope': 'fixed source strategies, static cost-model replay',
            'scenarios': records}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    write_json(ROOT / args.out, capture(args.prefix))
