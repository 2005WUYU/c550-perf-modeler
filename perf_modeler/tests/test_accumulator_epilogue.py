import unittest
from dataclasses import replace
from pathlib import Path

from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.stage_graph import compute_stage_grid_blocks
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import ReductionPolicy, ResidencePolicy
from scripts.forecast_row_tile_control import saved_strategy


class AccumulatorEpilogueTest(unittest.TestCase):
    def setUp(self):
        self.inputs = {name: {'shape': dims, 'dtype': 'bf16'} for name, dims in
                       [('x', [48, 32]), ('w', [32, 48]), ('rhs', [48])]}
        self.profile = HardwareProfile.load_json(str(Path(__file__).resolve().parents[2] /
                                                    'profiles/c550_operator_profile.json'))

    def extract(self, expression):
        code = 'def op(x, w, rhs):\n    y = x @ w\n    return ' + expression
        spec = extract_kernel_spec(read_tensor_function(code), self.inputs)
        return code, spec, next(d for d in spec.candidate_dags if d.dag_id == 'fused_kernel')

    def test_same_index_and_channel_broadcast_have_one_mma_grid(self):
        code, spec, dag = self.extract('(y + rhs).relu()')
        edge, = dag.edges
        self.assertTrue(edge.accumulator_epilogue)
        self.assertEqual(set(edge.allowed_residences), {ResidencePolicy.REGISTER_RETAIN,
                         ResidencePolicy.SMEM_TILE, ResidencePolicy.MATERIALIZE_GLOBAL})
        mma, epilogue = dag.stages
        self.assertEqual(epilogue.active_axes, mma.active_axes[:-1])
        rhs, = [a for a in epilogue.accesses if a.tensor_name == 'rhs']
        self.assertEqual(rhs.indexed_axes, mma.active_axes[1:2])
        report = evaluate_source(code, self.inputs, profile=self.profile)
        strategy = saved_strategy(report['selected']['strategy'])
        self.assertEqual(strategy.residence_dict()[edge.edge_id], ResidencePolicy.REGISTER_RETAIN)
        first, second = report['selected']['stages']
        self.assertEqual([s['device_kernel_launches'] for s in (first,second)], [1, 0])
        self.assertEqual(second['launch_sync_us'], 0)
        self.assertEqual(compute_stage_grid_blocks(dag,mma,strategy), compute_stage_grid_blocks(dag,epilogue,strategy))
        # The add output and the accumulator result each preserve their BF16 rounding boundary.
        self.assertEqual(second['work_by_unit']['cvt'], 4*48*48)
        self.assertEqual(first['logical_flops'], 2*48*32*48)
        split = replace(strategy, split_k=2, reduction_policy=ReductionPolicy.SPLIT_K_DETERMINISTIC)
        feasible, reason, _, _ = check_constraints_and_occupancy(spec,dag,split,self.profile)
        self.assertFalse(feasible)
        self.assertEqual(reason, 'CROSS_KERNEL_REGISTER_RETAIN_IMPOSSIBLE')
        split_shared = replace(split,edge_residences=((edge.edge_id,ResidencePolicy.SMEM_TILE),))
        feasible, reason, _, _ = check_constraints_and_occupancy(spec,dag,split_shared,self.profile)
        self.assertFalse(feasible)
        self.assertEqual(reason, 'SPLIT_K_PARTIAL_EPILOGUE')

    def test_transpose_reused_transpose_reduction_and_expand_do_not_get_accumulator_ownership(self):
        # The square matrix retains its shape when transposed; strides still change ownership.
        for expression in ('y.T + rhs', 'y + y.T', 'y.sum(dim=0)', 'y.unsqueeze(0) + rhs'):
            with self.subTest(expression=expression):
                _, _, dag = self.extract(expression)
                self.assertFalse(any(e.accumulator_epilogue for e in dag.edges))


if __name__ == '__main__':
    unittest.main()
