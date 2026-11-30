import math
import unittest
from dataclasses import replace

from perf_modeler.core.stage_graph import compute_stage_grid_blocks, pointwise_issue
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.extractor import InputSpec, extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.types import DType


class PointwiseMappingTest(unittest.TestCase):
    def test_chain_merges_from_the_last_original_producer(self):
        spec = extract_kernel_spec(lambda x, row, channel: (x + row).relu() * channel,
                                   [InputSpec(s, DType.BF16) for s in [(7, 19), (7, 1), (19,)]])
        dag = next(d for d in spec.candidate_dags if d.dag_id == "fused_kernel")
        self.assertEqual(len(dag.stages), 1)
        self.assertEqual(dag.edges, [])
        self.assertEqual(dag.stages[0].op_counts.per_iter_ops["cvt"], 4.0)
        self.assertEqual(len(dag.stages[0].accesses), 4)

    def test_join_of_lane_local_branches_rounds_each_producer_once(self):
        def joined(x, y):
            h = x + y
            return (h * x) + (h - y)

        spec = extract_kernel_spec(joined, [InputSpec((11, 29), DType.BF16)] * 2)
        dag = next(d for d in spec.candidate_dags if d.dag_id == "fused_kernel")
        stage, = dag.stages
        self.assertEqual(stage.primitive_ids, (0, 1, 2, 3))
        self.assertEqual(stage.op_counts.per_iter_ops["cvt"], 6)
        self.assertEqual(len(stage.accesses), 3)
        self.assertFalse(dag.edges)

    def test_fanout_preserves_the_shared_producer(self):
        def fork(x):
            h = (x * x).relu()
            return h + x, h - x

        spec = extract_kernel_spec(fork, [InputSpec((9, 23), DType.FP32)])
        dag = next(d for d in spec.candidate_dags if d.dag_id == "fused_kernel")
        self.assertEqual(len(dag.stages), 3)
        self.assertEqual(len({e.dst_stage_id for e in dag.edges}), 2)

    def test_two_independent_where_inputs_retain_their_argument_slots(self):
        source = "import torch\ndef f(x,w,b): return torch.where(x>0, x*w, b)"
        report = evaluate_source(source, {n: {"shape": [5, 9], "dtype": "fp32"} for n in ("x", "w", "b")})
        links = report["selected"]["input_dependencies"]
        self.assertEqual([(link["from_primitive"], link["to_primitive"], link["input_slot"])
                          for link in links], [(0, 2, 0), (1, 2, 1)])

    def test_skip_output_and_computed_linear_bias_survive_materialization(self):
        source = ("import torch.nn.functional as F\ndef f(x,w,b):\n"
                  " h=b*b\n a=x.relu()\n return F.linear(a,w,h), h")
        fn = read_tensor_function(source, "f")
        spec = extract_kernel_spec(fn, [InputSpec(s, DType.FP32) for s in [(5, 8), (7, 8), (7,)]])
        for dag in spec.candidate_dags:
            edges = {(edge.src_stage_id, edge.dst_stage_id) for edge in dag.edges}
            self.assertIn(("st_0_pointwise", "st_2_matmul"), edges)
            self.assertIn(("st_1_pointwise", "st_2_matmul"), edges)
            self.assertNotIn(("st_0_pointwise", "st_1_pointwise"), edges)
            self.assertTrue(any(a.tensor_name == "out_1" and a.access_mode == "write"
                                for a in dag.stages[0].accesses))
        self.assertEqual([o["producer_primitive"] for o in spec.tags["output_contracts"]], [2, 0])

    def test_rank_three_packed_and_axis_issue_match_explicit_loops(self):
        shape = (3, 5, 67)
        spec = extract_kernel_spec(lambda x, b: ((x - b) * x).relu(),
                                   [InputSpec(s, DType.FP32) for s in [shape, (67,)]])
        dag = next(d for d in spec.candidate_dags if d.dag_id == "fused_kernel")
        points = generate_candidate_strategies(spec)
        self.assertFalse(any(p.row_vector_elements for p in points if p.dag_id == "unfused_eager"))
        flat = next(p for p in points if p.row_vector_elements == 4 and p.block_threads == 128)
        axes = dag.axes
        packed = pointwise_issue(axes, flat, 64)
        groups = shape[0] * shape[1] * math.ceil(shape[2] / 4)
        self.assertEqual(packed.groups, groups)
        self.assertEqual(packed.issued_lane_slots, 64 * math.ceil(groups / 64))
        self.assertEqual(compute_stage_grid_blocks(dag, dag.stages[0], flat), math.ceil(groups / 128))
        tiled = replace(flat, row_vector_elements=0, axis_vector_elements=4,
                        tile_sizes=tuple((ax.name, t) for ax, t in zip(axes, (2, 3, 16))))
        expected_tiles = []
        for i in range(0, 3, 2):
            for j in range(0, 5, 3):
                for k in range(0, 67, 16):
                    expected_tiles.append(min(3 - i, 2) * min(5 - j, 3) * math.ceil(min(67 - k, 16) / 4))
        issue = pointwise_issue(axes, tiled, 64)
        self.assertEqual(issue.groups, sum(expected_tiles))
        self.assertEqual(issue.issued_lane_slots, sum(64 * math.ceil(n / 64) for n in expected_tiles))
        self.assertEqual(issue.max_working_lanes_per_cta, max(expected_tiles))

    def test_transpose_conflicting_with_output_keeps_axis_candidates(self):
        spec = extract_kernel_spec(lambda x, y: (x + y) * x,
                                   [InputSpec((8, 13), DType.FP32), InputSpec((8, 13), DType.FP32, strides=(1, 8))])
        points = [p for p in generate_candidate_strategies(spec) if p.dag_id == "fused_kernel"]
        self.assertTrue(points)
        self.assertFalse(any(p.row_vector_elements for p in points))
