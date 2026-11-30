"""Physical schedules at materialized SSA edges and resources at retained edges."""

from dataclasses import asdict, replace
from math import prod
from pathlib import Path
import unittest

from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.materialized_launches import launch_partition, project_launch, project_strategy
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.kernel_schema import AlgorithmicDAG, StageNode, StrategyPoint, TensorEdge
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import DType, ExecutionMode, MovementEngine, ResidencePolicy, StageKind
from scripts.forecast_row_tile_control import saved_strategy


SOURCE = "def projection_reduce(x, w): return (x @ w.T).mean(-1)"
INPUTS = {"x": {"shape": [128, 256], "dtype": "bf16"}, "w": {"shape": [8192, 256], "dtype": "bf16"}}


class MaterializedLaunchTest(unittest.TestCase):
    def test_retained_fork_shares_one_strategy_and_join_reads_both_branches(self):
        keep, write = ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.MATERIALIZE_GLOBAL
        paths = [("a", "b", keep), ("a", "c", write), ("b", "d", write), ("c", "d", write)]
        edges = [
            TensorEdge(src + dst, src, dst, (), DType.BF16, allowed_residences=(policy,))
            for src, dst, policy in paths
        ]
        dag = AlgorithmicDAG(
            "fork", "fork", "", [], [StageNode(n, n, StageKind.SIMT_LOOP, ()) for n in "abcd"], edges
        )
        policies = tuple((e.edge_id, e.allowed_residences[0]) for e in edges)
        point = StrategyPoint(dag.dag_id, (), 128, edge_residences=policies)
        self.assertEqual(launch_partition(dag, point), (("a", "b"), ("c",), ("d",)))

    def test_actual_boundary_layout_and_element_volume_survive_projection(self):
        code = "def pair(x,w,v): return (x @ w.T) @ v.T"
        inputs = {**INPUTS, "v": {"shape": [32, 8192], "dtype": "bf16"}}
        spec = extract_kernel_spec(read_tensor_function(code), inputs)
        dag = next(d for d in spec.candidate_dags if d.is_framework_baseline)
        (edge,) = dag.edges
        policy = {edge.edge_id: ResidencePolicy.MATERIALIZE_GLOBAL}
        for stage in dag.stages:
            _, local = project_launch(spec, dag, (stage.stage_id,), policy)
            (local_edge,) = local.edges
            self.assertEqual(local_edge.consumer_layout, edge.consumer_layout)
            self.assertEqual(local_edge.producer_layout, edge.producer_layout)
            self.assertEqual(
                prod(local.axis_map()[a].extent for a in local_edge.indexed_axes)
                * local_edge.elements_per_point,
                prod(dag.axis_map()[a].extent for a in edge.indexed_axes) * edge.elements_per_point,
            )

    def test_same_launch_keeps_its_store_service_and_grid_when_composed(self):
        profile = HardwareProfile.load_json(str(Path(__file__).resolve().parents[2] / "profiles/c550_operator_profile.json"))
        spec = extract_kernel_spec(read_tensor_function(SOURCE), INPUTS, execution_mode=ExecutionMode.STREAM_AMORTIZED)
        dag = next(d for d in spec.candidate_dags if d.is_framework_baseline)
        matrix, reduce = dag.stages
        sizes = dict(zip(matrix.active_axes, (128, 128, 32)))
        sizes.update(zip(reduce.active_axes, (1, 8192)))
        point = StrategyPoint(dag.dag_id, tuple(sizes.items()), 512, pipeline_stages=4, mul_dtype=DType.BF16,
                              movement_engine=MovementEngine.BSM_DIRECT)

        def bodies(contract, graph, schedule, *, framework=False):
            ok, _, reason, resources = check_constraints_and_occupancy(contract, graph, schedule, profile)
            self.assertTrue(ok, reason)
            return evaluate_strategy_cost(contract, graph, schedule, resources, profile,
                                          independent_hardware_launches=True, force_unfused_stages=framework)[2]

        whole = bodies(spec, dag, point)
        # The edge uses consumer axes. The matrix still writes its entire accumulator to that buffer.
        self.assertNotEqual(dag.edges[0].indexed_axes, matrix.active_axes[:2])
        self.assertGreater(whole[0].matrix_loop["global_output_store_issue"]["selected_store_issue_us"], 0)
        self.assertEqual(whole[1].grid_blocks, 128)
        framework = bodies(spec, dag, point, framework=True)
        self.assertEqual(framework[0].matrix_loop["global_output_store_issue"]["outputs"],
                         whole[0].matrix_loop["global_output_store_issue"]["outputs"])
        # Matching logical shape alone cannot bind the matrix store to a consumer's axes.
        for change in ({"producer_layout": None}, {"elements_per_point": 0.5}):
            altered = replace(dag, edges=[replace(dag.edges[0], **change)])
            for framework_mode in (True, False):
                stage = bodies(spec, altered, point, framework=framework_mode)[0]
                self.assertNotIn("global_output_store_issue", stage.matrix_loop)
        for stage, expected in zip(dag.stages, whole):
            local_spec, local_dag = project_launch(spec, dag, (stage.stage_id,), {})
            local = project_strategy(point, local_dag)
            actual, = bodies(local_spec, local_dag, local)
            self.assertEqual(expected, actual)

    def test_matrix_and_reduction_select_their_own_resources(self):
        report = evaluate_source(SOURCE, INPUTS)
        selected = report["selected"]
        matrix, reduction = selected["launches"]
        self.assertNotEqual(matrix["strategy"]["movement_engine"], reduction["strategy"]["movement_engine"])
        self.assertNotEqual(
            matrix["occupancy"]["shared_mem_bytes_per_block"],
            reduction["occupancy"]["shared_mem_bytes_per_block"],
        )
        full = saved_strategy(asdict(saved_strategy(selected["strategy"])))
        for group in (matrix, reduction):
            self.assertEqual(
                full.for_stage(group["stages"][0]).tile_sizes, tuple(group["strategy"]["tile_sizes"])
            )
        # Independent launches can legitimately select the same thread count.
        # Changing one binding must leave the other launch's thread count alone.
        first, second = full.launch_strategies
        revised_threads = 128 if first[1].block_threads != 128 else 256
        changed = replace(full, launch_strategies=((first[0], replace(first[1], block_threads=revised_threads)), second))
        self.assertEqual(changed.for_stage(matrix["stages"][0]).block_threads, revised_threads)
        self.assertEqual(changed.for_stage(reduction["stages"][0]).block_threads, reduction["strategy"]["block_threads"])
        shared = report["search"]["best_latency_by_parameter_scope_us"]["shared_parameters"]
        self.assertLessEqual(report["predicted_us"], shared)
        self.assertEqual([s["device_kernel_launches"] for s in selected["stages"]], [1, 1])
