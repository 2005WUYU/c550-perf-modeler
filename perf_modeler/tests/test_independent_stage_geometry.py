import math
import unittest
from dataclasses import replace

from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy, derive_stage_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.stage_graph import compute_stage_grid_blocks
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.schemas.kernel_schema import TensorContract
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import AxisRole, DType, MovementEngine, ResidencePolicy
from pathlib import Path


class IndependentStages(unittest.TestCase):
    def test_fused_row_map_uses_reduction_grid(self):
        fn = read_tensor_function("def dot(x, y):\n    return (x * y).sum(-1)")
        for rows, cols in ((17, 97), (85, 385)):
            inputs = {name: {"shape": [rows, cols], "dtype": "fp32"} for name in ("x", "y")}
            spec = extract_kernel_spec(fn, inputs)
            dag = next(d for d in spec.candidate_dags if d.dag_id == "fused_kernel")
            producer, consumer = dag.stages
            edge, = dag.edges
            point = next(p for p in generate_candidate_strategies(spec) if p.dag_id == dag.dag_id)
            tiles = tuple((name, 1 if name == producer.active_axes[0] else 32) for name in point.tile_dict())
            for policy in (ResidencePolicy.REGISTER_RETAIN, ResidencePolicy.REREAD_SOURCE,
                           ResidencePolicy.SMEM_TILE, ResidencePolicy.MATERIALIZE_GLOBAL):
                plan = replace(point, tile_sizes=tiles, edge_residences=((edge.edge_id, policy),))
                producer_grid, consumer_grid = (compute_stage_grid_blocks(dag, stage, plan)
                                                for stage in (producer, consumer))
                self.assertEqual(consumer_grid, rows)
                if policy == ResidencePolicy.MATERIALIZE_GLOBAL:
                    self.assertGreater(producer_grid, consumer_grid)
                else:
                    self.assertEqual(producer_grid, consumer_grid)

    def test_asymmetric_attention_geometry_preserves_query_key_and_value_axes(self):
        source = ("def attend(q, k, v):\n"
                  "    scores = q @ k.transpose(-1,-2)\n"
                  "    ps = (scores * 0.2).softmax(-1)\n"
                  "    return ps @ v")
        for b, h, q, k, contraction, value in ((2,3,17,29,64,7),(1,5,23,37,32,11)):
            sigs = {n: {"shape": shape, "dtype":"bf16"} for n, shape in
                    (("q",[b,h,q,contraction]),("k",[b,h,k,contraction]),("v",[b,h,k,value]))}
            spec = extract_kernel_spec(read_tensor_function(source), sigs)
            dag = spec.candidate_dags[0]
            options = [p for p in generate_candidate_strategies(spec,max_candidates_per_dag=4) if p.dag_id==dag.dag_id]
            chosen = next(p for p in options if p.stage_tile_sizes)
            self.assertTrue(any(not p.stage_tile_sizes for p in options))
            qk, elementwise, softmax, pv = dag.stages
            self.assertEqual(compute_stage_grid_blocks(dag, softmax, chosen), b*h*q)
            for stage, width in ((qk,k),(pv,value)):
                tiles = chosen.tile_dict()
                m_axis,n_axis = stage.active_axes[-3:-1]
                expected = b*h*math.ceil(q/tiles[m_axis])*math.ceil(width/tiles[n_axis])
                self.assertEqual(compute_stage_grid_blocks(dag,stage,chosen), expected)
            self.assertIs(chosen.for_stage(elementwise.stage_id), chosen)

    def test_materialized_reduction_owns_resources_across_batch_tile_changes(self):
        fn = read_tensor_function("def f(x, w):\n    scores = x @ w\n    return scores.softmax(-1)")
        sigs = {name: {"shape": shape, "dtype": "bf16"}
                for name, shape in (("x", [4, 37, 256]), ("w", [4, 256, 528]))}
        spec = extract_kernel_spec(fn, sigs)
        dag = next(d for d in spec.candidate_dags if d.dag_id == "fused_kernel")
        edge, = dag.edges
        matrix, reduce = dag.stages
        profile = HardwareProfile.load_json(str(Path(__file__).resolve().parents[2] / "profiles/c550_operator_profile.json"))
        point = next(p for p in generate_candidate_strategies(spec, max_candidates_per_dag=8)
                     if p.dag_id == dag.dag_id and p.movement_engine == MovementEngine.BSM_DIRECT)
        materialize = ((edge.edge_id, ResidencePolicy.MATERIALIZE_GLOBAL),)
        axis = next(a for a in dag.axes if a.role == AxisRole.BATCH)
        occupancies, durations, base_shared = [], [], []
        for batch_tile in (1, axis.extent):
            tiles = point.tile_dict()
            tiles.update({k: 16 for k in matrix.active_axes[-3:]})
            tiles.update({k: min(16, tiles[k]) for k in edge.indexed_axes})
            tiles[axis.name] = batch_tile
            variant = replace(point, tile_sizes=tuple(tiles.items()), edge_residences=materialize)
            ok, code, _, base = check_constraints_and_occupancy(spec, dag, variant, profile)
            self.assertTrue(ok, code)
            base_shared.append(base.shared_mem_bytes_per_block)
            local = derive_stage_occupancy(dag, reduce, variant, base, profile, spec=spec)
            occupancies.append(local)
            durations.append(evaluate_strategy_cost(spec, dag, variant, base, profile)[2][1].stage_total_us)
        self.assertNotEqual(*base_shared)
        self.assertEqual(*occupancies)
        self.assertEqual(*durations)
        self.assertLess(local.shared_mem_bytes_per_block, min(base_shared))

        shared = replace(variant, edge_residences=((edge.edge_id, ResidencePolicy.SMEM_TILE),))
        ok, code, _, base = check_constraints_and_occupancy(spec, dag, shared, profile)
        self.assertTrue(ok, code)
        inside = derive_stage_occupancy(dag, reduce, shared, base, profile, spec=spec)
        self.assertEqual(inside.shared_mem_bytes_per_block, base.shared_mem_bytes_per_block)
        self.assertGreater(inside.shared_mem_bytes_per_block, local.shared_mem_bytes_per_block)

    def test_transposed_intermediate_and_unrelated_weight_keep_separate_strides(self):
        fn = read_tensor_function("def f(x):\n    y = x * 0.5\n    return y.transpose(-1,-2).softmax(-1)")
        spec = extract_kernel_spec(fn, {"x":{"shape":[65,96],"dtype":"fp32"}})
        dag = spec.candidate_dags[0]
        edge, = dag.edges
        self.assertEqual(edge.producer_layout[1], (96,1))
        self.assertEqual(edge.consumer_layout[1], (1,96))
        profile = HardwareProfile.load_json(str(Path(__file__).resolve().parents[2] / "profiles/c550_operator_profile.json"))
        points = generate_candidate_strategies(spec,max_candidates_per_dag=4)
        point = next(p for p in points if p.dag_id==dag.dag_id)
        _,_,_,occ = check_constraints_and_occupancy(spec,dag,point,profile)
        def prices(contract):
            return evaluate_strategy_cost(contract,dag,point,occ,profile,force_unfused_stages=True)[2]
        before = prices(spec)
        unrelated = TensorContract("another_weight",(11,9),DType.FP32,role="weight",stride_elements=4001)
        after = prices(replace(spec,tensors=[*spec.tensors,unrelated]))
        self.assertEqual([s.mem_net_us for s in before], [s.mem_net_us for s in after])
