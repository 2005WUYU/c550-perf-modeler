from dataclasses import replace
import unittest

from perf_modeler.operator_entry import evaluate_source
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.core.row_gather import has_retained_memory_window, streams_gather_into_sum
from perf_modeler.schemas.types import ResidencePolicy
from perf_modeler.schemas.kernel_schema import StrategyPoint
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function


def tensor(shape, dtype="fp32"):
    return {"shape": shape, "dtype": dtype}


class RowLookupTests(unittest.TestCase):
    def test_gather_accumulator_lifetime_follows_one_edge(self):
        fn = read_tensor_function("def apply(w, i):\n    return F.embedding(i, w).sum(dim=1)")
        spec = extract_kernel_spec(fn, {"w":tensor([1537,64]), "i":tensor([71,11],"int64")})
        dag = next(d for d in spec.candidate_dags if d.dag_id == "fused_kernel")
        edge, = dag.edges
        point = StrategyPoint(dag_id=dag.dag_id, block_threads=512,
                              tile_sizes=tuple((a.name,a.extent) for a in dag.axes))
        self.assertTrue(streams_gather_into_sum(spec, dag, point, edge))
        independent = replace(dag.stages[-1], stage_id="independent", primitive_ids=(29,))
        other = replace(dag, stages=(*dag.stages, independent))
        self.assertTrue(streams_gather_into_sum(spec, other, point, edge))
        next_stage = replace(independent, stage_id="second_independent", primitive_ids=(30,))
        unrelated_edge = replace(edge, edge_id="separate_tile", src_stage_id=independent.stage_id,
                                 dst_stage_id=next_stage.stage_id)
        disjoint = replace(other, stages=(*other.stages,next_stage), edges=(*dag.edges,unrelated_edge))
        stores = ((edge.edge_id,ResidencePolicy.REGISTER_RETAIN),
                  (unrelated_edge.edge_id,ResidencePolicy.REGISTER_RETAIN))
        with_retention = replace(point,edge_residences=stores)
        self.assertFalse(has_retained_memory_window(spec,disjoint,with_retention,dag.stages[0]))
        self.assertFalse(has_retained_memory_window(spec,disjoint,with_retention,dag.stages[-1]))
        self.assertTrue(has_retained_memory_window(spec,disjoint,with_retention,independent))
        second = replace(edge, edge_id="other_use", dst_stage_id=independent.stage_id)
        self.assertFalse(streams_gather_into_sum(spec, replace(other, edges=(*dag.edges,second)), point, edge))
        contracts = list(spec.tags["primitive_contracts"]) + [{"id":29,"op":"sum","input_producers":[0]}]
        extra_use = replace(spec, tags={**spec.tags, "primitive_contracts":contracts})
        self.assertFalse(streams_gather_into_sum(extra_use, other, point, edge))
        shape, strides, alignment = edge.consumer_layout
        changed = replace(edge, consumer_layout=(shape,tuple(reversed(strides)),alignment))
        self.assertFalse(streams_gather_into_sum(spec, dag, point, changed))
        local_tiles = ((dag.stages[-1].stage_id, ((edge.indexed_axes[-1],32),)),)
        self.assertFalse(streams_gather_into_sum(spec, dag, replace(point,stage_tile_sizes=local_tiles), edge))

    def test_table_footprint_is_bounded_by_query_count_not_vocabulary(self):
        report = evaluate_source("def apply(w, i):\n    return torch.index_select(w, 0, i)",
                                 {"w": tensor([7001, 79]), "i": tensor([201], "int64")})
        stage, = report["selected"]["stages"]
        lookup = stage["row_lookup"]
        self.assertEqual(lookup["distinct_table_bytes_range"], [79*4, 201*79*4])
        self.assertEqual(lookup["index_bytes"], 201*8)
        self.assertGreater(lookup["index_to_value_cold_chain_us"], lookup["index_to_value_l2_chain_us"])
        self.assertIsNone(report["eager_reference"]["stages"][0]["row_lookup"])

    def test_minimal_wave_owner_is_available_without_an_explicit_thread_configuration(self):
        fn = read_tensor_function("def lookup(w,i):\n    return torch.index_select(w,0,i)")
        spec = extract_kernel_spec(fn, {"w":tensor([887,99]), "i":tensor([373],"int64")})
        candidates = generate_candidate_strategies(spec, wave_size=64)
        self.assertTrue(any(p.gather_rows_per_cta==1 and p.block_threads==64 for p in candidates))

    def test_two_independent_indices_share_an_exposed_dependency_chain(self):
        code = ("def apply(a, i, b, j):\n"
                "    return torch.index_select(a, 0, i) + torch.nn.functional.embedding(j, b)")
        args = {"a":tensor([2003,144]), "i":tensor([277],"int64"),
                "b":tensor([997,144]), "j":tensor([277],"int64")}
        report = evaluate_source(code, args)
        stages = [s["row_lookup"] for s in report["selected"]["stages"] if s["row_lookup"]]
        self.assertEqual(len(stages),2)
        self.assertTrue(report["selected"]["strategy"]["gather_rows_per_cta"])
        self.assertEqual([s["shares_independent_index_chain"] for s in stages],[False,True])
        self.assertEqual(stages[0]["index_wave_loads"], stages[1]["index_wave_loads"])

    def test_noncontiguous_features_and_column_select_keep_existing_schedules(self):
        for code, shapes in (("def apply(x,i):\n    return torch.index_select(x.T,0,i)",[32,17]),
                             ("def apply(x,i):\n    return torch.index_select(x,1,i)",[32,17])):
            report=evaluate_source(code, {"x":tensor(shapes),"i":tensor([8],"int64")})
            self.assertFalse(report["selected"]["strategy"]["gather_rows_per_cta"])
            self.assertTrue(all(s["row_lookup"] is None for s in report["selected"]["stages"]))
