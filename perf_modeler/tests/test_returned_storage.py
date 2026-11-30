import unittest
from dataclasses import replace
from pathlib import Path

from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.engine import PerfModelingPlatform
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import ExecutionMode


def extract(body):
    return extract_kernel_spec(
        read_tensor_function("def f(x):\n    " + body),
        {"x": {"shape": [7, 19], "dtype": "fp32"}},
        execution_mode=ExecutionMode.STREAM_AMORTIZED,
    )


class ReturnedStorageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = HardwareProfile.load_json(
            str(Path(__file__).resolve().parents[2] / "profiles/c550_operator_profile.json")
        )

    def test_broadcast_materialization_writes_once_and_only_indexes_physical_input_axes(self):
        spec = extract(
            "b,n=x.shape\n    return x.unsqueeze(2).expand(b,n,5).contiguous().reshape(b,n*5)"
        )
        dag = spec.candidate_dags[0]
        read, write = dag.stages[0].accesses
        self.assertEqual([dag.axis_map()[axis].extent for axis in read.indexed_axes], [7, 19])
        self.assertEqual([dag.axis_map()[axis].extent for axis in write.indexed_axes], [7, 19, 5])
        self.assertEqual(write.tensor_name, spec.tags["output_contracts"][0]["storage_owner"])
        best = PerfModelingPlatform(self.profile).evaluate_kernel(spec).optimal_strategy
        self.assertEqual(best.stage_breakdowns[0].hbm_bytes, 7 * 19 * (1 + 5) * 4)

    def test_overlapping_views_share_one_store_and_global_edge_reuses_it(self):
        spec = extract("a=x.abs()\n    return a[:,:8],a[:,3:],a.sum(dim=1)")
        first, second, _ = spec.tags["output_contracts"]
        self.assertEqual(first["storage_owner"], second["storage_owner"])
        self.assertEqual(second["relative_storage_offset_bytes"], 12)
        dag = spec.candidate_dags[0]
        owner, reduce = dag.stages
        writes = [access for access in owner.accesses if access.access_mode == "write"]
        self.assertEqual([a.tensor_name for a in writes], [first["storage_owner"]])
        (edge,) = dag.edges
        self.assertEqual(spec.tags["materialized_edge_stores"][edge.edge_id], writes[0].tensor_name)
        candidates = (p for p in generate_candidate_strategies(spec) if p.dag_id == dag.dag_id)
        point, occ = next(
            (p, occ)
            for p in candidates
            if (occ := check_constraints_and_occupancy(spec, dag, p, self.profile)[3])
        )
        physical = evaluate_strategy_cost(spec, dag, point, occ, self.profile)[2][0]
        unbound = replace(spec, tags={**spec.tags, "materialized_edge_stores": {}})
        duplicate = evaluate_strategy_cost(unbound, dag, point, occ, self.profile)[2][0]
        self.assertEqual(
            duplicate.hbm_bytes + duplicate.l2_bytes - physical.hbm_bytes - physical.l2_bytes, 7 * 19 * 4
        )

    def test_topk_transposes_keep_distinct_public_writes_and_types(self):
        spec = extract("values,ids=x.topk(3)\n    return values.T,ids.T")
        views = spec.tags["output_contracts"]
        self.assertNotEqual(views[0]["storage_owner"], views[1]["storage_owner"])
        writes = [
            a.tensor_name for a in spec.candidate_dags[0].stages[0].accesses if a.access_mode == "write"
        ]
        self.assertEqual(writes, ["out_0", "out_1"])
        self.assertEqual([spec.tensor_map()[w].dtype.value for w in writes], ["fp32", "int64"])

    def test_input_view_has_zero_device_work(self):
        spec = extract("return x[:,1::2].transpose(0,1)")
        self.assertEqual(spec.tags["output_contracts"][0]["aliases_input"], "x")
        chosen = PerfModelingPlatform(self.profile).evaluate_kernel(spec).optimal_strategy
        self.assertEqual(chosen.predicted_latency_us, 0.0)
        self.assertFalse(chosen.stage_breakdowns)
