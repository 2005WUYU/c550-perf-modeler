"""Exercise physical ownership and work counts independently of operator timings."""
from dataclasses import replace
from pathlib import Path
import unittest

from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.row_reduction import cta_row_reduction_service
from perf_modeler.core.stage_graph import compute_stage_grid_blocks
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.kernel_schema import StrategyPoint
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import DType, ResidencePolicy


def tensor(*shape):
    return {"shape": list(shape), "dtype": "bf16"}


class RowPhysics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = HardwareProfile.load_json(str(
            Path(__file__).resolve().parents[2] / "profiles/c550_operator_profile.json"))

    def row_schedule(self, source, inputs):
        spec = extract_kernel_spec(read_tensor_function(source), inputs)
        dag = next(d for d in spec.candidate_dags if d.dag_id == "fused_kernel")
        outer = next(s for s in dag.stages if s.reduction_axes).active_axes[:-1]
        tiles = tuple((a.name, 1 if a.name in outer else min(a.extent, 128)) for a in dag.axes)
        strategy = StrategyPoint(dag.dag_id, tiles, 2 * self.profile.quota.wave_size,
                                 mul_dtype=DType.FP32, acc_dtype=DType.FP32,
                                 edge_residences=tuple((e.edge_id, ResidencePolicy.REGISTER_RETAIN)
                                                       for e in dag.edges))
        self.assertTrue(all(ResidencePolicy.REGISTER_RETAIN in e.allowed_residences for e in dag.edges))
        ok, reason, _, occ = check_constraints_and_occupancy(spec, dag, strategy, self.profile)
        self.assertTrue(ok, reason)
        stages = evaluate_strategy_cost(spec, dag, strategy, occ, self.profile)[2]
        return strategy, occ, stages

    def test_softmax_uses_one_grid_and_two_dependent_trees(self):
        rows, columns = 73, 1152
        plan, occ, stages = self.row_schedule(
            "def f(a): return (a.float() * 2).softmax(-1).to(a.dtype)", {"a": tensor(rows, columns)})
        self.assertEqual([s.device_kernel_launches for s in stages], [1, 0, 0])
        self.assertEqual({s.grid_blocks for s in stages}, {rows})
        row = stages[1].wave_reduction
        self.assertEqual(row["cta_barriers_per_row"], 2)
        self.assertEqual(row["dependent_instructions_per_row"]["shfl"],
                         2 * (self.profile.quota.wave_size.bit_length() - 1))
        self.assertEqual(row["dependent_instructions_per_row"]["sfu_rcp"], 1)
        self.assertEqual(row["issued_work_by_unit"], stages[1].work_by_unit)
        self.assertEqual(sum(s.hbm_bytes for s in stages), 4 * rows * columns)
        for wave in (32, 64):
            profile = replace(self.profile, quota=replace(self.profile.quota, wave_size=wave))
            for primitive, trees in (("sum", 1), ("mean", 1), ("rms_norm", 1), ("layer_norm", 2), ("softmax", 2)):
                with self.subTest(wave=wave, primitive=primitive):
                    def service(block, cohorts):
                        return cta_row_reduction_service(
                            profile, replace(plan, block_threads=block),
                            replace(occ, residency_waves_on_busiest_cu=cohorts),
                            primitive=primitive, rows=rows, columns=columns, input_element_bytes=2)
                    one = service(wave, 1)
                    self.assertEqual(one["cta_barriers_per_row"], 0)
                    self.assertEqual(one["shuffle_steps_per_row"], trees * (wave.bit_length() - 1))
                    two = service(2 * wave, 1)
                    self.assertEqual(two["cta_barriers_per_row"], trees)
                    self.assertAlmostEqual(service(2 * wave, 2)["dependent_path_us"], 2 * two["dependent_path_us"])

    def test_column_parameters_are_loaded_and_widened_in_each_row(self):
        rows, cols = 29, 768
        _, _, stages = self.row_schedule(
            "def f(a,p,b): return F.layer_norm(a.float(), (768,), p.float(), b.float()).to(a.dtype)",
            {"a": tensor(rows, cols), "p": tensor(cols), "b": tensor(cols)})
        self.assertEqual({s.grid_blocks for s in stages}, {rows})
        for s in stages[1:3]:
            self.assertEqual(s.hbm_bytes, cols * 2)
            self.assertEqual(s.l2_bytes, (rows - 1) * cols * 2)
            self.assertEqual(s.work_by_unit["cvt"], rows * cols)
            self.assertEqual(s.smem_bytes, 0)
        self.assertEqual(stages[3].wave_reduction["dependent_instructions_per_row"]["sfu_rsqrt"], 1)

    def test_multi_axis_normalization_preserves_the_suffix(self):
        spec = extract_kernel_spec(read_tensor_function(
            "def f(x): return F.layer_norm(x, (3, 17))"), {"x": tensor(7, 3, 17)})
        dag = spec.candidate_dags[0]
        st, = dag.stages
        self.assertEqual([dag.axis_map()[a].extent for a in st.reduction_axes], [3, 17])
        self.assertAlmostEqual(st.op_counts.per_iter_ops["sfu_rsqrt"], 1 / 51)

    def test_grouped_selection_uses_probability_precision_and_both_outputs(self):
        rows, cols, k = 5, 32, 6
        report = evaluate_source("def f(x): return torch.topk(x.float().softmax(-1), 6)",
                                 {"x": tensor(rows, cols)}, include_kernel_spec=True, profile=self.profile)
        spec = report["kernel_spec"]
        program = spec["tags"]["row_resident_topk"]
        self.assertEqual(program["selection_elem_bytes"], 4)
        self.assertEqual(program["output_bytes_per_row"], k * (4 + 8))
        self.assertEqual([out["shape"] for out in report["outputs"]], [[rows, k], [rows, k]])
        if report["selected"]["dag"] == "row_resident_topk":
            st, = report["selected"]["stages"]
            self.assertEqual(st["wave_reduction"]["shfls_per_hop"], 1)
            self.assertEqual(st["hbm_bytes"], rows * (cols * 2 + k * (4 + 8)))

    def test_sibling_residual_cast_runs_in_the_matrix_epilogue(self):
        inputs = {"a": tensor(5, 128), "p": tensor(64, 128), "b": tensor(64), "r": tensor(5, 64)}
        source = "def f(a,p,b,r): return (r.float()+F.linear(a,p,b).float()).to(a.dtype)"
        spec = extract_kernel_spec(read_tensor_function(source), inputs)
        dag = next(d for d in spec.candidate_dags if d.dag_id == "fused_kernel")
        matrix, epilogue = dag.stages
        self.assertEqual(epilogue.active_axes, matrix.active_axes[:-1])
        self.assertTrue(dag.edges[0].accumulator_epilogue)

    def test_multi_read_directional_limit_prices_only_wide_hbm_packets(self):
        report = evaluate_source("def f(a,b,c): return (a.float()*b.float()+c.float()).to(a.dtype)",
                                 {key: tensor(64, 2048) for key in ("a", "b", "c")}, profile=self.profile)
        st, = report["selected"]["stages"]
        issue = st["pointwise_memory_issue"]
        direction = issue["vec4_directional_service"]
        self.assertEqual(issue["wave_load_requests"], 3 * issue["wave_store_requests"])
        self.assertEqual(direction["read_bytes"], 3 * direction["write_bytes"])
        self.assertEqual(direction["read_bytes"] + direction["write_bytes"], st["hbm_bytes"])
        self.assertEqual(issue["width_weighted_transfer_us"], max(
            direction["mixed_width_transfer_us"], direction["read_us"], direction["write_us"]))

    def test_grouped_heads_and_rotated_segments_preserve_physical_extents(self):
        inputs = {"q": tensor(1, 6, 1, 16), "k": tensor(1, 2, 31, 16), "v": tensor(1, 2, 31, 16)}
        spec = extract_kernel_spec(read_tensor_function(
            "def f(q,k,v): return F.scaled_dot_product_attention(q,k,v,enable_gqa=True)"), inputs)
        st = spec.candidate_dags[0].stages[0]
        groups = [a.grouped_axes for a in st.accesses if a.tensor_name in {"k", "v"}]
        self.assertEqual([g[0][1] for g in groups], [3, 3])
        repeated = extract_kernel_spec(read_tensor_function(
            "def f(k): return k.repeat_interleave(3,dim=1)"), {"k": inputs["k"]})
        self.assertEqual(repeated.tags["output_contracts"][0]["shape"], [1, 6, 31, 16])
        self.assertNotIn("aliases_input", repeated.tags["output_contracts"][0])
        self.assertEqual(repeated.tags["primitive_contracts"][0]["op"], "repeat_interleave")
        spec = extract_kernel_spec(read_tensor_function(
            "def f(x):\n    a, b = (x*2).chunk(2,-1)\n    return torch.cat((-b,a),dim=-1)"),
            {"x": tensor(7, 32)})
        dag = spec.candidate_dags[0]
        edges = [e for e in dag.edges if e.dst_stage_id == dag.stages[-1].stage_id]
        self.assertEqual([e.elements_per_point for e in edges], [0.5, 0.5])

    def test_explicit_score_pipeline_materializes_cross_grid_edges(self):
        inputs = {"q": tensor(1, 6, 1, 16), "k": tensor(1, 2, 31, 16), "v": tensor(1, 2, 31, 16)}
        spec = extract_kernel_spec(read_tensor_function(
            "def f(q,k,v):\n    a=k.repeat_interleave(3,1)\n    b=v.repeat_interleave(3,1)\n"
            "    return (q @ a.transpose(-2,-1)).softmax(-1) @ b"), inputs)
        dag = next(d for d in spec.candidate_dags if d.dag_id == "fused_kernel")
        points = generate_candidate_strategies(replace(spec, candidate_dags=[dag]), max_candidates_per_dag=12)
        for point in points:
            grid = {s.stage_id: compute_stage_grid_blocks(dag, s, point) for s in dag.stages}
            for edge in dag.edges:
                if grid[edge.src_stage_id] != grid[edge.dst_stage_id]:
                    self.assertEqual(point.residence_dict()[edge.edge_id], ResidencePolicy.MATERIALIZE_GLOBAL)
