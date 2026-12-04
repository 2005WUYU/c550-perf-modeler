"""Cache-line ownership and fused reduction work on three independent GPU profiles."""
from dataclasses import replace
from math import ceil
import unittest

from fitters.h200_profile_fitter import build_hardware_profile_from_calibrator_json
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.schemas.kernel_schema import StrategyPoint
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import DType, ResidencePolicy
from perf_modeler.tests.test_round_98996_gqa_physics import PROFILES, contract, online


class RoundFourPhysics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c550 = HardwareProfile.load_json(str(PROFILES / "c550_operator_profile.json"))
        c600 = HardwareProfile.load_json(str(PROFILES / "c600_xcore1600_profile.json"))
        hopper = build_hardware_profile_from_calibrator_json({
            "device_meta": {"name": "NVIDIA H200", "compute_capability": "9.0a", "sm_count": 132, "warp_size": 32}})
        cls.profiles = (cls.c550, c600, hopper)

    def price(self, spec, dag, point, profile):
        ok, reason, detail, occ = check_constraints_and_occupancy(spec, dag, point, profile)
        self.assertTrue(ok, (reason, detail))
        return evaluate_strategy_cost(spec, dag, point, occ, profile)[2]

    def test_scalar_value_wave_and_adjacent_owners(self):
        from perf_modeler.core.attention_work import _mma_coalescer_geometry

        for profile in self.profiles:
            with self.subTest(profile=profile.profile_id):
                wave, line = profile.quota.wave_size, profile.quota.cache_line_bytes
                _, lanes, k = profile.compute.units["mma_bf16"].mma_tile_mnk
                groups, elem = wave // lanes, 2
                owners = line // (lanes * elem)
                for waves in (1, owners):
                    # Exactly one native column fragment per owner. Token rows occupy separate lines.
                    geometry = _mma_coalescer_geometry(wave, lanes, k // groups, elem, line,
                                                       line // elem, 1, lanes * waves, waves)
                    self.assertEqual(geometry["lines_per_wave"], groups)
                    self.assertEqual(geometry["service_multiplier"], groups / ceil(wave * elem / line))
                    self.assertEqual(geometry["owner_line_fill"], waves / owners)
                # Broadcasting a token makes all groups read the same lanes' addresses.
                broadcast = _mma_coalescer_geometry(wave, lanes, k // groups, elem, line, 0, 1, lanes, 1)
                self.assertEqual(broadcast["lines_per_wave"], 1)

    def test_native_issue_uses_source_value_pitch(self):
        source, inputs = contract(batch=1, heads=(6, 2, 2), lengths=(1, 80), widths=(64, 96))
        stages = []
        for pitch in (128, 0):
            inputs["payload"]["strides"] = [2 * 80 * 128, 80 * 128, pitch, 1]
            spec, dag = online(source, inputs)
            axes = dag.stages[0].active_axes
            point = StrategyPoint(dag.dag_id, tuple(zip(axes, (1, 3, 1, 32, 16))), 128, mul_dtype=DType.BF16)
            stage, = self.price(spec, dag, point, self.c550)
            stages.append(stage.matrix_loop["attention_issue"]["direct_operand_issue"]["operand_load_service"])
        separated, broadcast = stages
        self.assertEqual(separated["K"], broadcast["K"])
        key = separated["K"]
        self.assertEqual(key["contiguous_equivalent_wave_requests"],
                         key["line_requests"] / key["contiguous_lines_per_wave"])
        self.assertEqual(separated["V"]["wave_requests"], broadcast["V"]["wave_requests"])
        self.assertEqual(separated["V"]["line_requests"], 4 * broadcast["V"]["line_requests"])
        self.assertAlmostEqual(separated["V"]["coalescer_issue_us"], 4 * broadcast["V"]["coalescer_issue_us"])

        inputs["payload"] = {"shape": [1, 2, 80, 97], "dtype": "bf16"}
        view = source.replace("history, payload, enable", "history, payload[..., 1:], enable")
        spec, dag = online(view, inputs)
        stage, = self.price(spec, dag, replace(point, vector_width_bytes=2), self.c550)
        value = stage.matrix_loop["attention_issue"]["direct_operand_issue"]["operand_load_service"]["V"]
        self.assertEqual((value["reduction_stride_elements"], value["view_offset_bytes"]), (97, 2))

    def test_striped_bag_replays_full_rows_until_materialization(self):
        rows, bag, width, stripe = 139, 5, 93, 29
        fn = read_tensor_function(f"""def apply(items, picks, gain, bias):
    pooled = items[picks].float().sum(dim=1)
    return F.layer_norm(pooled, ({width},), gain.float(), bias.float()).to(items.dtype)""")
        inputs = {"items": {"shape": [2003, width], "dtype": "bf16"},
                  "picks": {"shape": [rows, bag], "dtype": "int64"},
                  **{key: {"shape": [width], "dtype": "bf16"} for key in ("gain", "bias")}}
        copies = ceil(width / stripe)
        for profile in self.profiles:
            with self.subTest(profile=profile.profile_id):
                spec = extract_kernel_spec(fn, inputs, wave_size=profile.quota.wave_size)
                dag = next(d for d in spec.candidate_dags if d.dag_id == "fused_kernel")
                gather, _, pool, _, _, norm, _ = dag.stages
                row, _, column = gather.active_axes
                edges = tuple((e.edge_id, ResidencePolicy.REREAD_SOURCE) for e in dag.edges)
                tiles = tuple((a.name, 1 if a.name == row else a.extent) for a in dag.axes)
                point = StrategyPoint(dag.dag_id, tiles, 4 * profile.quota.wave_size,
                                      edge_residences=edges, mul_dtype=DType.FP32)
                narrow = replace(point, tile_sizes=tuple((a, stripe if a == column else n) for a, n in tiles))
                cut = next(e for e in dag.edges if (e.src_stage_id, e.dst_stage_id) == (pool.stage_id, norm.stage_id))
                materialized = replace(narrow, edge_residences=tuple(
                    (e, ResidencePolicy.MATERIALIZE_GLOBAL if e == cut.edge_id else mode) for e, mode in edges))
                full, split, separate = (self.price(spec, dag, p, profile) for p in (point, narrow, materialized))
                table, indices = rows * bag * width * 2, rows * bag * 8
                for stages, reads, traversals in ((full, table + indices, 1), (split, copies * (table + indices), copies),
                                                   (separate, table + copies * indices, 1)):
                    self.assertEqual(stages[0].hbm_bytes + stages[0].l2_bytes, reads)
                    self.assertEqual(stages[1].work_by_unit["cvt"], traversals * rows * bag * width)
                    self.assertEqual(stages[2].work_by_unit["valu_f32"], traversals * rows * bag * width)
                    self.assertEqual(stages[2].logical_flops, rows * bag * width)
                    self.assertEqual(stages[-1].hbm_bytes, rows * width * 2)
                self.assertEqual({s.grid_blocks for s in split}, {rows * copies})
                self.assertEqual(split[-2].work_by_unit["shfl"], copies * full[-2].work_by_unit["shfl"])

                candidates = generate_candidate_strategies(replace(spec, candidate_dags=[dag]),
                    max_candidates_per_dag=64, wave_size=profile.quota.wave_size, cu_count=profile.quota.cu_count)
                complete = {p.tile_dict()[row] for p in candidates if p.tile_dict()[column] == width
                            and all(r != ResidencePolicy.MATERIALIZE_GLOBAL for _, r in p.edge_residences)}
                self.assertTrue({1, 2, 4, 8} <= complete, complete)

    def test_two_dependent_row_reductions_keep_one_cta_grid(self):
        rows, width = 73, 1319
        source = """def transform(z):
    x = z.float()
    centered = x - x.mean(-1, keepdim=True)
    var = (centered * centered).mean(-1, keepdim=True)
    return (centered * torch.rsqrt(var + 0.0001)).to(z.dtype)"""
        for profile in self.profiles:
            with self.subTest(profile=profile.profile_id):
                wave = profile.quota.wave_size
                spec = extract_kernel_spec(read_tensor_function(source), {"z": {"shape": [rows, width], "dtype": "bf16"}},
                                           wave_size=wave)
                dag = next(d for d in spec.candidate_dags if d.dag_id == "row_resident_epilogue")
                point = StrategyPoint(dag.dag_id, tuple(zip(dag.stages[0].active_axes, (1, width))),
                                      4 * wave, mul_dtype=DType.FP32)
                stage, = self.price(spec, dag, point, profile)
                self.assertEqual((stage.grid_blocks, stage.wave_reduction["reduction_trees"]), (rows, 2))
                self.assertEqual(stage.wave_reduction["cta_barriers_per_row"], 4)
                self.assertEqual(stage.hbm_bytes, 2 * rows * width * 2)

                fused = next(d for d in spec.candidate_dags if d.dag_id == "fused_kernel")
                row_axis = next(s for s in fused.stages if s.reduction_axes).active_axes[0]
                tiled = replace(point, dag_id=fused.dag_id,
                                tile_sizes=tuple((a.name, 1 if a.name == row_axis else min(wave, a.extent))
                                                 for a in fused.axes),
                                edge_residences=tuple((e.edge_id, ResidencePolicy.REREAD_SOURCE) for e in fused.edges))
                parts = self.price(spec, fused, tiled, profile)
                self.assertEqual({s.grid_blocks for s in parts}, {rows})
                self.assertEqual(parts[0].work_by_unit["cvt"], rows * width)
