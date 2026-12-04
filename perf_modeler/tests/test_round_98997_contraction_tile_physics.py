"""Check lane issue, K handoff and traffic for a reduction over the middle axis."""

from dataclasses import replace
from math import ceil
from pathlib import Path
import unittest

from fitters.h200_profile_fitter import build_hardware_profile_from_calibrator_json
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.stage_graph import is_stage_standalone_kernel
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.schemas.kernel_schema import StrategyPoint
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import DType, ResidencePolicy as Residence


SOURCE = """def combine(values, scales):
    products = values.float() * scales.unsqueeze(-1)
    return products.sum(dim=1).to(values.dtype)
"""


def contraction(rows, depth, columns, wave=64):
    inputs = {
        "values": {"shape": [rows, depth, columns], "dtype": "bf16"},
        "scales": {"shape": [rows, depth], "dtype": "fp32", "role": "weight"},
    }
    spec = extract_kernel_spec(read_tensor_function(SOURCE), inputs, wave_size=wave)
    dag = next(dag for dag in spec.candidate_dags if dag.dag_id == "fused_kernel")
    return spec, dag


def schedule(dag, stripe, producer, output=Residence.REGISTER_RETAIN, vector_bytes=16, row_tile=1):
    entry, _, epilogue = dag.stages
    tiles = {a.name: a.extent for a in dag.axes}
    row_axis, _, column_axis = entry.active_axes
    tiles[row_axis] = row_tile
    tiles[column_axis] = stripe
    tiles[epilogue.active_axes[-1]] = min(256, tiles[epilogue.active_axes[-1]])
    return StrategyPoint(
        dag.dag_id, tuple(tiles.items()), 128, vector_width_bytes=vector_bytes,
        mul_dtype=DType.FP32, acc_dtype=DType.FP32,
        edge_residences=tuple((edge.edge_id, place) for edge, place in zip(dag.edges, (producer, output))),
    )


class ContractionTilePhysics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        profile_path = Path(__file__).resolve().parents[2] / "profiles" / "c550_operator_profile.json"
        cls.c550 = HardwareProfile.load_json(str(profile_path))

    def price(self, spec, dag, strategy, profile):
        ok, reason, details, occupancy = check_constraints_and_occupancy(spec, dag, strategy, profile)
        self.assertTrue(ok, (reason, details))
        independent = all(is_stage_standalone_kernel(dag, stage, strategy) for stage in dag.stages)
        cost, _, stages = evaluate_strategy_cost(
            spec, dag, strategy, occupancy, profile, independent_hardware_launches=independent,
        )
        return cost, stages

    def assert_issue(self, stage, groups, issued, active):
        issue = stage.pointwise_issue
        self.assertIsNotNone(issue, stage.stage_id)
        self.assertEqual((issue["groups"], issue["issued_lane_slots"], issue["max_working_lanes_per_cta"]),
                         (groups, issued, active))

    def assert_broadcast(self, producer, rows, depth, pitch, stripes, alignment):
        broadcast, = producer.pointwise_issue["broadcast_reads"].values()
        payload = rows * depth * 4
        self.assertEqual(broadcast["cta_copies"], stripes)
        self.assertEqual(broadcast["unique_payload_bytes"], payload)
        self.assertEqual(broadcast["requested_payload_bytes"], payload * stripes)
        self.assertEqual(broadcast["modeled_hbm_read_bytes"], payload)
        self.assertEqual(broadcast["modeled_l2_hit_bytes"], payload * (stripes - 1))
        line = self.c550.quota.cache_line_bytes
        self.assertEqual(broadcast["cache_line_bytes"], line)
        distinct, touches, repeated = [], [], []
        for base in range(0, line, alignment):
            lines_per_row = [{(base + (r * pitch + k) * 4) // line for k in range(depth)} for r in range(rows)]
            unique = len(set.union(*lines_per_row))
            requests = stripes * sum(len(lines) for lines in lines_per_row)
            distinct.append(unique)
            touches.append(requests)
            repeated.append((requests - unique) * line)
        self.assertEqual(broadcast["distinct_cache_lines_range"], [min(distinct), max(distinct)])
        self.assertEqual(broadcast["sum_cta_distinct_line_touches_range"], [min(touches), max(touches)])
        self.assertEqual(broadcast["full_line_cta_read_bytes_range"], [min(touches) * line, max(touches) * line])
        self.assertEqual(broadcast["repeated_full_line_cta_bytes_range"], [min(repeated), max(repeated)])

    def test_column_owner_and_full_products_or_worker_partials(self):
        rows, depth, columns = 256, 12, 1024
        spec, dag = contraction(rows, depth, columns)
        input_bytes = rows * depth * columns * 2
        weight_bytes = rows * depth * 4
        output_bytes = rows * columns * 2
        for stripe, packs, product_slots in ((64, 8, 128), (256, 32, 384)):
            stripes = columns // stripe
            grid = rows * stripes
            for placement in (Residence.REGISTER_RETAIN, Residence.SMEM_TILE):
                with self.subTest(stripe=stripe, producer=placement):
                    _, stages = self.price(spec, dag, schedule(dag, stripe, placement), self.c550)
                    producer, reduce, epilogue = stages
                    self.assertEqual([stage.grid_blocks for stage in stages], [grid] * 3)
                    self.assertEqual(sum(stage.device_kernel_launches for stage in stages), 1)
                    self.assert_issue(producer, grid * depth * packs, grid * product_slots, min(128, depth * packs))
                    self.assert_issue(epilogue, grid * packs, grid * 64, packs)
                    self.assertEqual([stage.hbm_bytes for stage in stages],
                                     [input_bytes + weight_bytes, 0, output_bytes])
                    self.assertEqual([stage.l2_bytes for stage in stages], [weight_bytes * (stripes - 1), 0, 0])
                    self.assert_broadcast(producer, rows, depth, depth, stripes, alignment=128)

                    staged = placement == Residence.SMEM_TILE
                    workers = 1 if staged else min(depth, 128 // packs)
                    merge_steps = depth - 1 if staged else workers - 1
                    partial_traffic = 0 if staged else 2 * rows * columns * (workers - 1) * 4
                    state = reduce.wave_reduction
                    self.assertIsNotNone(state)
                    self.assertEqual(state["column_packs_per_row_tile"], packs)
                    self.assertEqual(state["k_workers"], workers)
                    self.assertEqual(state["merge_lane_slots"], grid * 64 * merge_steps)
                    self.assertEqual(state["shared_partial_bytes"], partial_traffic)
                    self.assertEqual(state["cta_barriers"], grid)
                    self.assertEqual(sum(stage.smem_bytes for stage in stages),
                                     2 * rows * columns * depth * 4 if staged else partial_traffic)

    def test_odd_k_and_column_tail_round_each_instruction_at_hardware_wave_width(self):
        # With one BF16 per lane the stripes contain 17 and 12 packs. The first
        # stripe takes two separately issued iterations even though 187 groups
        # could fit in three wave64 instructions if they belonged to a flat loop.
        rows, depth, columns = 3, 11, 29
        for wave in (32, 64):
            profile = replace(self.c550, quota=replace(self.c550.quota, wave_size=wave))
            spec, dag = contraction(rows, depth, columns, wave=wave)
            with self.subTest(wave=wave):
                plan = schedule(dag, 17, Residence.REGISTER_RETAIN, vector_bytes=2)
                _, stages = self.price(spec, dag, plan, profile)
                producer, reduce, epilogue = stages
                self.assertEqual([s.grid_blocks for s in stages], [2 * rows] * 3)
                # Seven workers process 7+4 K values, then ten workers process 10+1.
                live_product_lanes = [7 * 17, 4 * 17, 10 * 12, 12]
                issued = sum(ceil(live / wave) * wave for live in live_product_lanes)
                self.assert_issue(producer, rows * depth * columns, rows * issued, 120)
                self.assert_issue(epilogue, rows * columns, rows * 2 * wave, 17)
                state = reduce.wave_reduction
                self.assertEqual(state["column_packs_per_row_tile"], 17)
                self.assertEqual(state["k_workers"], 7)
                self.assertEqual(state["merge_lane_slots"], rows * wave * ((7 - 1) + (10 - 1)))
                self.assertEqual(state["shared_partial_bytes"], 2 * 4 * rows * (17 * 6 + 12 * 9))
                self.assertEqual(state["cta_barriers"], rows * 2)
                self.assertEqual(sum(s.hbm_bytes for s in stages),
                                 rows * (depth * columns * 2 + depth * 4 + columns * 2))
                self.assertEqual(sum(s.l2_bytes for s in stages), rows * depth * 4)

    def test_wave_shuffle_or_shared_handoff_across_rows_in_one_cta(self):
        profiles = Path(__file__).resolve().parents[2] / "profiles"
        c600 = HardwareProfile.load_json(str(profiles / "c600_xcore1600_profile.json"))
        h200 = build_hardware_profile_from_calibrator_json({
            "device_meta": {"name": "NVIDIA H200", "compute_capability": "9.0a", "sm_count": 132, "warp_size": 32}
        })
        # Each stripe maps six K workers to eight column packs each. The 48
        # active lanes fit in one C600 wave and extend into a second Hopper warp.
        rows, depth, columns, stripes = 5, 6, 128, 2
        for profile in (c600, h200):
            wave = profile.quota.wave_size
            with self.subTest(profile=profile.profile_id):
                spec, dag = contraction(rows, depth, columns, wave=wave)
                plan = schedule(dag, columns // stripes, Residence.REGISTER_RETAIN, row_tile=3)
                _, stages = self.price(spec, dag, plan, profile)
                state = stages[1].wave_reduction
                self.assertEqual([s.grid_blocks for s in stages], [4] * 3)
                self.assertEqual((state["vector_elements"], state["k_workers"]), (8, depth))
                self.assertEqual(state["first_wave_k_rows"], min(depth, wave // 8))
                if wave == 64:
                    self.assertEqual(state["shuffle_lane_slots"], rows * stripes * (depth - 1) * 8 * wave)
                    self.assertEqual((state["shared_partial_bytes"], state["cta_barriers"]), (0, 0))
                else:
                    self.assertEqual(state["shuffle_lane_slots"], 0)
                    self.assertEqual(state["shared_partial_bytes"], rows * columns * (depth - 1) * 4 * 2)
                    # Per stripe, the two CTAs process 3 and 2 rows. Each row
                    # publishes once, with an extra barrier between adjacent rows.
                    self.assertEqual(state["cta_barriers"], stripes * ((3 + 2) + (2 + 1)))

    def test_pitched_broadcast_reports_cache_lines_for_each_allowed_base_alignment(self):
        source = ("def aggregate(payload, offsets):\n"
                  "    return (payload.float() - offsets.unsqueeze(-1)).sum(dim=-2).to(payload.dtype)")
        rows, depth, columns, pitch = 7, 5, 256, 9
        spec = extract_kernel_spec(read_tensor_function(source), {
            "payload": {"shape": [rows, depth, columns], "dtype": "bf16"},
            "offsets": {"shape": [rows, depth], "dtype": "fp32", "strides": [pitch, 1], "alignment_bytes": 16},
        })
        dag = next(dag for dag in spec.candidate_dags if dag.dag_id == "fused_kernel")
        for stripe in (64, 256):
            with self.subTest(stripe=stripe):
                _, stages = self.price(spec, dag, schedule(dag, stripe, Residence.REGISTER_RETAIN), self.c550)
                self.assert_broadcast(stages[0], rows, depth, pitch, columns // stripe, alignment=16)

    def test_materialized_edges_transfer_each_intermediate_in_both_directions(self):
        rows, depth, columns = 5, 7, 128
        spec, dag = contraction(rows, depth, columns)
        _, stages = self.price(spec, dag, schedule(dag, 64, Residence.MATERIALIZE_GLOBAL,
                                                   Residence.MATERIALIZE_GLOBAL), self.c550)
        self.assertEqual([stage.device_kernel_launches for stage in stages], [1, 1, 1])
        self.assertEqual(sum(stage.smem_bytes for stage in stages), 0)
        weight_requests = 2 * rows * depth * 4
        external_bytes = rows * depth * columns * 2 + weight_requests + rows * columns * 2
        products = rows * depth * columns * 4
        sums = rows * columns * 4
        self.assertEqual(sum(stage.hbm_bytes + stage.l2_bytes for stage in stages),
                         external_bytes + 2 * (products + sums))

    def test_candidate_search_prefers_more_columns_per_cta_at_fixed_block_and_vector(self):
        spec, dag = contraction(256, 12, 1024)
        entry, _, epilogue = dag.stages
        row, _, column = entry.active_axes
        fixed = {row: (1,), column: (64, 256), epilogue.active_axes[-1]: (256,)}
        dag = replace(dag, axes=[replace(a, tile_candidates=fixed.get(a.name, (a.extent,))) for a in dag.axes],
                      block_threads_candidates=(128,), vector_width_bytes_candidates=(16,),
                      mul_dtype_candidates=(DType.FP32,), acc_dtype_candidates=(DType.FP32,))
        spec = replace(spec, candidate_dags=[dag])
        points = generate_candidate_strategies(
            spec, wave_size=self.c550.quota.wave_size, available_units=self.c550.compute.units,
            shared_limit=self.c550.quota.max_shared_mem_per_block_bytes,
        )
        costs = {64: {}, 256: {}}
        for point in points:
            policy = tuple(point.residence_dict()[edge.edge_id] for edge in dag.edges)
            cost, _ = self.price(spec, dag, point, self.c550)
            stripe_costs = costs[point.tile_dict()[column]]
            stripe_costs[policy] = min(stripe_costs.get(policy, cost), cost)
        self.assertEqual(costs[64].keys(), costs[256].keys())
        self.assertLess(min(costs[256].values()), min(costs[64].values()))
        retained = (Residence.REGISTER_RETAIN, Residence.REGISTER_RETAIN)
        self.assertLess(costs[256][retained], costs[64][retained])
