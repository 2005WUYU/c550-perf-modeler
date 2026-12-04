"""Conservation of source operands, score work and split-KV partial states for dense SDPA."""
from dataclasses import replace
from math import ceil, isfinite
from pathlib import Path
import unittest

from fitters.h200_profile_fitter import build_hardware_profile_from_calibrator_json
from perf_modeler.core.attention_work import attention_work, dense_online_attention_detail, online_rescale_elements
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.kernel_schema import StrategyPoint
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import DType, ExecutionMode, ReductionPolicy


PROFILES = Path(__file__).resolve().parents[2] / "profiles"


def contract(batch=2, heads=(12, 3, 2), lengths=(3, 41), widths=(32, 48), causal=False,
             names=("tokens", "history", "payload")):
    query, key, value = names
    q_len, kv_len = lengths
    depth, channels = widths
    shapes = ((batch, heads[0], q_len, depth), (batch, heads[1], kv_len, depth),
              (batch, heads[2], kv_len, channels))
    source = (f"def f({query}, {key}, {value}):\n"
              f"    return F.scaled_dot_product_attention({query}, {key}, {value}, "
              f"enable_gqa=True, is_causal={causal})")
    return source, {name: {"shape": list(shape), "dtype": "bf16"} for name, shape in zip(names, shapes)}


def online(source, inputs, wave=64):
    spec = extract_kernel_spec(read_tensor_function(source), inputs, wave_size=wave,
                               execution_mode=ExecutionMode.STREAM_AMORTIZED)
    dag = next(dag for dag in spec.candidate_dags if dag.dag_id == "sdpa_online")
    return spec, dag


class GQAPhysics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c550 = HardwareProfile.load_json(str(PROFILES / "c550_operator_profile.json"))

    def fixed_plan(self, spec, dag, profile, head_tile, splits=1):
        stage, = dag.stages
        plan = StrategyPoint(
            dag.dag_id, tuple(zip(stage.active_axes, (1, head_tile, 3, 32, 16))), 128,
            mul_dtype=DType.BF16, split_k=splits,
            reduction_policy=ReductionPolicy.SPLIT_K_DETERMINISTIC if splits > 1 else ReductionPolicy.WAVE_SHUFFLE,
        )
        ok, reason, detail, occ = check_constraints_and_occupancy(spec, dag, plan, profile)
        self.assertTrue(ok, (reason, detail))
        _, _, (result,) = evaluate_strategy_cost(spec, dag, plan, occ, profile, independent_hardware_launches=True)
        return result, result.matrix_loop["attention_issue"]

    def test_fold_reads_each_physical_kv_head_and_preserves_outputs(self):
        # Two value stripes repeat Q and K, while each value channel belongs to one stripe.
        for names in (("q", "k", "v"), ("tokens", "history", "payload")):
            for k_heads, v_heads, fold, candidates in ((3, 2, 2, (1, 2)), (1, 1, 4, (1, 2, 3, 4, 6, 12))):
                with self.subTest(names=names, k_heads=k_heads, v_heads=v_heads):
                    spec, dag = online(*contract(names=names, heads=(12, k_heads, v_heads)))
                    stage, = dag.stages
                    batch_axis, head_axis = stage.active_axes[:2]
                    self.assertEqual(dag.axis_map()[batch_axis].tile_candidates, (1,))
                    self.assertEqual(dag.axis_map()[head_axis].tile_candidates, candidates)
                    grouped = {a.tensor_name: dict(a.grouped_axes) for a in stage.accesses}
                    self.assertEqual([grouped[n][head_axis] for n in names[1:]], [12 // k_heads, 12 // v_heads])
                    rows = 2 * 12 * 3
                    query_bytes = rows * 32 * 2
                    output_bytes = rows * 48 * 2
                    key_head_bytes = 41 * 32 * 2
                    value_head_bytes = 41 * 48 * 2
                    expected_unique = (query_bytes + output_bytes
                                       + 2 * (k_heads * key_head_bytes + v_heads * value_head_bytes))
                    for tile in (1, fold):
                        result, work = self.fixed_plan(spec, dag, self.c550, tile)
                        head_tiles = 2 * (12 // tile)
                        expected_requests = (2 * query_bytes + output_bytes
                                             + head_tiles * (2 * key_head_bytes + value_head_bytes))
                        self.assertEqual(result.hbm_bytes, expected_unique)
                        self.assertEqual(result.hbm_bytes + result.l2_bytes, expected_requests)
                        self.assertEqual(result.grid_blocks, head_tiles * 2)
                        self.assertEqual(work["matrix_rows_per_tile"], 3 * tile)
                        self.assertEqual(work["useful_flops"], 2 * rows * 41 * (32 + 48))
                        # Two value stripes, three live panels and 16x16x16 C550 fragments.
                        fragments = head_tiles * ceil(3 * tile / 16) * 2 * 3
                        self.assertEqual(work["qk_fragments"], fragments * 2)
                        self.assertEqual(work["pv_fragments"], fragments * 2)

    def test_split_search_partitions_only_live_sequence_panels(self):
        for causal in (False, True):
            with self.subTest(causal=causal):
                spec, dag = online(*contract(lengths=(19, 73), causal=causal))
                stage, = dag.stages
                detail = dense_online_attention_detail(spec, stage, dag.axis_map())
                row_lengths = [min(row + 1, 73) if causal else 73 for row in range(19)]
                plans = generate_candidate_strategies(
                    replace(spec, candidate_dags=[dag]), max_candidates_per_dag=256,
                    wave_size=self.c550.quota.wave_size, available_units=self.c550.compute.units,
                    shared_limit=self.c550.quota.max_shared_mem_per_block_bytes,
                )
                self.assertTrue(any(p.split_k > 1 for p in plans))
                for plan in plans:
                    tiles = plan.tile_dict()
                    seq_tile = tiles[stage.active_axes[-1]]
                    live_panels = ceil(max(row_lengths) / seq_tile)
                    self.assertLessEqual(plan.split_k, live_panels)
                    work = attention_work(detail, stage.active_axes, tiles, split_k=plan.split_k)
                    self.assertEqual(work["panels_on_longest_partition"], ceil(live_panels / plan.split_k))
                    self.assertEqual(work["useful_flops"], 2 * 2 * 12 * sum(row_lengths) * (32 + 48))

    def test_causal_rescale_once_per_subsequent_live_panel_in_each_partition(self):
        for q_len, kv_len in ((19, 31), (31, 19), (33, 33)):
            spec, dag = online(*contract(lengths=(q_len, kv_len), causal=True))
            detail = dense_online_attention_detail(spec, dag.stages[0], dag.axis_map())
            for panel in (3, 8):
                panel_starts = list(range(0, min(q_len, kv_len), panel))
                for splits in (1, 2, min(4, len(panel_starts))):
                    with self.subTest(q=q_len, kv=kv_len, panel=panel, splits=splits):
                        # Enumerate contiguous, balanced partitions in panel order. The
                        # first visible panel initializes a row; only later ones rescale it.
                        base, remainder = divmod(len(panel_starts), splits)
                        start = 0
                        carries = 0
                        for split in range(splits):
                            end = start + base + (split < remainder)
                            for row in range(q_len):
                                live = sum(key <= row for key in panel_starts[start:end])
                                carries += max(0, live - 1)
                            start = end
                        self.assertEqual(online_rescale_elements(detail, panel, splits), carries * 2 * 12 * 48)

    def test_split_partial_states_and_useful_work_across_profiles(self):
        # The Hopper fitter supplies a warp-32 fixture for geometry; timing is not under test.
        hopper = build_hardware_profile_from_calibrator_json({
            "device_meta": {"name": "NVIDIA H200", "compute_capability": "9.0a", "sm_count": 132, "warp_size": 32}
        })
        c600 = HardwareProfile.load_json(str(PROFILES / "c600_xcore1600_profile.json"))
        for profile in (self.c550, c600, hopper):
            with self.subTest(profile=profile.profile_id):
                spec, dag = online(*contract(), wave=profile.quota.wave_size)
                unsplit, before = self.fixed_plan(spec, dag, profile, head_tile=2)
                result, after = self.fixed_plan(spec, dag, profile, head_tile=2, splits=2)
                rows, stripes, splits = 2 * 12 * 3, 2, 2
                self.assertEqual(after["useful_flops"], 2 * rows * 41 * (32 + 48))
                for key in ("useful_flops", "qk_fragments", "pv_fragments"):
                    self.assertEqual(before[key], after[key])
                self.assertEqual((before["panels_on_longest_partition"], after["panels_on_longest_partition"]), (3, 2))
                self.assertEqual((unsplit.device_kernel_launches, result.device_kernel_launches), (1, 2))
                split = after["split_kv"]
                partial, combine = split["partial"], split["combine"]
                self.assertEqual((split["rows"], split["output_stripes"], split["split_count"]), (rows, stripes, splits))
                numerators = rows * 48 * splits * 4
                statistics = rows * stripes * splits * 2 * 4
                self.assertEqual((split["numerator_bytes"], split["row_statistic_bytes"]), (numerators, statistics))
                self.assertEqual(partial["workspace_write_bytes"], numerators + statistics)
                self.assertEqual(combine["workspace_read_bytes"], partial["workspace_write_bytes"])
                self.assertEqual(combine["output_write_bytes"], rows * 48 * 2)
                self.assertEqual(partial["grid_blocks"], unsplit.grid_blocks * splits)
                self.assertEqual((combine["grid_blocks"], combine["block_threads"]), (rows * stripes, profile.quota.wave_size))
                # Splits reread Q once per extra partition, and write/read the intermediate states once.
                repeat_q = rows * 32 * 2 * stripes * (splits - 1)
                self.assertEqual(result.hbm_bytes + result.l2_bytes - unsplit.hbm_bytes - unsplit.l2_bytes,
                                 repeat_q + 2 * (numerators + statistics))
                self.assertAlmostEqual(result.stage_total_us - result.launch_sync_us,
                                       partial["body_us"] + combine["body_us"], delta=0.002)

    def test_merge_streams_maxima_again_only_beyond_wave_width(self):
        wave = self.c550.quota.wave_size
        spec, dag = online(*contract(batch=1, heads=(4, 2, 2), lengths=(3, (wave + 1) * 16)))
        for splits in (wave, wave + 1):
            with self.subTest(splits=splits):
                stage, issue = self.fixed_plan(spec, dag, self.c550, head_tile=2, splits=splits)
                split = issue["split_kv"]
                merge = split["combine"]
                reread = merge["grid_blocks"] * splits * 4 if splits > wave else 0
                self.assertEqual(merge["extra_maximum_read_bytes"], reread)
                self.assertEqual(merge["workspace_read_bytes"], split["workspace_bytes"] + reread)
                self.assertEqual(merge["l2_bytes"], merge["workspace_read_bytes"])
                self.assertEqual(stage.l2_bytes, split["partial"]["l2_bytes"] + merge["l2_bytes"])
                # Each stripe fits within a wave. Load one vector row per split,
                # plus two streams of statistics (three when maxima are reread).
                reads = splits + (2 + int(splits > wave)) * ceil(splits / wave)
                self.assertEqual(merge["wave_load_requests"], merge["grid_blocks"] * reads)

    def test_source_search_ranks_online_candidate_and_reports_device_body(self):
        source, inputs = contract(batch=1, heads=(14, 2, 2), lengths=(1, 35), widths=(16, 16))
        report = evaluate_source(source, inputs, profile=self.c550)
        self.assertEqual(report["outputs"][0]["shape"], [1, 14, 1, 16])
        self.assertEqual(report["selected"]["dag"], "sdpa_online")
        self.assertLess(report["candidate_graphs"]["sdpa_online"], report["candidate_graphs"]["sdpa_materialized"])
        self.assertTrue(isfinite(report["device_body_us"]))
        self.assertGreater(report["device_body_us"], 0)
        self.assertLess(report["device_body_us"], report["predicted_us"])
