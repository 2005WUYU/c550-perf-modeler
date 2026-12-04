import json
import unittest
from dataclasses import asdict, replace
from pathlib import Path

from perf_modeler.core.matrix_cache_lines import _two_dimensional
from perf_modeler.core.matrix_issue import (
    _mma_shared_bank_rounds, _panel_probe_times, grid_fragment_loads, mma_fragment_loads, mma_owner_grid,
)
from perf_modeler.core.constraint_pruner import check_constraints_and_occupancy
from perf_modeler.core.cost_estimator import evaluate_strategy_cost
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.schemas.types import ExecutionMode, MovementEngine


class MatrixIssueTest(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[2]
        self.profile = HardwareProfile.load_json(str(root / "profiles/c550_operator_profile.json"))
        tensors = {"x": {"shape": [33, 384], "dtype": "bf16"}, "w": {"shape": [192, 384], "dtype": "bf16"}}
        self.spec = extract_kernel_spec(read_tensor_function("def f(x, w): return x @ w.T"), tensors,
                                        execution_mode=ExecutionMode.STREAM_AMORTIZED)
        self.dag = self.spec.candidate_dags[0]
        candidate = next(s for s in generate_candidate_strategies(self.spec) if
                         s.dag_id == self.dag.dag_id and s.movement_engine == MovementEngine.LDG_STS)
        axes = [a.name for a in self.dag.axes]
        self.strategy = replace(candidate, tile_sizes=tuple(zip(axes, (16, 16, 16))),
                                block_threads=256, vector_width_bytes=16, split_k=1)

    def price(self, strategy):
        _, _, _, occupancy = check_constraints_and_occupancy(self.spec, self.dag, strategy, self.profile)
        _, _, stages = evaluate_strategy_cost(self.spec, self.dag, strategy, occupancy, self.profile)
        return stages[0]

    def test_independent_matrix_candidate_keeps_native_activity_envelope(self):
        spec, dag, point, profile = self.spec, self.dag, self.strategy, self.profile
        _, _, _, occ = check_constraints_and_occupancy(spec, dag, point, profile)
        hardware = evaluate_strategy_cost(spec, dag, point, occ, profile, independent_hardware_launches=True)[2][0]
        framework = evaluate_strategy_cost(spec, dag, point, occ, profile, force_unfused_stages=True)[2][0]
        self.assertEqual(hardware.grid_blocks, framework.grid_blocks)
        self.assertEqual(hardware.launch_sync_us, framework.launch_sync_us)
        self.assertEqual(hardware.native_activity_envelope, profile.native_activity_envelope(point.block_threads, hardware.grid_blocks))
        self.assertIsNone(framework.native_activity_envelope)
        self.assertEqual(hardware.stage_total_us, self.price(point).stage_total_us)

    def test_mma_owner_and_global_width_count_different_units(self):
        stage = self.price(self.strategy)
        json.dumps(asdict(stage))
        issue = stage.matrix_loop
        self.assertEqual(issue["mma_waves_per_cta"], 1)
        self.assertEqual(issue["waves_per_cta"], 4)
        self.assertEqual(issue["mma_wave_instructions"], 3 * 12 * 24)
        self.assertEqual(issue["full_panel_packed_global_wave_loads"], 2)
        self.assertEqual(issue["full_panel_packed_shared_wave_stores"], 2)
        direct = self.price(replace(self.strategy, movement_engine=MovementEngine.BSM_DIRECT)).matrix_loop
        self.assertEqual(direct["full_panel_packed_shared_wave_stores"], 0)

    def test_grouped_batch_reuses_only_the_broadcast_operand(self):
        for weights, expected in (([32, 32], 32), ([3, 32, 32], 96)):
            inputs = {"x": {"shape": [3, 32, 32], "dtype": "bf16"}, "w": {"shape": weights, "dtype": "bf16"}}
            self.spec = extract_kernel_spec(read_tensor_function("def f(x,w): return x @ w.transpose(-1,-2)"), inputs)
            self.dag = self.spec.candidate_dags[0]
            sizes = tuple(zip((a.name for a in self.dag.axes), (3, 16, 16, 16)))
            st = replace(self.strategy, dag_id=self.dag.dag_id, tile_sizes=sizes, vector_width_bytes=2)
            by_name = self.price(st).matrix_loop["packed_global_wave_loads_per_operand"]
            self.assertEqual(by_name["x"], {2: 96})
            right = next(value for name, value in by_name.items() if name != "x")
            self.assertEqual(right, {2: expected})

    def test_full_cta_and_hot_panel_handoff_use_their_own_units(self):
        axes = [a.name for a in self.dag.axes]
        # Last M tile covers a single row. It shortens the total work but leaves
        # the critical interior tile and the K dependency chain unchanged.
        strategy = replace(self.strategy, tile_sizes=tuple(zip(axes, (32, 32, 64))),
                           movement_engine=MovementEngine.BSM_DIRECT)
        loop = self.price(strategy).matrix_loop
        self.assertEqual(loop["longest_accumulator_chain"], 24)
        self.assertEqual(loop["max_mma_wave_instructions_per_cta"], 4 * 24)
        self.assertGreater(loop["max_mma_wave_instructions_per_cta"],
                           loop["mma_wave_instructions"] / loop["grid_blocks"])
        self.assertGreater(loop["one_cta_mma_floor_us"], 0)
        self.assertEqual(loop["bsm_dependent_handoff"]["path"], "cta_rendezvous_ns")
        one_wave = self.price(replace(strategy, block_threads=64)).matrix_loop
        self.assertEqual(one_wave["bsm_dependent_handoff"]["path"], "same_wave_ns")
        register = self.price(replace(strategy, movement_engine=MovementEngine.LSU_SCALAR_VEC)).matrix_loop
        self.assertNotIn("bsm_dependent_handoff", register)

    def test_vector_tail_keeps_its_own_lane_width(self):
        tensors = {name: {"shape": [1, 17], "dtype": "bf16"} for name in ("x", "w")}
        self.spec = extract_kernel_spec(read_tensor_function("def f(x,w): return x @ w.T"), tensors)
        self.dag = self.spec.candidate_dags[0]
        st = replace(self.strategy, dag_id=self.dag.dag_id,
                     tile_sizes=tuple(zip((a.name for a in self.dag.axes), (1, 1, 16))))
        ledger = self.price(st).matrix_loop
        self.assertEqual(ledger["global_wave_loads_by_lane_bytes"], {16: 2, 2: 2})

    def test_strided_cache_line_counts_match_touched_addresses(self):
        rows, depth, row_tile, panel, split, line = 13, 37, 5, 6, 3, 128
        for row_stride, k_stride in ((82, 2), (2, 34)):
            retained = independent = 0
            for first_row in range(0, rows, row_tile):
                begin = 0
                for part in range(split):
                    stop = begin + depth // split + (part < depth % split)
                    combined = set()
                    for start in range(begin, stop, panel):
                        touched = {(10 + i * row_stride + j * k_stride) // line
                                   for i in range(first_row, min(rows, first_row + row_tile))
                                   for j in range(start, min(stop, start + panel))}
                        combined.update(touched)
                        independent += len(touched)
                    retained += len(combined)
                    begin = stop
            self.assertEqual(_two_dimensional(rows, depth, row_tile, panel, split, row_stride, k_stride, 2, line, 10),
                             (retained, independent))

    def test_native_fragment_bank_work_depends_on_addresses(self):
        # Two packed shared operands, four 16-lane row groups per wave.
        self.assertEqual([_mma_shared_bank_rounds(k, False, 32, 4, 16) for k in (32, 64, 128)], [64, 128, 128])
        self.assertEqual([_mma_shared_bank_rounds(k, True, 32, 4, 16) for k in (32, 64, 128)], [32, 16, 16])
        loop = self.price(self.strategy).matrix_loop
        self.assertGreater(loop["shared_operand_issue"]["service_us"], 0)
        direct = self.price(replace(self.strategy, movement_engine=MovementEngine.LSU_SCALAR_VEC)).matrix_loop
        self.assertNotIn("shared_operand_issue", direct)

    def test_packed_fragment_reuse_matches_owner_and_padded_row_pitch(self):
        for rows, cols, pitch, waves in ((4, 4, 4, 2), (3, 2, 4, 8), (7, 3, 5, 4), (1, 1, 1, 8)):
            a_loads = {(r, (r*pitch+c) % waves) for r in range(rows) for c in range(cols)}
            b_loads = {(c, (r*pitch+c) % waves) for r in range(rows) for c in range(cols)}
            self.assertEqual(mma_fragment_loads(rows, cols, pitch, waves), (len(a_loads), len(b_loads)))

    def test_accumulator_store_requests_match_wave_lane_addresses(self):
        from perf_modeler.core.matrix_output import tile_store_requests
        for m in (1, 3, 4, 7, 16, 17, 31):
            for n in (1, 3, 4, 8, 15, 16, 17, 20, 31):
                scalar = wide = narrow = 0
                for row in range(0, m, 16):
                    for col in range(0, n, 16):
                        # Reconstruct the four accumulator stores per lane, then
                        # the independent butterfly kernel's contiguous addresses.
                        for h in range(4):
                            scalar += any(row + lane//16*4 + h < m and col + lane%16 < n
                                          for lane in range(64))
                        positions = [(row + lane//16*4 + lane%4, col + lane%16//4*4)
                                     for lane in range(64)]
                        wide += any(r < m and c+4 <= n for r,c in positions)
                        for u in range(4):
                            narrow += any(r < m and c < n and c+4 > n and c+u < n for r,c in positions)
                self.assertEqual(tile_store_requests(m,n,16,16,4,4), (scalar,wide,narrow))

    def test_packed_schedule_counts_partial_k32_and_keeps_both_feed_costs(self):
        from types import SimpleNamespace
        from perf_modeler.core.matrix_issue import _compare_packed_feed

        quota = self.profile.quota
        occ = SimpleNamespace(live_registers_per_thread=32, blocks_per_cu_residency=1,
                              max_blocks_on_busiest_cu=1, active_waves_per_cu=4,
                              grid_blocks=104, active_cu_count=104)
        probe = {"source": "synthetic K32 instruction probe",
                 "ns_per_k_pair_by_tile_k": {"64": {"xor": {"4": {"lds64": 30, "lds128": 18, "register": 6}}}}}
        ledger = {"a_fragment_wave_loads": 9, "b_fragment_wave_loads": 15, "service_us": 12}
        _compare_packed_feed(ledger, probe, quota, occ, 4, 64, True, 3, 2, 3, 2, 2)
        self.assertEqual(ledger["selected_feed"], "lds128")
        self.assertEqual(ledger["feed_candidates"]["lds128"]["wave_reads"], 16)
        self.assertEqual(ledger["service_us"], 8)
        self.assertEqual(ledger["feed_candidates"]["lds64"]["service_us"], 12)

    def test_rectangular_fragment_owners_preserve_capacity_and_count_edge_reads(self):
        import math
        for rows in range(1, 12):
            for columns in range(1, 12):
                for waves in (1, 2, 4, 8, 16):
                    grid = mma_owner_grid(rows, columns, waves)
                    if grid is None:
                        continue
                    rg, cg = grid
                    self.assertEqual(rg * cg, waves)
                    self.assertLessEqual(math.ceil(rows/rg) * math.ceil(columns/cg), math.ceil(rows*columns/waves))
                    active_rows, active_columns = (rows+1)//2, (columns+1)//2
                    owners = [(r, c, (r % rg, c % cg)) for r in range(active_rows) for c in range(active_columns)]
                    a = {(r, wave) for r, c, wave in owners}
                    b = {(c, wave) for r, c, wave in owners}
                    self.assertEqual(grid_fragment_loads(active_rows, active_columns, *grid), (len(a), len(b)))
        self.assertEqual(mma_owner_grid(8, 8, 4), (2, 2))

    def test_materialized_operand_has_same_panel_and_requests_as_external_matrix(self):
        inputs = {"x":{"shape":[64,256],"dtype":"bf16"}, "w":{"shape":[128,256],"dtype":"bf16"}}
        observed = []
        for source in ("def f(x,w):\n h=x+x\n return h@w.T", "def f(x,w): return x@w.T"):
            spec = extract_kernel_spec(read_tensor_function(source), inputs)
            dag = spec.candidate_dags[0]
            plan = next(p for p in generate_candidate_strategies(spec) if p.dag_id == dag.dag_id
                        and p.movement_engine == MovementEngine.BSM_DIRECT)
            plan = replace(plan, tile_sizes=tuple((a.name,min(64,a.extent)) for a in dag.axes),
                           split_k=1,pipeline_stages=2,block_threads=128)
            ok, _, _, occ = check_constraints_and_occupancy(spec,dag,plan,self.profile)
            self.assertTrue(ok)
            stage = evaluate_strategy_cost(spec,dag,plan,occ,self.profile)[2][-1]
            self.assertEqual(occ.shared_mem_bytes_per_block, 2 * (64+64) * 64 * 2)
            self.assertEqual(stage.matrix_loop["global_wave_loads_by_lane_bytes"], {16:128})
            observed.append((stage.mem_net_us, stage.comp_net_us,
                             stage.matrix_loop["cache_line_footprint"]["adjacent_k_retained"]))
        self.assertEqual(*observed)

    def test_independent_refill_work_keeps_issue_under_two_wait_windows(self):
        curve = {"by_cta_waves": {str(n): {
            "serial": {"setup_ns": latency, "ns_per_wave_request": 5},
            "paired": {"setup_ns": latency/2, "ns_per_wave_request": 5},
        } for n, latency in ((1, 100), (4, 160))}}
        self.assertEqual(_panel_probe_times(curve, 2, 8), {"serial": 160, "paired": 100})
        self.assertEqual(_panel_probe_times(curve, 8, 8), {})

    def test_more_global_read_issues_change_cost_at_fixed_grid(self):
        # A synthetic issuer exposes this particular resource without measuring or
        # relying on one device. Equal rates isolate the change in request count.
        constant_rate = {"1": 20, "8": 20}
        self.profile.compute.matrix_load_issue = {
            "source": "unit test", "requests_per_us": {"ldg": {"2": constant_rate, "16": constant_rate}}}
        wide = self.price(self.strategy)
        narrow = self.price(replace(self.strategy, vector_width_bytes=2))
        self.assertEqual(wide.matrix_loop["grid_blocks"], narrow.matrix_loop["grid_blocks"])
        self.assertGreater(narrow.matrix_loop["global_load_issue_service_us"], wide.matrix_loop["global_load_issue_service_us"])
        self.assertGreater(narrow.stage_total_us, wide.stage_total_us)
