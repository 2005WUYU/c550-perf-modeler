"""Four-field contracts for page reads, variable lengths and partial in-place KV writes."""

from dataclasses import replace
from pathlib import Path
import unittest

from perf_modeler.core.engine import PerfModelingPlatform
from perf_modeler.schemas.profile_schema import HardwareProfile
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.types import ResidencePolicy

try:
    import torch
    from examples.ref_paged_gqa import paged_gqa, kv_cache_update, decode_request_rows
except ImportError:
    torch = None

SOURCE = (Path(__file__).resolve().parents[2] / "examples/ref_paged_gqa.py").read_text()


def tensor(shape, dtype="bf16", **extra):
    return {"shape": shape, "dtype": dtype, **extra}


def page_inputs(page_size, lengths=None):
    return {
        "q": tensor([2, 4, 1, 8]),
        "k_pool": tensor([5, page_size, 2, 8]),
        "v_pool": tensor([5, page_size, 2, 6]),
        "page_table": tensor([2, 2], "int32"),
        "kv_lens": tensor([2], "int32", **({"sample_indices": lengths} if lengths is not None else {})),
    }


class PagedKVSourceTest(unittest.TestCase):
    def test_pv_lane_ownership_counts_tail_waves_and_scalar_issue(self):
        from perf_modeler.core.attention_work import pv_wave_requests

        layout = pv_wave_requests([97], 1, 16, 16, 2, 16, 64)
        # Two lanes share each token. The last, mostly inactive wave still issues one vector.
        self.assertEqual(layout["value_wave_reads"], 4)
        self.assertEqual(layout["indexed_vector_reads"], 12)
        self.assertEqual(layout["linear_vector_reads"], 8)
        self.assertEqual(layout["scalar_issue_same_ownership_reads"], 40)
        self.assertEqual(layout["one_channel_per_lane_reads"], 75)

    def test_paged_decode_output_stripes_repeat_keys_but_partition_values(self):
        from types import SimpleNamespace
        from perf_modeler.core.attention_work import simt_decode_service
        from perf_modeler.schemas.types import DType

        profile_path = Path(__file__).resolve().parents[2] / "profiles/c550_operator_profile.json"
        profile = HardwareProfile.load_json(str(profile_path))
        from perf_modeler.schemas.kernel_schema import TensorAccessSpec, TensorContract
        operands = ("q","pool","pool","ids","out")
        tensors = {name:TensorContract(name, (64,64), DType.INT32 if name == "ids" else DType.BF16)
                   for name in operands}
        accesses = [
            TensorAccessSpec("q","read",("query",)),
            TensorAccessSpec("pool","read",("key",),is_indirect_gather=True),
            TensorAccessSpec("pool","read",("key","value"),is_indirect_gather=True),
            TensorAccessSpec("ids","read",("key",)),
            TensorAccessSpec("out","write",("query","value")),
        ]
        stage = SimpleNamespace(active_axes=("query","value","key"), accesses=accesses)
        occ = SimpleNamespace(active_cu_count=4, active_waves_per_cu=8)
        strategy = SimpleNamespace(mul_dtype=DType.BF16, acc_dtype=DType.FP32, vector_width_bytes=16, block_threads=512)
        detail = dict(query_length=1,query_heads=4,key_width=64,value_width=64,
                      priced_seq_lens=[64],page_tables={"ids":{"page_tokens":16}})
        def service(stripe, panel=64):
            return simt_decode_service(profile,detail,{"mode":"simt","output_stripes":64//stripe},
                                       {"value":stripe,"key":panel},stage,strategy,occ,tensors)
        narrow, wide = service(16), service(32)
        self.assertEqual(narrow["issued_wave_reads_by_operand"]["key"], 2 * wide["issued_wave_reads_by_operand"]["key"])
        self.assertEqual(narrow["issued_wave_reads_by_operand"]["value"], wide["issued_wave_reads_by_operand"]["value"])
        self.assertEqual(narrow["score_exponents"], 2 * wide["score_exponents"])
        full_train = narrow["finite_operand_chain"]
        split_train = service(16, 32)["finite_operand_chain"]
        for field in ("first_vector_reads_per_wave", "second_vector_reads_per_wave", "incremental_us"):
            self.assertEqual(full_train[field], split_train[field])
        mixed = narrow["streamed_bf16_fma_by_lane_bytes"][16]
        self.assertEqual(mixed["wave_requests"], sum(narrow["issued_wave_reads_by_operand"][k] for k in ("key","value")))
        self.assertGreater(narrow["streamed_bf16_fma_us"], wide["streamed_bf16_fma_us"])
        # Preserve the actual query layout and dtype even with BF16 multiply precision.
        tensors["q"] = replace(tensors["q"], dtype=DType.FP32, physical_strides=(128,2))
        strided = service(16)
        self.assertLess(strided["fp32_widened_inputs"],narrow["fp32_widened_inputs"])
        self.assertGreater(strided["wave_reads_by_lane_bytes"][4],narrow["wave_reads_by_lane_bytes"][4])
        stage.accesses = [accesses[i] for i in (4,2,3,1,0)]
        self.assertEqual(service(16),strided)
        self.assertEqual(narrow["phase_wave_read_estimates"]["output_copy"], narrow["output_wave_stores"])

    def test_short_stream_uses_both_operand_lengths_and_grid(self):
        from perf_modeler.core.operand_chain import short_operand_service
        table={"grid":[1,5],"waves":[1,4],"first_reads":[0,8],"second_reads":[0,4]}
        table["incremental_us"]=[[[[g+w+2*a+3*b for b in table["second_reads"]]
                                  for a in table["first_reads"]] for w in table["waves"]] for g in table["grid"]]
        inside=short_operand_service(table,3,2,6,3)
        self.assertAlmostEqual(inside["incremental_us"],3+2+2*6+3*3)
        self.assertTrue(inside["inside_calibration_box"])
        outer=short_operand_service(table,10,2,6,3)
        self.assertFalse(outer["inside_calibration_box"])
        self.assertAlmostEqual(outer["incremental_us"],5+2+2*6+3*3)

    def test_vector_panel_can_cover_a_whole_ragged_row(self):
        from perf_modeler.core.attention_work import serial_paged_panel_service

        source = """def attention(q, pool, ids, out):
    packed = torch.index_select(pool, 0, ids[0].long()).reshape(-1, 2, 16)[:323]
    k, v = packed.split(8, dim=-1)
    ctx = F.scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0),
        k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0), enable_gqa=True)
    out[:1].copy_(ctx.squeeze(0).transpose(0, 1))
    return out"""
        inputs = {"q": tensor([1, 4, 8]), "pool": tensor([43, 16, 2, 16]),
                  "ids": tensor([1, 21], "int32"), "out": tensor([1, 4, 8])}
        spec = extract_kernel_spec(read_tensor_function(source), inputs)
        vector = next(d for d in spec.candidate_dags if d.dag_id == "paged_online_simt")
        for target_wave in (32, 64):
            target = extract_kernel_spec(read_tensor_function(source), inputs, wave_size=target_wave)
            vector_dag = next(d for d in target.candidate_dags if d.dag_id == "paged_online_simt")
            matrix_dag = next(d for d in target.candidate_dags if d.dag_id == "packed_paged_online")
            self.assertEqual(vector_dag.block_threads_candidates,
                             tuple(sorted({target_wave, *matrix_dag.block_threads_candidates})))
            self.assertNotIn(target_wave, matrix_dag.block_threads_candidates)
        seq = next(a for a in vector.axes if a.name == vector.stages[0].active_axes[-1])
        self.assertIn(seq.extent, seq.tile_candidates)
        self.assertIn(256, seq.tile_candidates)
        profile_path = Path(__file__).resolve().parents[2] / "profiles/c550_operator_profile.json"
        profile = HardwareProfile.load_json(str(profile_path))
        def carry(tile):
            cost = serial_paged_panel_service(profile, spec.tags["paged_kv"], {"mode":"simt"},
                                              tile, 1.0, None)
            return cost["interpanel_carry_us"]
        self.assertEqual(carry(323), 0.0)
        self.assertGreater(carry(256), 0.0)
        self.assertAlmostEqual(carry(128), 2 * carry(256))

    def test_direct_mma_key_and_value_have_different_operand_strides(self):
        from types import SimpleNamespace
        from perf_modeler.core.attention_work import direct_mma_panel_issue
        from perf_modeler.schemas.types import DType

        profile = HardwareProfile.load_json(str(Path(__file__).resolve().parents[2] / "profiles/c550_operator_profile.json"))
        detail = {"key_width": 64, "priced_seq_lens": [33]}
        work = {"mode": "mma", "pv_probability_components": 3}
        strategy = SimpleNamespace(block_threads=512, mul_dtype=DType.BF16)
        occ = SimpleNamespace(active_cu_count=8, active_waves_per_cu=8, grid_blocks=8, blocks_per_cu_residency=1)
        plan = direct_mma_panel_issue(profile, detail, work, {"v":16,"k":32}, ("q","v","k"),
                                      strategy, occ, 1.371)
        self.assertEqual(plan["qk_K_loads_per_cta"], 12)
        self.assertEqual(plan["pv_V_scalar_loads_per_cta"], 9)
        self.assertEqual(plan["pv_fragment_owners_per_cta"], 1)
        self.assertEqual(plan["qk_fragment_owners_per_cta"], 2)
        service = plan["operand_load_service"]
        self.assertEqual(service["K"]["issuing_waves_per_active_cu"], 2)
        self.assertEqual(service["V"]["issuing_waves_per_active_cu"], 1)
        self.assertEqual(service["K"]["wave_requests"], 12 * 8)
        self.assertEqual(service["V"]["interpolation"], "measured_wave_count")

    def test_packed_pool_split_and_direct_write(self):
        source = """def attention(q, pool, ids, out):
    packed = torch.index_select(pool, 0, ids[0].long()).reshape(-1, 2, 16)[:13]
    k, v = packed.split(8, dim=-1)
    ctx = F.scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0),
        k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0), enable_gqa=True)
    out[:1].copy_(ctx.squeeze(0).transpose(0, 1))
    return out"""
        inputs = {"q": tensor([1, 4, 8]), "pool": tensor([7, 5, 2, 16]),
                  "ids": tensor([1, 3], "int32"), "out": tensor([1, 4, 8])}
        spec = extract_kernel_spec(read_tensor_function(source), inputs)
        detail = spec.tags["paged_kv"]
        self.assertEqual(detail["logical_kv_bytes"], 13 * 2 * 16 * 2)
        self.assertEqual(detail["page_tables"]["ids"]["logical_page_entries"], 3)
        direct = next(d for d in spec.candidate_dags if d.dag_id == detail["candidate"])
        (stage,) = direct.stages
        from perf_modeler.core.attention_work import attention_work

        tiles = {a.name: a.extent for a in direct.axes}
        one = attention_work({**detail, "pv_probability_components": 1}, stage.active_axes, tiles,
                             (16, 16, 16))
        corrected = attention_work(detail, stage.active_axes, tiles, (16, 16, 16))
        self.assertEqual(corrected["pv_fragments"], 3 * one["pv_fragments"])
        self.assertEqual(corrected["qk_fragments"], one["qk_fragments"])
        self.assertEqual(stage.primitive_ids, (0, 1, 2, 3))
        self.assertEqual(stage.accesses[-1].tensor_name, "out")
        self.assertEqual(len([a for a in stage.accesses if a.tensor_name == "pool"]), 2)
        swapped = source.replace("k, v = packed.split", "v, k = packed.split")
        self.assertNotIn("paged_kv", extract_kernel_spec(read_tensor_function(swapped), inputs).tags)

    def test_packed_extend_counts_only_visible_keys_for_the_returned_queries(self):
        from scripts.packed_extend_reference import extend_work

        lengths, new, prefix = [8, 4, 3], [2, 4, 0], [6, 0, 3]
        causal = extend_work(lengths, new, prefix, 4, 8, 16)
        self.assertEqual(causal["per_request_score_pairs_per_head"], [15, 10, 0])
        self.assertEqual(causal["qk_flops"], 2 * 100 * 8)
        window = extend_work(lengths, None, prefix, 4, 8, 16, sliding_window_size=2)
        self.assertEqual(window["per_request_score_pairs_per_head"], [6, 9, 0])
        self.assertIsNone(extend_work(lengths, None, None, 4, 8, 16))

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_conditional_extend_writes_the_correct_offset_with_a_nonzero_prefix(self):
        from scripts.packed_extend_reference import extend_reference, request_source

        rng = torch.Generator().manual_seed(82791)
        lens, prefix, new = torch.tensor([3, 7]), torch.tensor([0, 3]), torch.tensor([3, 4])
        ids = torch.tensor([4, 1])
        mapping = torch.randint(44, (7, 19), dtype=torch.int32, generator=rng)
        q = torch.randn(7, 6, 8, dtype=torch.float64, generator=rng)
        key = torch.randn(44, 2, 8, dtype=q.dtype, generator=rng)
        value = torch.randn(44, 2, 5, dtype=q.dtype, generator=rng)
        options = dict(enable_gqa=True, scaling=.2, causal=True, sliding_window_size=2)
        out = torch.empty(7, 12, 5, dtype=q.dtype)[:, ::2]
        gold = torch.empty_strided(out.shape, out.stride(), dtype=q.dtype)
        rest = (key, value, mapping, ids, lens, prefix, new)
        extend_reference(q, gold, *rest, **options)
        start = 0
        for i, (n, p, e) in enumerate(zip(lens.tolist(), prefix.tolist(), new.tolist())):
            env = {"torch":torch, "F":torch.nn.functional}
            exec(request_source(i, start, e, p, n, options), env)
            view = env["extend_one"](q, out, *rest)
            self.assertEqual(view.data_ptr(), out[start:].data_ptr())
            start += e
        torch.testing.assert_close(out, gold, atol=1e-14, rtol=1e-12)

    def test_grouped_head_ctas_reread_keys_at_every_value_stripe(self):
        from perf_modeler.core.memory_model import access_projection

        inputs = page_inputs(3, [6, 6])
        spec = extract_kernel_spec(read_tensor_function(SOURCE, "paged_gqa"), inputs)
        dag = next(d for d in spec.candidate_dags if d.dag_id == "paged_online_attention")
        (stage,) = dag.stages
        batch, head, query, value, seq = stage.active_axes
        axes = dag.axis_map()
        par = [axes[n] for n in (batch, head, query, value)]
        acc = {a.tensor_name: a for a in stage.accesses}
        tiles = {batch: 1, head: 1, query: 1, value: 3, seq: 6}
        ku, kr = access_projection(acc["k_pool"], axes, par, tiles)
        vu, vr = access_projection(acc["v_pool"], axes, par, tiles)
        self.assertEqual(ku * acc["k_pool"].elements_per_point, 2 * 6 * 2 * 8)
        self.assertEqual(vu * acc["v_pool"].elements_per_point, 2 * 6 * 2 * 6)
        self.assertEqual((kr, vr), (4.0, 2.0))
        self.assertEqual(access_projection(acc["k_pool"], axes, par, {**tiles, head: 2, value: 6})[1], 1.0)
        self.assertEqual(access_projection(acc["v_pool"], axes, par, {**tiles, head: 3})[1], 1.5)

    def test_matrix_fragments_and_repeated_scores_follow_output_stripes(self):
        from perf_modeler.core.attention_work import attention_work

        detail = {
            "query_length": 1,
            "key_width": 16,
            "value_width": 48,
            "query_heads": 4,
            "sequence_capacity": 17,
            "priced_seq_lens": [17],
        }
        axes = ("batch", "heads", "q", "v", "seq")
        work = attention_work(detail, axes, {"q": 1, "v": 16, "seq": 16}, (16, 16, 16))
        self.assertEqual((work["qk_fragments"], work["pv_fragments"]), (24, 24))
        vector = attention_work(detail, axes, {"q": 1, "v": 16, "seq": 16})
        self.assertEqual(vector["qk_issued_flops"], 2 * 4 * 17 * 16 * 3)
        self.assertEqual(vector["pv_issued_flops"], 2 * 4 * 17 * 48)
        self.assertEqual(work["useful_flops"], vector["useful_flops"])
        full = attention_work(detail, axes, {"q": 1, "v": 48, "seq": 16}, (16, 16, 16))
        self.assertEqual(full["qk_fragments"] * 3, work["qk_fragments"])
        self.assertEqual(full["pv_fragments"], work["pv_fragments"])

    def test_request_row_indirection_and_caller_output(self):
        inputs = {
            "query": tensor([3, 4, 8]),
            "output": tensor([3, 4, 6]),
            "k_cache": tensor([39, 2, 8]),
            "v_cache": tensor([39, 2, 6]),
            "req_to_token": tensor([11, 7], "int32"),
            "req_pool_indices": tensor([3], "int64"),
            "seq_lens": tensor([3], "int32", sample_indices=[2, 7, 1]),
        }
        spec = extract_kernel_spec(read_tensor_function(SOURCE, "decode_request_rows"), inputs)
        info = spec.tags["paged_kv"]
        self.assertEqual(info["request_row_selectors"], {"req_to_token": "req_pool_indices"})
        self.assertEqual(info["destination_input"], "output")
        self.assertEqual(info["logical_kv_bytes"], 10 * 2 * (8 + 6) * 2)
        self.assertEqual(spec.tags["output_contracts"][0]["aliases_input"], "output")
        direct = next(d for d in spec.candidate_dags if d.dag_id == info["candidate"])
        self.assertTrue(
            any(a.tensor_name == "output" and a.access_mode == "write" for a in direct.stages[0].accesses)
        )
        # Using the opposite predicate also changes active addresses. It is a different operator.
        wrong = SOURCE.replace("torch.where(live, rows, 0)", "torch.where(live, 0, rows)")
        changed = extract_kernel_spec(read_tensor_function(wrong, "decode_request_rows"), inputs)
        self.assertNotIn("paged_kv", changed.tags)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_request_rows_skip_invalid_tail_and_return_original_buffer(self):
        gen = torch.Generator().manual_seed(98754)
        batch, hq, hk, d, vd = 3, 6, 2, 8, 5
        q = torch.randn(batch, hq, d, generator=gen)
        k = torch.randn(32, hk, d, generator=gen)
        v = torch.randn(32, hk, vd, generator=gen)
        table = torch.full((8, 6), 999999, dtype=torch.int32)
        req = torch.tensor([7, 3, 1])
        lengths = torch.tensor([3, 1, 0])
        table[7, :3] = torch.tensor([19, 5, 9])
        table[3, 0] = 13
        dest = torch.empty(batch, hq, vd)
        observed = decode_request_rows(q, dest, k, v, table, req, lengths)
        self.assertEqual(observed.data_ptr(), dest.data_ptr())
        expect = torch.zeros_like(dest)
        for b, size in enumerate(lengths.tolist()):
            if size:
                slots = table[req[b], :size].long()
                for h in range(hq):
                    weights = (q[b, h] @ k[slots, h // 3].T * d**-0.5).softmax(-1)
                    expect[b, h] = weights @ v[slots, h // 3]
        torch.testing.assert_close(observed, expect)

    def test_tail_pages_and_variable_length_score_and_byte_accounting(self):
        for size, lengths in [(3, [4, 2]), (7, [1, 10]), (1, [0, 2])]:
            spec = extract_kernel_spec(read_tensor_function(SOURCE, "paged_gqa"), page_inputs(size, lengths))
            detail = spec.tags["paged_kv"]
            self.assertEqual(detail["priced_score_pairs"], sum(lengths) * 4)
            self.assertEqual(detail["logical_kv_bytes"], sum(lengths) * 2 * (8 + 6) * 2)
            entries = sum((n + size - 1) // size for n in lengths)
            self.assertEqual(
                detail["page_tables"]["page_table"], {"page_tokens": size, "logical_page_entries": entries}
            )
            (stage,) = next(d for d in spec.candidate_dags if d.dag_id == detail["candidate"]).stages
            self.assertEqual(set(stage.primitive_ids), set(range(5)))
            self.assertEqual(
                {a.tensor_name for a in stage.accesses if a.is_indirect_gather}, {"k_pool", "v_pool"}
            )
        shape_only = extract_kernel_spec(read_tensor_function(SOURCE, "paged_gqa"), page_inputs(7))
        self.assertEqual(shape_only.tags["paged_kv"]["valid_tokens_range"], [0, 28])
        self.assertEqual(shape_only.tags["paged_kv"]["length_source"], "capacity_scenario")

    def test_grouped_head_projection_counts_physical_bf16_elements_once(self):
        inputs = page_inputs(7, [14, 14])
        inputs["q"]["shape"][1] = 12
        # All 4 logical pages exist once. With GQA the smaller KV pool already stores
        # Hkv heads; reapplying Hkv/Hq to its storage capacity would lose real bytes.
        inputs["k_pool"]["shape"][0] = inputs["v_pool"]["shape"][0] = 4
        spec = extract_kernel_spec(read_tensor_function(SOURCE, "paged_gqa"), inputs)
        dag = next(d for d in spec.candidate_dags if d.dag_id == "paged_online_attention")
        profile = HardwareProfile.load_json(
            str(Path(__file__).resolve().parents[2] / "profiles/c550_operator_profile.json")
        )
        report = PerfModelingPlatform(profile, max_candidates_per_dag=4).evaluate_kernel(
            replace(spec, candidate_dags=[dag])
        )
        (stage,) = report.optimal_strategy.stage_breakdowns
        self.assertGreaterEqual(stage.hbm_bytes + stage.l2_bytes, spec.tags["paged_kv"]["logical_kv_bytes"])

    def test_nonprefix_mask_keeps_ordinary_attention_semantics(self):
        for changed in [
            SOURCE.replace("torch.arange(capacity,", "torch.arange(2, capacity+2,"),
            SOURCE.replace("pos.view(1, 1, 1, capacity) <", "pos.view(1, 1, 1, capacity) >"),
        ]:
            spec = extract_kernel_spec(read_tensor_function(changed, "paged_gqa"), page_inputs(3, [3, 1]))
            self.assertNotIn("paged_kv", spec.tags)

    def test_index_copy_updates_only_the_indexed_rows_and_returns_aliases(self):
        inputs = {
            "k_cache": tensor([25, 2, 8]),
            "v_cache": tensor([25, 2, 6]),
            "slots": tensor([3], "int64"),
            "k": tensor([3, 2, 8]),
            "v": tensor([3, 2, 6]),
        }
        spec = extract_kernel_spec(read_tensor_function(SOURCE, "kv_cache_update"), inputs)
        dag = spec.candidate_dags[0]
        for op, width in zip(dag.stages, [8, 6]):
            (write,) = [a for a in op.accesses if a.access_mode == "write"]
            self.assertTrue(write.is_indirect_gather)
            self.assertEqual([dag.axis_map()[a].extent for a in write.indexed_axes], [3, 2, width])
            self.assertFalse(any(a.access_mode.startswith("atomic") for a in op.accesses))
        result = evaluate_source(
            SOURCE,
            inputs,
            fn_name="kv_cache_update",
            outputs=[inputs["k_cache"], inputs["v_cache"]],
            precision={"rtol": 0, "atol": 0},
        )
        self.assertEqual([o["aliases_input"] for o in result["outputs"]], ["k_cache", "v_cache"])
        self.assertEqual([o["producer_primitive"] for o in result["outputs"]], [0, 1])

    def test_index_assignment_preserves_strided_sources_and_integer_slot_width(self):
        for dtype in ("int32", "int64"):
            inputs = {
                "k_cache": tensor([79, 4, 16]),
                "v_cache": tensor([79, 4, 16]),
                "k": tensor([3, 4, 16]),
                "v": {**tensor([3, 4, 16]), "strides": [192, 16, 1]},
                "slots": tensor([3], dtype),
            }
            spec = extract_kernel_spec(read_tensor_function(SOURCE, "kv_cache_write"), inputs)
            self.assertEqual([p["op"] for p in spec.tags["primitive_contracts"]], ["indexed_assignment"] * 2)
            self.assertEqual(
                [o["aliases_input"] for o in spec.tags["output_contracts"]], ["k_cache", "v_cache"]
            )
            self.assertEqual(
                next(i["strides"] for i in spec.tags["input_contracts"] if i["name"] == "v"), [192, 16, 1]
            )

    def test_indexed_assignment_reads_broadcast_values_at_their_physical_strides(self):
        code = "def f(cache, slots, x):\n    cache[slots] = x\n    return cache"
        inputs = {"cache":tensor([11,3,7]),"slots":tensor([4],"int64"),"x":tensor([1,1,1,7])}
        spec = extract_kernel_spec(read_tensor_function(code),inputs)
        stage, = spec.candidate_dags[0].stages
        source = next(t for t in spec.tensors if t.name==stage.accesses[1].tensor_name)
        self.assertEqual(source.shape,(4,3,7))
        self.assertEqual(source.physical_strides,(0,0,1))
        with self.assertRaises(ValueError):
            extract_kernel_spec(read_tensor_function("def f(cache, slots, x):\n    return cache.index_copy_(0, slots, x)"),inputs)

    def test_indexed_writes_order_old_and_new_reads_through_views(self):
        code = """def f(cache, slots, x):
    first = torch.index_select(cache, 0, slots)
    cache.view(cache.shape).index_copy_(0, slots, x)
    second = torch.index_select(cache, 0, slots)
    return first, second
"""
        spec = extract_kernel_spec(
            read_tensor_function(code),
            {
                "cache": tensor([7, 2]),
                "slots": tensor([2], "int64"),
                "x": tensor([2, 2]),
            },
        )
        dag = spec.candidate_dags[0]
        edges = [(e.src_stage_id, e.dst_stage_id) for e in dag.edges if e.elements_per_point == 0]
        self.assertEqual(edges, [("st_0_gather", "st_1_index_copy"), ("st_1_index_copy", "st_2_gather")])
        for e in dag.edges:
            self.assertEqual(e.allowed_residences, (ResidencePolicy.MATERIALIZE_GLOBAL,))

    @unittest.skipUnless(torch is not None, "requires PyTorch")
    def test_physical_page_order_lengths_and_partial_updates_against_torch(self):
        rng = torch.Generator().manual_seed(37)
        for size, lengths in [(3, [4, 2]), (7, [0, 10])]:
            q = torch.randn(2, 4, 1, 8, generator=rng)
            k = torch.randn(5, size, 2, 8, generator=rng)
            v = torch.randn(5, size, 2, 6, generator=rng)
            table = torch.tensor([[3, 0], [4, 3]], dtype=torch.int32)
            result = paged_gqa(q, k, v, table, torch.tensor(lengths))
            expected = torch.zeros_like(result)
            for b, count in enumerate(lengths):
                physical = [(int(table[b, p // size]), p % size) for p in range(count)]
                if not physical:
                    continue
                for h in range(q.shape[1]):
                    keys = torch.stack([k[page, i, h // 2] for page, i in physical])
                    values = torch.stack([v[page, i, h // 2] for page, i in physical])
                    expected[b, h] = torch.softmax(q[b, h] @ keys.T / 8**0.5, dim=-1) @ values
            torch.testing.assert_close(result, expected)

        k = torch.zeros(12, 2, 8)
        v = torch.zeros(12, 2, 6)
        slots = torch.tensor([7, 0, 4])
        new_k, new_v = torch.randn(3, 2, 8, generator=rng), torch.randn(3, 2, 6, generator=rng)
        out_k, out_v = kv_cache_update(k, v, slots, new_k, new_v)
        for dest, out, updates in ((k, out_k, new_k), (v, out_v, new_v)):
            self.assertEqual(dest.data_ptr(), out.data_ptr())
            torch.testing.assert_close(dest[slots], updates)
            self.assertEqual(torch.count_nonzero(dest[[1, 2, 3, 5, 6, 8, 9, 10, 11]]).item(), 0)

    def test_short_stream_read_axis_extrapolates_linearly_while_clamping_grid(self):
        from perf_modeler.core.operand_chain import short_operand_service

        table = {
            "grid": [1, 5],
            "waves": [1, 4],
            "first_reads": [0, 8],
            "second_reads": [0, 4],
            "incremental_us": [
                [[[float(a + 2 * b) for b in (0, 4)] for a in (0, 8)] for _ in (1, 4)]
                for _ in (1, 5)
            ],
            "linked_incremental_us": [
                [[[float(2 * a + 2 * b) for b in (0, 4)] for a in (0, 8)] for _ in (1, 4)]
                for _ in (1, 5)
            ],
        }
        res = short_operand_service(table, grid=10, waves=2, first_reads=16, second_reads=8)
        self.assertFalse(res["inside_calibration_box"])
        self.assertAlmostEqual(res["incremental_us"], 16.0 + 16.0)
        self.assertAlmostEqual(res["paged_train_us"], 32.0 + 16.0)
        self.assertGreaterEqual(res["paged_train_us"], res["incremental_us"])

    def test_orthogonal_fold_service_scales_monotonically_with_panels_channels_and_waves(self):
        from perf_modeler.core.operand_chain import orthogonal_fold_service

        profile = HardwareProfile.load_json(
            str(Path(__file__).resolve().parents[2] / "profiles/c550_operator_profile.json")
        )
        fold_table = profile.compute.matrix_load_issue["orthogonal_fold"]
        one_panel_c1 = orthogonal_fold_service(fold_table, 24, 8, 1, [4], 1)
        two_panel_c1 = orthogonal_fold_service(fold_table, 24, 8, 1, [4, 4], 1)
        one_panel_c8 = orthogonal_fold_service(fold_table, 24, 8, 8, [4], 8)
        one_panel_w1_c8 = orthogonal_fold_service(fold_table, 24, 8, 1, [4], 8)
        self.assertAlmostEqual(two_panel_c1["panel_exchange_and_exp_us"], 2 * one_panel_c1["panel_exchange_and_exp_us"])
        self.assertGreater(one_panel_c8["panel_exchange_us"], one_panel_w1_c8["panel_exchange_us"])
        self.assertGreater(one_panel_c8["panel_exchange_and_exp_us"], one_panel_c1["panel_exchange_and_exp_us"])

    def test_paged_simt_registers_and_shared_memory_follow_lane_ownership(self):
        from perf_modeler.core.constraint_pruner import estimate_live_registers_per_thread, estimate_shared_mem_bytes
        from perf_modeler.schemas.kernel_schema import StrategyPoint
        from perf_modeler.schemas.types import (
            DType,
            MovementEngine,
            ReductionPolicy,
            ResidencePolicy,
            WaitPolicy,
        )

        profile = HardwareProfile.load_json(
            str(Path(__file__).resolve().parents[2] / "profiles/c550_operator_profile.json")
        )
        inputs = {
            "q": tensor([1, 12, 128]),
            "pool": tensor([51, 32, 3, 256]),
            "ids": tensor([1, 25], "int32"),
            "out": tensor([1, 12, 128]),
        }
        source = """def attention(q, pool, ids, out):
    packed = torch.index_select(pool, 0, ids[0].long()).reshape(-1, 3, 256)[:797]
    k, v = packed.split(128, dim=-1)
    ctx = F.scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0),
        k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0), enable_gqa=True)
    out[:1].copy_(ctx.squeeze(0).transpose(0, 1))
    return out"""
        spec = extract_kernel_spec(read_tensor_function(source), inputs)
        dag = next(d for d in spec.candidate_dags if d.dag_id == "paged_online_simt")
        ax_names = [ax.name for ax in dag.axes]
        def strat(waves):
            tiles = tuple((ax, 1 if ax in ax_names[:3] else (16 if ax == ax_names[3] else 797)) for ax in ax_names)
            return StrategyPoint(
                dag_id=dag.dag_id,
                tile_sizes=tiles,
                block_threads=waves * 64,
                edge_residences=tuple((e.edge_id, ResidencePolicy.REGISTER_RETAIN) for e in dag.edges),
                pipeline_stages=1,
                wait_policy=WaitPolicy.IMMEDIATE,
                movement_engine=MovementEngine.LSU_SCALAR_VEC,
                vector_width_bytes=16,
                mul_dtype=DType.BF16,
                acc_dtype=DType.FP32,
                reduction_policy=ReductionPolicy.WAVE_SHUFFLE,
            )

        self.assertLessEqual(estimate_live_registers_per_thread(spec, dag, strat(4), profile), 256)
        self.assertGreater(estimate_live_registers_per_thread(spec, dag, strat(2), profile), 256)
        self.assertEqual(estimate_shared_mem_bytes(spec, dag, strat(8), profile), 8 * (16 + 1) * 4)
