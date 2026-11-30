"""The mathematical SDPA boundary, including broadcast masks and ragged causal rectangles."""
import math
import unittest

from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import evaluate_source

try:
    import torch
    from torch.nn import functional as F
except ImportError:
    torch = None


def contract(q_len=5, kv_len=9, mask=None, dtype="bf16"):
    inputs = {k: {"shape": [1, h, length, width], "dtype": dtype}
              for k, h, length, width in (("q", 4, q_len, 8), ("k", 2, kv_len, 8), ("v", 2, kv_len, 12))}
    if mask:
        inputs["mask"] = {"shape": [q_len, kv_len], "dtype": mask}
    return inputs


def source(options, inputs):
    return ("def attention(" + ", ".join(inputs) + "):\n"
            "    return F.scaled_dot_product_attention(query=q, key=k, value=v, " + options + ")")


class SDPAModelTest(unittest.TestCase):
    def test_online_mma_counts_padded_scores_and_separate_value_stripes(self):
        from perf_modeler.core.attention_work import attention_work, online_attention_detail

        for causal, expected_qk, expected_pv in ((False, 48, 24), (True, 24, 12)):
            inputs = {k: {"shape": shape, "dtype": "bf16"} for k, shape in (
                ("q", [2, 5, 8]), ("k", [2, 9, 8]), ("v", [2, 9, 7]))}
            spec = extract_kernel_spec(read_tensor_function(source(f"is_causal={causal}", inputs)), inputs)
            dag = next(dag for dag in spec.candidate_dags if dag.dag_id == "sdpa_online")
            stage, = dag.stages
            _, query, value, seq = stage.active_axes
            detail = online_attention_detail(spec, stage, dag.axis_map())
            work = attention_work(detail, stage.active_axes, {query: 4, value: 4, seq: 4}, (4, 4, 4))
            # Two heads, two V stripes, two depth fragments per QK. PV needs
            # one fragment per visited panel. The diagonal visits 1+2 panels.
            self.assertEqual(work["qk_fragments"], expected_qk)
            self.assertEqual(work["pv_fragments"], expected_pv)

    def test_mask_accesses_and_edges_on_both_strategies(self):
        inputs = contract(mask="bool")
        spec = extract_kernel_spec(read_tensor_function(source("attn_mask=mask, enable_gqa=True", inputs)), inputs)
        self.assertEqual(spec.tags["primitive_contracts"][0]["sdpa"]["mask_kind"], "bool_true_keeps")
        for dag in spec.candidate_dags:
            mask_reads = [a for st in dag.stages for a in st.accesses if a.tensor_name == "mask"]
            self.assertEqual(len(mask_reads), 1)
            axes = dag.axis_map()
            self.assertEqual([axes[a].extent for a in mask_reads[0].indexed_axes], [5, 9])
        explicit = next(dag for dag in spec.candidate_dags if dag.dag_id == "sdpa_materialized")
        self.assertEqual([e.elem_dtype.value for e in explicit.edges], ["fp32", "fp32"])

    def test_both_causal_rectangles_and_distinct_value_width(self):
        for length, keys in ((3, 7), (7, 3)):
            inputs = contract(length, keys)
            report = evaluate_source(source("is_causal=True, enable_gqa=True, scale=0", inputs), inputs,
                                     outputs={"shape": [1, 4, length, 12], "dtype": "bf16"},
                                     precision={"rtol": 0.02, "atol": 0.01})
            semantics = report["primitive_contracts"][0]["sdpa"]
            self.assertEqual(semantics["valid_score_pairs_per_head"], sum(min(i + 1, keys) for i in range(length)))
            self.assertEqual(semantics["scale"], 0)
            self.assertEqual(semantics["kv_head_group_sizes"], [2, 2])
            self.assertEqual(set(report["candidate_graphs"]), {"sdpa_online", "sdpa_materialized"})

    def test_disabled_grouping_uses_normal_broadcast_rules(self):
        inputs = contract()
        run = lambda: extract_kernel_spec(read_tensor_function(source("enable_gqa=False", inputs)), inputs)
        with self.assertRaisesRegex(ValueError, "broadcast"):
            run()
        inputs["k"]["shape"][1] = inputs["v"]["shape"][1] = 1
        spec = run()
        self.assertEqual(spec.tags["output_contracts"][0]["shape"], [1, 4, 5, 12])

    @unittest.skipIf(torch is None, "requires CPU PyTorch")
    def test_replay_contracts_match_cpu_pytorch(self):
        generator = torch.Generator().manual_seed(19)
        for q_len, kv_len in ((3, 9), (9, 3)):
            for mask_dtype, causal, scale in ((None, False, None), (None, True, -0.75),
                                              ("bool", False, 0.0), ("fp32", False, 1.5)):
                inputs = contract(q_len, kv_len, mask_dtype)
                q, k, v = (torch.randn(inputs[n]["shape"], generator=generator, dtype=torch.bfloat16)
                           for n in ("q", "k", "v"))
                mask = None
                if mask_dtype == "bool":
                    mask = torch.rand(q_len, kv_len, generator=generator) > 0.4
                    mask[0] = False
                if mask_dtype == "fp32":
                    mask = torch.randn(q_len, kv_len, generator=generator)
                    mask[0] = -math.inf
                opts = (f"scale={scale}, is_causal={causal}, enable_gqa=True"
                        + (", attn_mask=mask" if mask is not None else ""))
                spec = extract_kernel_spec(read_tensor_function(source(opts, inputs)), inputs)
                semantics = spec.tags["primitive_contracts"][0]["sdpa"]
                kg, vg = semantics["kv_head_group_sizes"]
                scores = q.float() @ k.float().repeat_interleave(kg, -3).transpose(-1, -2)
                scores *= semantics["scale"]
                if semantics["mask_kind"] == "causal_upper_left":
                    scores.masked_fill_(~torch.ones(q_len, kv_len, dtype=torch.bool).tril(), -math.inf)
                elif semantics["mask_kind"] == "bool_true_keeps":
                    scores.masked_fill_(~mask, -math.inf)
                elif semantics["mask_kind"] == "additive":
                    scores += mask
                probs = scores.softmax(-1)
                if semantics["all_masked_row"] == "zero":
                    probs = probs.masked_fill(scores.isneginf().all(-1, keepdim=True), 0)
                candidate = (probs @ v.float().repeat_interleave(vg, -3)).to(q.dtype)
                expected = F.scaled_dot_product_attention(q, k, v, mask, is_causal=causal,
                                                          enable_gqa=True, scale=scale)
                torch.testing.assert_close(candidate, expected, rtol=0.01, atol=0.004)
