import math
import unittest

from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import evaluate_source

try:
    import torch
except ImportError:
    torch = None


def reference_key(value, index, largest):
    nan = isinstance(value, float) and math.isnan(value)
    key = 0 if nan else value
    return (not nan, -key, index) if largest else (nan, key, index)


def run_pair_rank(row, k, largest):
    keys = [reference_key(value, i, largest) for i, value in enumerate(row)]
    ranked = [None] * k
    for index, key in enumerate(keys):
        rank = sum(other < key for other in keys)
        if rank < k:
            ranked[rank] = index
    return ranked


def run_network(row, k, largest, stages):
    count = 1 << (len(row) - 1).bit_length()
    keys = [(0, *reference_key(value, i, largest)) for i, value in enumerate(row)]
    keys.extend((1, False, 0, i) for i in range(len(row), count))
    for stage in stages:
        _, level, shift = stage.stage_id.split("_")
        for start in range(count):
            end = start ^ (1 << int(shift))
            if end <= start:
                continue
            ascending = start & (1 << int(level)) == 0
            if ascending == (keys[end] < keys[start]):
                keys[start], keys[end] = keys[end], keys[start]
    return [key[-1] for key in keys[:k]]


class TopKTests(unittest.TestCase):
    def test_keyword_method_axis_and_full_index_dtype(self):
        source = "def select(x):\n    return torch.topk(input=x, k=3, dim=-2, largest=False, sorted=False)"
        ins = {"x": {"shape": [2, 9, 5], "dtype": "bf16", "strides": [45, 1, 9]}}
        outs = [{"shape": [2, 3, 5], "dtype": dtype} for dtype in ("bf16", "int64")]
        report = evaluate_source(source, ins, outputs=outs, precision={"rtol": 0, "atol": 0})
        self.assertEqual({o["dtype"] for o in report["outputs"]}, {"int64", "bf16"})
        attrs = report["primitive_contracts"][0]["topk"]
        self.assertEqual((attrs["dim"], attrs["largest"], attrs["sorted"]), (1, False, False))
        self.assertEqual(set(report["candidate_graphs"]), {"topk_global_bitonic", "topk_shared_bitonic", "topk_pairwise_rank"})
        code = "def select(x):\n    v, i = x.topk(3)\n    return v + i"
        spec = extract_kernel_spec(read_tensor_function(code), ins)
        self.assertEqual([e.elem_dtype.value for e in spec.candidate_dags[0].edges], ["bf16", "int64"])
        fused, = [d for d in spec.candidate_dags if d.dag_id == "fused_kernel"]
        self.assertEqual(len({e.edge_id for e in fused.edges}), 2)
        indices = "def select(x):\n    return torch.topk(x, 1).indices"
        spec = extract_kernel_spec(read_tensor_function(indices), ins)
        self.assertEqual(spec.tags["output_contracts"][0]["dtype"], "int64")
        writes = [a.tensor_name for a in spec.candidate_dags[0].stages[0].accesses if a.access_mode == "write"]
        self.assertEqual(writes, ["out"])
        viewed = extract_kernel_spec(read_tensor_function("def select(x):\n    return x.topk(2).indices.T"), ins)
        self.assertEqual([a.tensor_name for a in viewed.candidate_dags[0].stages[0].accesses if a.access_mode == "write"], ["out"])

    def test_serial_wave_jobs_are_reported_for_each_selection_geometry(self):
        r = evaluate_source("def f(x):\n    return x.topk(5, dim=1)",
                            {"x": {"shape": [3, 31, 7], "dtype": "fp32"}})
        st = r["selected"]["stages"][0]
        wave = st["wave_reduction"]
        self.assertEqual(wave["wave_jobs"], 3 * 31 * 7)
        warps = r["selected"]["strategy"]["block_threads"] // wave["wave_size"]
        self.assertEqual(wave["serial_job_batches_per_full_cta"], math.ceil(wave["jobs_per_full_cta"] / warps))

    def test_empty_and_scalar_are_distinct(self):
        for shape, k, dim, expected in (([4, 0], 0, 1, [4, 0]), ([0, 5], 2, 1, [0, 2]), ([], 0, 0, [])):
            src = f"def select(x):\n    return x.topk({k}, {dim})"
            outputs = [{"shape": expected, "dtype": dt} for dt in ("fp32", "int64")]
            r = evaluate_source(src, {"x": {"shape": shape, "dtype": "fp32"}}, outputs=outputs, precision={})
            self.assertEqual(r["device_body_us"] == 0, bool(shape))

    @unittest.skipIf(torch is None, "requires CPU PyTorch")
    def test_both_implementations_against_torch_with_ties_and_nans(self):
        for dtype in (torch.bfloat16, torch.float32, torch.int64):
            floating = dtype.is_floating_point
            numbers = [3, 0, 3, -1, -0., 4, -8, 3, 7] + ([float("nan"), float("inf")] if floating else [])
            x = torch.tensor([numbers, numbers[::-1]], dtype=dtype).T
            for largest, sorted_output in ((True, True), (False, True), (True, False)):
                for k in (1, 5, len(numbers)):
                    src = f"def select(x):\n    return x.topk({k}, 0, {largest}, {sorted_output})"
                    spec = extract_kernel_spec(read_tensor_function(src), {"x": x})
                    network = next(d for d in spec.candidate_dags if d.dag_id == "topk_global_bitonic")
                    attrs = spec.tags["primitive_contracts"][0]["topk"]
                    val, idx = torch.topk(x, k, 0, largest=largest, sorted=sorted_output)
                    torch.testing.assert_close(val, x.gather(0, idx), equal_nan=True)
                    for column, row in enumerate(x.T):
                        paired = run_pair_rank(row.tolist(), k, attrs["largest"])
                        bitonic = run_network(row.tolist(), k, attrs["largest"], network.stages)
                        self.assertEqual(paired, bitonic)
                        actual = row[paired]
                        expected = val[:, column]
                        if not sorted_output:
                            expected = expected.sort(descending=largest).values
                        torch.testing.assert_close(actual, expected, equal_nan=True)
