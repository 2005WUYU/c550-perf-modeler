"""Regressions for destination aliases, rank collectives and matched CUDA graph nodes."""

import sys
from pathlib import Path
import unittest

from perf_modeler.operator_entry import evaluate_source

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from vllm_fused_contracts import lower_fused, storage_overlap
from vllm_graph_mapping import geometry, match_decode_graphs
from vllm_replay_windows import launch_owners, transfer_markers


def tensor(shape, strides, offset=0, alias=0):
    return {"shape": shape, "stride": strides, "offset": offset, "alias": alias, "dtype": "torch.bfloat16"}


class WorkloadPrograms(unittest.TestCase):
    def test_unobserved_temporary_can_be_stored_directly(self):
        buffers = {k: {"shape": [11, 17], "dtype": "bf16"} for k in ("x", "y", "dst")}
        r = evaluate_source("def f(x,y,dst): return dst.copy_(x*y)", buffers, include_kernel_spec=True)
        graphs = {g["dag_id"]: g for g in r["kernel_spec"]["candidate_dags"]}
        store = graphs["direct_destination_store"]["stages"]
        self.assertEqual(len(store), 1)
        self.assertIn(("dst", "write"), [(a["tensor_name"], a["access_mode"]) for a in store[0]["accesses"]])
        self.assertEqual(graphs["unfused_eager"]["stages"][-1]["kind"], "dma_copy")

    def test_live_temporary_and_overlapping_destination_keep_copy(self):
        buffers = {k: {"shape": [7, 9], "dtype": "bf16"} for k in ("x", "dst")}
        for body in ("return dst.copy_(x*dst)", "v=x*x\n    return v,dst.copy_(v)"):
            r = evaluate_source("def f(x,dst):\n    " + body, buffers, include_kernel_spec=True)
            self.assertNotIn(
                "direct_destination_store", [g["dag_id"] for g in r["kernel_spec"]["candidate_dags"]]
            )

    def test_disjoint_views_of_reused_workspace(self):
        x = tensor([3, 16], [16, 1], 24)
        out = tensor([3, 8], [8, 1])
        self.assertFalse(storage_overlap(x, out))
        self.assertTrue(storage_overlap(x, {**out, "offset": 1}))

    def test_fill_writes_only_destination_and_following_read_depends_on_it(self):
        r = evaluate_source(
            "def f(x):\n    x.fill_(3)\n    return x+x",
            {"x": {"shape": [7, 3], "dtype": "int32"}},
            include_kernel_spec=True,
        )
        self.assertEqual(r["primitive_contracts"][1]["input_producers"], [0, 0])
        stage = r["kernel_spec"]["candidate_dags"][0]["stages"][0]
        self.assertTrue(any(a["access_mode"] == "write" for a in stage["accesses"]))
        self.assertFalse(any(a["access_mode"] == "read" for a in stage["accesses"]))

    def test_tensor_parallel_gather_last_dim(self):
        entry = {
            "schema": "vllm::all_gather(Tensor x, int dim, int world_size, str name) -> Tensor",
            "args": [tensor([3, 7], [7, 1]), -1, 2, "tp:0"],
            "outputs": tensor([3, 14], [14, 1], alias=1),
            "tp_ranks": [0, 1],
        }
        r = evaluate_source(**lower_fused(entry), include_kernel_spec=True)
        self.assertEqual(r["outputs"][0]["shape"], [3, 14])
        self.assertEqual(r["communication_groups"][0]["world_size"], 2)


def kernel(symbol, grid, cid, time):
    return dict(
        cat="kernel",
        ph="X",
        name=symbol,
        tid=0,
        ts=time,
        dur=1,
        args=dict(grid=[grid, 1, 1], block=[64, 1, 1], correlation=cid, stream=0, **{"shared memory": 0}),
    )


class GraphAttribution(unittest.TestCase):
    def test_disagreement_on_attributed_geometry_keeps_graph_native(self):
        launch = dict(
            cat="cuda_runtime",
            ph="X",
            name="mcGraphLaunch",
            pid=1,
            tid=1,
            ts=0,
            dur=1,
            args={"correlation": 31},
        )
        x = kernel("compiler", 4, 31, 1)
        y = kernel("rms", 2, 31, 2)
        data = [launch, x, y]
        calls = {"step/op": ("rms-contract", "norm", None)}
        template = [(geometry(kernel("compiler", 1, 2, 4)), None), (geometry(y), "step/op")]
        matched, aliases, counts = match_decode_graphs(data, [template], calls, launch_owners)
        self.assertEqual(counts["matched_complete_graphs"], 1)
        self.assertEqual(aliases[matched[id(y)]][0], "rms-contract")
        self.assertNotIn(id(x), matched)
        template[1] = (geometry(kernel("rms", 3, 1, 2)), "step/op")
        self.assertFalse(match_decode_graphs(data, [template], calls, launch_owners)[0])

    def test_changed_order_cannot_transfer_tag(self):
        a, b = kernel("same", 1, 1, 0), kernel("different", 1, 2, 1)
        self.assertFalse(transfer_markers([a, b], [dict(b, ts=0), dict(a, ts=1)], {1: "op"}))


if __name__ == "__main__":
    unittest.main()
