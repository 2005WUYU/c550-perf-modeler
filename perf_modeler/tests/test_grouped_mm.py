import unittest

from perf_modeler.operator_entry import evaluate_source

try:
    import torch
except ImportError:
    torch = None


def inputs(a, b, ends=None):
    data = {"a":{"shape":list(a),"dtype":"bf16"}, "b":{"shape":list(b),"dtype":"bf16"}}
    if ends is not None:
        data["ends"] = {"shape":[3],"dtype":"int32"}
        if ends:
            data["ends"]["values"] = list(ends)
    return data


class GroupedMMTests(unittest.TestCase):
    def test_dense_pytorch_and_aten_public_aliases_price_a_batched_gemm(self):
        for callee in ("F.grouped_mm(mat_a=a,mat_b=b)", "torch._grouped_mm(input=a, mat2=b)"):
            r = evaluate_source("def experts(a,b):\n    return "+callee, inputs((3,11,16),(3,16,24)),
                                outputs={"shape":[3,11,24],"dtype":"bf16"},
                                precision={"atol": 0.02, "dot_roundoff": {"reference": "exact_dot_to_bf16", "mode": "diagnostic"}})
            self.assertGreater(r["device_body_us"], 0)
            meta = r["primitive_contracts"][0]["grouped_mm"]
            self.assertEqual(meta["logical_mma_flops"], 2*3*11*16*24)
            self.assertEqual(meta["mode"], "batched")

    def test_ragged_source_can_feed_a_consumer_without_assuming_equal_groups(self):
        code = "def experts(a,b,ends):\n    return F.grouped_mm(a,b,offs=ends).relu()"
        for ends in ((), (3,3,10), (0,7,7)):
            sig = inputs((12,16),(3,16,24),ends)
            result = evaluate_source(code,sig,outputs={"shape":[12,24],"dtype":"bf16"},precision={})
            self.assertIsNone(result["device_body_us"])
            grouped, = result["grouped_work"]
            self.assertEqual(grouped["group_lengths"], [3,0,7] if ends==(3,3,10) else [0,7,0] if ends else None)
            self.assertEqual(grouped["logical_mma_flops"],2*16*24*ends[-1] if ends else None)
            if ends:
                ledger = grouped["resource_ledger"]
                active = sum(size > 0 for size in grouped["group_lengths"])
                self.assertEqual(ledger["cold_weight_bytes"], active * 16 * 24 * 2)
                self.assertEqual(ledger["useful_flops"], grouped["logical_mma_flops"])
                self.assertEqual(ledger["selected"]["padded_rows"],
                                 ledger["selected"]["padding_rows"] + ends[-1])
            else:
                self.assertNotIn("resource_ledger", grouped)

    @unittest.skipIf(torch is None,"requires native CPU PyTorch")
    def test_native_cpu_group_slices_include_empty_groups_and_unassigned_tail(self):
        rng = torch.Generator().manual_seed(83)
        cases = [((3,8,16),(3,16,24),None), ((11,16),(3,16,24),(2,2,9)),
                 ((3,8,16),(16,24),(0,8,24)), ((8,16),(16,24),(3,3,16))]
        for ash,bsh,ends in cases:
            a,b = (torch.randn(s,generator=rng).bfloat16() for s in (ash,bsh))
            arguments = {"offs":torch.tensor(ends,dtype=torch.int32)} if ends is not None else {}
            native = torch.nn.functional.grouped_mm(a,b,**arguments)
            spec = inputs(ash,bsh,ends)
            code = ("def f(a,b):\n return F.grouped_mm(a,b)" if ends is None else
                    "def f(a,b,ends):\n return torch._grouped_mm(a,b,ends)")
            report = evaluate_source(code,spec,outputs={"shape":list(native.shape),"dtype":"bf16"},precision={"atol":0.01})
            meta = report["primitive_contracts"][0]["grouped_mm"]
            widths = meta.get("group_lengths") or [0]*meta["groups"]
            start = 0
            for group,size in enumerate(widths):
                stop = start+size
                if meta["mode"] == "batched":
                    expected, part = a[group] @ b[group], native[group]
                elif meta["mode"] == "jagged_m":
                    expected, part = a[start:stop] @ b[group], native[start:stop]
                elif meta["mode"] == "jagged_n":
                    expected, part = a[group] @ b[:,start:stop], native[:,start:stop]
                else:
                    expected, part = a[:,start:stop] @ b[start:stop], native[group]
                torch.testing.assert_close(part, expected, rtol=0.02, atol=0.01)
                start = stop
