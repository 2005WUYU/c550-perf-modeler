import math
import unittest

from perf_modeler.core.linear_pointwise import access_instructions, linear_operands
from perf_modeler.core.strategy_generator import generate_candidate_strategies
from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from perf_modeler.operator_entry import evaluate_source


def tensor(shape):
    return {"shape": shape, "dtype": "fp32"}


def reference_accesses(rows, cols, vector, wave, mode, tile_r, tile_c, pitch=None):
    stride = cols if pitch is None else pitch
    if mode == "linear":
        tiles = [[(i, min(vector,rows*cols-i)) for i in range(0, rows*cols, vector)]]
    elif mode == "row":
        tiles = [[(r*stride+c,min(vector,cols-c)) for r in range(rows) for c in range(0,cols,vector)]]
    else:
        tiles = [[(r*stride+c,max(0,min(vector,cols-c,c0+tile_c-c)))
                  for r in range(r0,min(r0+tile_r,rows)) for c in range(c0,c0+tile_c,vector)]
                 for r0 in range(0,rows,tile_r) for c0 in range(0,cols,tile_c)]
    full = scalar = active = words = 0
    for tile in tiles:
        for start in range(0,len(tile),wave):
            group=tile[start:start+wave]
            valid=[count==vector and index%vector==0 for index,count in group]
            full+=any(valid)
            scalar+=max((count for (_,count),packed in zip(group,valid) if not packed),default=0)
            active+=any(count for _,count in group)
            words+=sum(valid)*vector
    return full, scalar, active, words


class LinearPointwiseTests(unittest.TestCase):
    def test_operand_pitches_change_pack_alignment_at_each_logical_row(self):
        for pitch in (37, 39, 48):
            for mode in ("row", "tile"):
                params = (19, 37, 4, 32, mode, 3, 13)
                self.assertEqual(access_instructions(*params, row_stride=pitch),
                                 reference_accesses(*params, pitch=pitch))
        fn = read_tensor_function("def f(x,y):\n    return (x+y).relu()")
        sig = {"x":dict(tensor([19,37]), strides=[48,1]), "y":dict(tensor([19,37]), strides=[39,1])}
        spec = extract_kernel_spec(fn, sig)
        self.assertFalse(any(linear_operands(spec,dag) for dag in spec.candidate_dags))
        r = evaluate_source("def f(x,y):\n    return (x+y).relu()", sig)
        issue = r["selected"]["stages"][0]["pointwise_memory_issue"]
        self.assertEqual(issue["operand_row_pitches"], {"x":48,"y":39,"out":37})

    def test_count_by_waves_matches_direct_lane_enumeration(self):
        for rows,cols in [(5,17),(129,71),(11,256),(13,517),(193,3)]:
            for v in (1,2,4):
                for mode in ("linear","row","tile"):
                    actual=access_instructions(rows,cols,v,32,mode,7,67)
                    self.assertEqual(actual,reference_accesses(rows,cols,v,32,mode,7,67),
                                     (rows, cols, v, mode))

    def test_contiguous_dense_and_scalar_have_one_tail_in_the_whole_domain(self):
        code="def f(x,z,t):\n    return (x-z)*t"
        sig={"x":tensor([213,291]),"z":tensor([213,291]),"t":tensor([])}
        report=evaluate_source(code,sig)
        point=report["selected"]["strategy"]
        issue=report["selected"]["stages"][0]["pointwise_memory_issue"]
        self.assertTrue(point["linear_vector_elements"])
        self.assertEqual(issue["full_pack_lowering"], "compile_time_unrolled")
        v=point["linear_vector_elements"]
        packs,tail=divmod(213*291,v)
        groups=math.ceil(packs/64)+tail
        uniform = math.ceil((packs+bool(tail))/64)
        self.assertEqual(issue["wave_load_requests"],2*groups)
        self.assertEqual(issue["uniform_read_wave_uses"],uniform)
        self.assertEqual(issue["source_wave_loads_including_uniform_uses"],2*groups+uniform)
        self.assertEqual(issue["wave_store_requests"],groups)
        self.assertIsNone(report["eager_reference"]["stages"][0]["pointwise_memory_issue"])

    def test_row_and_channel_broadcast_transpose_slice_and_multiple_outputs(self):
        expressions=[
            ("(x*y).abs()",[23,17],[1,17]),
            ("(x*y).abs()",[23,17],[23,1]),
            ("(x.T*y).abs()",[17,23],[23,17]),
            ("(x[:,::2]*y).abs()",[23,34],[23,17]),
            ("(x+y,x-y)",[23,17],[23,17]),
        ]
        for expression,x,y in expressions:
            fn=read_tensor_function("def f(x,y):\n    return "+expression)
            spec=extract_kernel_spec(fn, {"x":tensor(x),"y":tensor(y)})
            self.assertFalse(any(linear_operands(spec,dag) for dag in spec.candidate_dags), expression)
            self.assertFalse(any(p.linear_vector_elements for p in generate_candidate_strategies(spec)), expression)

    def test_preserves_cartesian_and_row_restarting_candidates(self):
        fn=read_tensor_function("def f(x,y):\n    return (x-y).abs()")
        spec=extract_kernel_spec(fn,{"x":tensor([31,47]),"y":tensor([31,47])})
        pts=generate_candidate_strategies(spec)
        self.assertTrue(any(p.axis_vector_elements for p in pts))
        self.assertTrue(any(p.row_vector_elements for p in pts))
        self.assertTrue(any(p.linear_vector_elements for p in pts))

    def test_cast_with_storage_offset_obeys_each_operand_alignment(self):
        fn = read_tensor_function("def f(x,y):\n    return x.float() + y")
        for offset, can_pack_four in [(0, True), (2, False), (8, True)]:
            inputs = {"x": {"shape": [89, 73], "dtype": "bf16", "storage_offset_bytes": offset},
                      "y": tensor([89, 73])}
            spec = extract_kernel_spec(fn, inputs)
            widths = {point.linear_vector_elements for point in generate_candidate_strategies(spec)}
            self.assertIn(1, widths)
            self.assertEqual(4 in widths, can_pack_four)
