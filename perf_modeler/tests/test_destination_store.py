import unittest

from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function


class MultipleDestinationStores(unittest.TestCase):
    def graph(self, program, aliases):
        inputs = {name: {"shape": [3, 5], "dtype": "fp32", "alias": identity}
                  for name, identity in zip(("x", "a", "b"), aliases)}
        source = "def f(x,a,b):\n    " + "\n    ".join(program)
        return {g.dag_id: g for g in extract_kernel_spec(read_tensor_function(source), inputs).candidate_dags}

    def test_forward_two_outputs_preserving_real_writes_and_copy_alternative(self):
        graphs = self.graph(["a.copy_(x*x)", "b.copy_(x+x)", "return a,b"], [0, 1, 2])
        direct = graphs["direct_destination_store"]
        writes = [a.tensor_name for s in direct.stages for a in s.accesses if a.access_mode == "write"]
        self.assertCountEqual(writes, ["a", "b"])
        self.assertFalse(any(s.comm_primitive == "d2d" for s in direct.stages))
        self.assertEqual(sum(s.comm_primitive == "d2d" for s in graphs["fused_kernel"].stages), 2)

    def test_real_copy_retained_next_to_fresh_producer(self):
        stages = self.graph(["a.copy_(x)", "b.copy_(x*x)", "return a,b"], [0, 1, 2])["direct_destination_store"].stages
        self.assertEqual(sum(s.comm_primitive == "d2d" for s in stages), 1)

    def test_shared_or_unknown_destinations_keep_materialization(self):
        program = ["a.copy_(x*x)", "b.copy_(x+x)", "return a,b"]
        for aliases in ([0, 1, 1], [0, 1, None]):
            with self.subTest(aliases=aliases):
                self.assertNotIn("direct_destination_store", self.graph(program, aliases))

    def test_output_read_prevents_early_overwrite(self):
        stages = self.graph(["v = x*x", "b.copy_(a+x)", "a.copy_(v)", "return a,b"],
                            [0, 1, 2])["direct_destination_store"].stages
        self.assertEqual(sum(s.comm_primitive == "d2d" for s in stages), 1)
        writes = [a.tensor_name for s in stages for a in s.accesses if a.access_mode == "write"]
        self.assertIn("b", writes)
        self.assertNotIn("a", writes)


if __name__ == "__main__":
    unittest.main()
