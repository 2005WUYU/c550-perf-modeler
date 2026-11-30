"""Regression cases for a shared row mask and disjoint writes into one backing store."""

import unittest

from perf_modeler.extractor import extract_kernel_spec
from perf_modeler.extractor.source_reader import read_tensor_function
from scripts.vllm_kv_contract import CODE


def tensor(shape, dtype="bf16", strides=None):
    fields = {"shape": shape, "dtype": dtype}
    if strides:
        fields["strides"] = strides
    return fields


class MaskedWriteTests(unittest.TestCase):
    def setUp(self):
        self.inputs = {
            "cache": tensor([11, 3, 5, 14], strides=[210, 14, 42, 1]),
            "slots": tensor([6], "int64"),
            "key": tensor([6, 3, 7]),
            "value": tensor([6, 3, 7]),
        }

    def candidate(self, source):
        spec = extract_kernel_spec(
            read_tensor_function(source, "write_slots"), self.inputs
        )
        return next(
            (
                dag
                for dag in spec.candidate_dags
                if dag.dag_id == "masked_indexed_writes"
            ),
            None,
        )

    def test_two_disjoint_fields_share_one_predicate(self):
        dag = self.candidate(CODE)
        self.assertIsNotNone(dag)
        self.assertEqual([axis.extent for axis in dag.axes], [6, 3, 7])
        self.assertEqual(
            sum(a.access_mode == "write" for a in dag.stages[0].accesses), 2
        )

    def test_overlapping_destinations_keep_program_order(self):
        self.assertIsNone(
            self.candidate(CODE.replace("v_cache[locations]", "k_cache[locations]"))
        )

    def test_distinct_predicates_are_not_folded_together(self):
        different = CODE.replace("value[live]", "value[slots > 0]")
        self.assertIsNone(self.candidate(different))

    def test_full_slot_vector_preserves_predicated_traffic_and_wave_tails(self):
        from perf_modeler.core.indexed_store_issue import wave_groups

        self.inputs["slots"]["sample_indices"] = [-1, -1, -1, -1, 0, 4]
        spec = extract_kernel_spec(read_tensor_function(CODE), self.inputs)
        runs = tuple(map(tuple, spec.tags["masked_write"]["live_row_ranges"]))
        self.assertEqual(runs, ((4, 6),))
        dag = next(d for d in spec.candidate_dags if d.dag_id == "masked_indexed_writes")
        index, *payloads = dag.stages[0].accesses
        self.assertEqual(index.elements_per_point, 1)
        self.assertEqual({a.elements_per_point for a in payloads}, {2/6})
        shape, tile = (6, 3, 7), (4, 2, 4)
        self.assertEqual(wave_groups(shape, tile, 4, 8), 8)
        self.assertEqual(wave_groups(shape, tile, 4, 8, runs), 4)
