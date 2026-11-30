import unittest
from perf_modeler.core.matrix_wave_partition import wave_partition_work


class WavePartition(unittest.TestCase):
    def test_independent_batches_replicate_work_but_share_no_scratch(self):
        arguments = (37, 151, 187, 64, 64, 128, 2, 2, "within_cta_k")
        single = wave_partition_work(*arguments)
        batch = wave_partition_work(*arguments, batch_count=5)
        for metric in ("grid_ctas", "global_panel_bsm_requests", "mma_wave_instructions",
                       "operand_lds128_wave_instructions", "exchange_read_bytes", "cross_wave_fp32_adds"):
            self.assertEqual(batch[metric], single[metric] * 5, metric)
        for metric in ("shared_exchange_bytes_per_cta", "fp32_accumulator_registers_per_lane", "largest_mma_chain"):
            self.assertEqual(batch[metric], single[metric], metric)

    def test_equal_mma_distinct_operand_and_exchange_work(self):
        out, reduce = [wave_partition_work(64,64,128,64,64,128,2,2,p)
                       for p in ("output","within_cta_k")]
        self.assertEqual(out["mma_wave_instructions"], 128)
        self.assertEqual(reduce["mma_wave_instructions"], out["mma_wave_instructions"])
        self.assertEqual((out["operand_lds128_wave_instructions"],reduce["operand_lds128_wave_instructions"]), (64,32))
        self.assertEqual(reduce["exchange_read_bytes"], 64*64*4*4)
        self.assertEqual(reduce["cross_wave_fp32_adds"], 64*64*3)
        self.assertEqual(out["global_panel_bsm_requests"], reduce["global_panel_bsm_requests"])

    def test_panel_depth_trades_barriers_for_padded_fragment_work(self):
        def compare(k):
            return [wave_partition_work(181,2112,k,64,64,depth,2,2,"within_cta_k") for depth in (128,256)]
        full, wide = compare(2048)
        self.assertEqual(full["mma_wave_instructions"],wide["mma_wave_instructions"])
        self.assertEqual(full["operand_lds128_wave_instructions"],wide["operand_lds128_wave_instructions"])
        partial, padded = compare(1864)
        self.assertEqual(16*partial["mma_wave_instructions"],15*padded["mma_wave_instructions"])
        self.assertEqual(padded["shared_exchange_bytes_per_cta"],65536)
