"""scripts/vllm_host_transfer.py 的本地契约测试：跨域 copy 的端点内存类型、步幅分类与 host kind 提取。"""

import unittest

from perf_modeler.schemas.types import DType, StorageSpace
from scripts.vllm_host_transfer import observed_host_kind, transfer_spec


def _row_major_strides(shape):
    out = [1] * len(shape)
    acc = 1
    for idx in range(len(shape) - 1, -1, -1):
        out[idx] = acc
        acc *= max(1, int(shape[idx]))
    return out


def _tensor(device, shape, dtype="int32", stride=None):
    return {
        "device": device,
        "shape": list(shape),
        "dtype": dtype,
        "stride": list(stride if stride is not None else _row_major_strides(shape)),
    }


def _copy_raw(src, dst):
    """aten::copy_ 记录：args = (self=dst, src)，outputs = dst。"""
    return {
        "schema": "aten::copy_(Tensor self, Tensor src, bool non_blocking=False)",
        "args": [dst, src],
        "outputs": dst,
    }


def _stage(spec):
    return spec.candidate_dags[0].stages[0]


class EndpointMemoryKindTests(unittest.TestCase):
    """int32 载荷下 H2D/D2H 的方向、payload 与 TensorContract 存储类型。"""

    def test_int32_h2d_pinned_and_pageable(self):
        raw = _copy_raw(_tensor("cpu:0", (4, 16)), _tensor("cuda:0", (4, 16)))
        spec = transfer_spec(raw, "pinned")
        self.assertEqual(spec.config_id, "h2d")
        src, dst = spec.tensor_map()["src"], spec.tensor_map()["dst"]
        self.assertEqual(src.storage, StorageSpace.HOST_PINNED)
        self.assertEqual(dst.storage, StorageSpace.HBM_DEFAULT)
        self.assertEqual((src.dtype, dst.dtype), (DType.INT32, DType.INT32))
        stage = _stage(spec)
        self.assertEqual(stage.comm_primitive, "h2d")
        self.assertEqual(stage.comm_Payload_bytes, 4 * 16 * 4)

        pageable = transfer_spec(raw, "pageable")
        self.assertEqual(pageable.tensor_map()["src"].storage, StorageSpace.HOST_PAGEABLE)
        self.assertEqual(_stage(pageable).comm_primitive, "h2d_pageable")
        self.assertEqual(_stage(pageable).comm_Payload_bytes, 4 * 16 * 4)

    def test_int32_d2h_pinned_and_pageable(self):
        raw = _copy_raw(_tensor("cuda:0", (4, 16)), _tensor("cpu", (4, 16)))
        spec = transfer_spec(raw, "pinned")
        self.assertEqual(spec.config_id, "d2h")
        src, dst = spec.tensor_map()["src"], spec.tensor_map()["dst"]
        self.assertEqual(src.storage, StorageSpace.HBM_DEFAULT)
        self.assertEqual(dst.storage, StorageSpace.HOST_PINNED)
        stage = _stage(spec)
        self.assertEqual(stage.comm_primitive, "d2h")
        self.assertEqual(stage.comm_Payload_bytes, 4 * 16 * 4)

        pageable = transfer_spec(raw, "pageable")
        self.assertEqual(pageable.tensor_map()["dst"].storage, StorageSpace.HOST_PAGEABLE)
        self.assertEqual(_stage(pageable).comm_primitive, "d2h_pageable")


class StrideClassificationTests(unittest.TestCase):
    """extent-1 维度的任意步幅可忽略；真实行间隙与零步幅广播必须拒绝。"""

    def test_extent_one_stride_is_ignored(self):
        src = _tensor("cpu", (2, 1, 8), stride=(8, 999, 1))
        dst = _tensor("cuda", (2, 1, 8), stride=(8, 3, 1))
        spec = transfer_spec(_copy_raw(src, dst), "pinned")
        stage = _stage(spec)
        self.assertEqual(stage.comm_Payload_bytes, 2 * 1 * 8 * 4)
        self.assertEqual(spec.tensor_map()["src"].storage, StorageSpace.HOST_PINNED)

    def test_padded_rows_are_rejected(self):
        src = _tensor("cpu", (4, 4), stride=(8, 1))
        dst = _tensor("cuda", (4, 4))
        with self.assertRaises(NotImplementedError):
            transfer_spec(_copy_raw(src, dst), "pinned")

    def test_zero_stride_broadcast_is_rejected(self):
        src = _tensor("cpu", (3, 4), stride=(0, 1))
        dst = _tensor("cuda", (3, 4))
        with self.assertRaises(NotImplementedError):
            transfer_spec(_copy_raw(src, dst), "pageable")


class HostKindInferenceTests(unittest.TestCase):
    """缺 host memory kind 不猜测；observed_host_kind 仅凭事件名提取，混合两种时拒绝。"""

    def test_missing_host_kind_is_not_guessed(self):
        raw = _copy_raw(_tensor("cpu", (4, 16)), _tensor("cuda", (4, 16)))
        for missing in (None, ""):
            with self.assertRaises(ValueError):
                transfer_spec(raw, missing)

    def test_observed_host_kind_reads_names_only(self):
        self.assertEqual(
            observed_host_kind([{"name": "Memcpy HtoD (Pinned -> Device)", "dur": 12.0}]),
            "pinned",
        )
        self.assertEqual(
            observed_host_kind([{"name": "Memcpy DtoH (Device -> Pinned)"}]),
            "pinned",
        )
        self.assertEqual(
            observed_host_kind([{"name": "Memcpy HtoD (Pageable -> Device)"}]),
            "pageable",
        )

    def test_mixed_or_absent_kinds_are_rejected(self):
        mixed = [
            {"name": "Memcpy HtoD (Pinned -> Device)"},
            {"name": "Memcpy HtoD (Pageable -> Device)"},
        ]
        self.assertIsNone(observed_host_kind(mixed))
        unrelated = [{"name": "void at::native::vectorized_elementwise_kernel"}]
        self.assertIsNone(observed_host_kind(unrelated))


if __name__ == "__main__":
    unittest.main()
