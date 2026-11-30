"""Translate a captured contiguous copy with known endpoint domains into a DMA KernelSpec."""

from math import prod

from perf_modeler.extractor.pytorch_extractor import parse_dtype
from perf_modeler.schemas.kernel_schema import AlgorithmicDAG, KernelSpec, StageNode, TensorContract
from perf_modeler.schemas.types import Difficulty, Domain, ExecutionMode, StageKind, StorageSpace


def transfer_spec(raw, host_memory):
    op = raw["schema"].split("(")[0]
    if op not in {"aten::copy_", "aten::to.device", "aten::to.dtype_layout"}:
        return None
    dest = raw["outputs"]
    src = raw["args"][1 if op == "aten::copy_" else 0]
    devices = [v["device"].split(":")[0] for v in (src, dest)]
    if set(devices) != {"cpu", "cuda"}:
        return None
    if host_memory not in {"pageable", "pinned"}:
        raise ValueError("Host memory kind is required to price this DMA path")
    host = StorageSpace.HOST_PINNED if host_memory == "pinned" else StorageSpace.HOST_PAGEABLE
    tensors = [
        TensorContract(
            name,
            tuple(t["shape"]),
            parse_dtype(t["dtype"]),
            role,
            host if device == "cpu" else StorageSpace.HBM_DEFAULT,
            physical_strides=tuple(t["stride"]),
        )
        for name, t, role, device in zip(("src", "dst"), (src, dest), ("input", "output"), devices)
    ]
    a, b = tensors
    if (
        a.shape != b.shape
        or a.dtype != b.dtype
        or not all(t.is_physically_dense() for t in tensors)
        or a.physical_axis_order() != b.physical_axis_order()
    ):
        raise NotImplementedError("copy needs a layout transformation, conversion, or broadcasting")
    direction = "h2d" if devices[0] == "cpu" else "d2h"
    primitive = direction + ("_pageable" if host_memory == "pageable" else "")
    stage = StageNode(
        "copy",
        primitive,
        StageKind.DMA_COPY,
        (),
        comm_primitive=primitive,
        comm_Payload_bytes=int(prod(a.shape) * a.dtype.bytes_exact),
    )
    dag = AlgorithmicDAG("contiguous_dma", "连续 DMA", "以设备记录的传输活动计时", [], [stage])
    return KernelSpec(
        "contiguous_dma",
        op,
        Domain.LLM_INFERENCE,
        Difficulty.SIMPLE,
        direction,
        "同流单次跨域复制",
        tensors,
        [dag],
        execution_mode=ExecutionMode.STREAM_AMORTIZED,
    )


def observed_host_kind(native_kernels):
    """Recover categorical endpoint metadata only. Never consult device timing for path selection."""
    kinds = set()
    for event in native_kernels:
        name = event["name"]
        if "Pinned -> Device" in name or "Device -> Pinned" in name:
            kinds.add("pinned")
        if "Pageable -> Device" in name or "Device -> Pageable" in name:
            kinds.add("pageable")
    return kinds.pop() if len(kinds) == 1 else None


def forecast_transfer(spec, profile):
    """Report the modeled device activity for an existing cross-domain DMA specification."""
    from dataclasses import asdict
    from perf_modeler.core.engine import PerfModelingPlatform
    from perf_modeler.operator_entry import _kernel_body

    report = PerfModelingPlatform(profile).evaluate_kernel(spec)
    best = report.optimal_strategy
    dag = spec.candidate_dags[0]
    cost, scope = _kernel_body(dag, best, profile)
    return {
        "kernel_spec": spec.to_dict(),
        "device_body_us": cost,
        "body_scope": scope,
        "selected": {
            "dag": dag.dag_id,
            "strategy": asdict(best.strategy),
            "stages": [asdict(s) for s in best.stage_breakdowns],
        },
        "precision_evidence": "bitwise identity for layout-preserving equal-dtype copy",
        "submission": spec.tags.get("dma_submission", "direct device activity"),
    }
