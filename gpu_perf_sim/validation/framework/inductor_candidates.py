"""Query the installed MACA Inductor reduction heuristics offline.

The two placements in forecast.py have the same row reduction. Probe each
shape once, assuming an unsplit contiguous inner reduction. Actual Inductor
lowering may pick other axes, split the work, or skip either candidate family.
No fusion, dispatch, benchmark, or winner is inferred from these configurations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch


def _query(cases):
    from torch._inductor import config
    from torch._inductor.runtime.hints import ReductionHint
    from torch._inductor.runtime.runtime_utils import next_power_of_2
    from torch._inductor.runtime.triton_heuristics import (
        _persistent_reduction_configs, _reduction_configs, unique_configs,
    )

    if config.maca.disable_maca_triton_heuristics:
        raise ValueError("MACA Triton heuristics disabled")

    def blocks(configs):
        return [dict(c.kwargs, num_warps=c.num_warps) for c in unique_configs(configs)]

    rows = []
    for shape in dict.fromkeys(tuple(c["shape"]) for c in cases):
        if len(shape) != 2 or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError("Expected static positive [rows, width]")
        # Static size hints as in TritonKernel.codegen_kernel, before autotuning.
        hints = dict(zip(("x", "r0_"), map(next_power_of_2, shape)))
        inner = ReductionHint.INNER
        regular = _reduction_configs(size_hints=hints, inductor_meta={"reduction_hint": inner},
                                     triton_meta={})
        persistent = _persistent_reduction_configs(
            size_hints=hints, reduction_hint=inner, inductor_meta={}, triton_meta={})
        # Persistent configs omit the reduction block by construction.
        rows.append(dict(shape=shape, size_hints=hints, reduction=blocks(regular),
                         persistent=blocks(persistent)))
    return rows


def probe(path):
    data = path.read_bytes()
    forecast = json.loads(data)
    result = {"forecast_sha256": hashlib.sha256(data).hexdigest(), "status": "unsupported"}
    try:
        if any(os.getenv(k) != "" for k in ("CUDA_VISIBLE_DEVICES", "MACA_VISIBLE_DEVICES")):
            raise ValueError("Hide CUDA and MACA devices before importing torch")
        import torch
        from torch._utils_internal import USE_MACA

        result.update(torch=str(torch.__version__), maca=getattr(torch.version, "maca", None))
        if not USE_MACA or not result["maca"] or result["torch"] != forecast["torch"]:
            raise ValueError("Requires the MACA torch build recorded in the forecast")
        if torch.cuda.is_initialized():
            raise RuntimeError("Device already initialized")
        with patch.object(torch.cuda, "_lazy_init", side_effect=RuntimeError("Device init refused")):
            rows = _query(forecast["cases"])
        if torch.cuda.is_initialized():
            raise RuntimeError("Unexpected device initialization")
    except (ImportError, AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        return dict(result, reason=str(exc))
    return dict(result, status="candidates_only", device_initialized=False, cases=rows,
                assumptions="static unsplit INNER, power-of-two hints, default metadata, no max autotune",
                scope="No fusion decision, measured launch, eager dispatch or tuning winner inferred")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forecast", type=Path, nargs="?", default=Path(__file__).with_name("forecast.json"))
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["MACA_VISIBLE_DEVICES"] = ""
    print(json.dumps(probe(parser.parse_args().forecast), indent=2))
