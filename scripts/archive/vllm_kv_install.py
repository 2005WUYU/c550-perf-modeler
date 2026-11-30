"""Install the source-selected packed KV scatter in the MetaX flash-attention backend."""

import atexit
from collections import Counter
from functools import lru_cache
import gzip
import json
import os
from pathlib import Path

from vllm_plan_cache import ScheduleCache
from vllm_kv_contract import CODE
from vllm_kv_probe import Layout, build, load_launch, signature


def key_for(inputs):
    return tuple(
        (
            tuple(inputs[k]["shape"]),
            tuple(inputs[k]["strides"]),
            inputs[k]["offset_elements"] % (16 if k == "slots" else 64),
        )
        for k in ("cache", "slots", "key", "value")
    )


def export(plans, target):
    with gzip.open(plans, "rt") as stream:
        data = json.load(stream)
    layouts = [
        {"inputs": r["contract"]["inputs"], "signature": signature(r)}
        for r in data["layouts"].values()
    ]
    target.write_text(json.dumps(layouts, separators=(",", ":")))


def install(worker):
    import torch
    from vllm_metax.v1.attention.backends import fa_utils, flash_attn
    from perf_modeler.operator_entry import evaluate_source
    from perf_modeler.schemas.profile_schema import HardwareProfile

    root = Path(os.environ["VLLM_RMS_LIBDIR"])
    profile = HardwareProfile.load_json(
        str(root / "profiles/c550_operator_profile.json")
    )
    model_sources = [
        root / f
        for f in (
            "vllm_plan_cache.py",
            "vllm_kv_contract.py",
            "vllm_kv_install.py",
            "vllm_kv_probe.py",
            "vllm_slot_write.cu",
        )
    ]
    cache = ScheduleCache(root, "packed-kv", model_sources, worker.rank)
    plans = json.loads((root / "kv_deploy.json").read_text())
    table = {
        key_for(r["inputs"]): tuple(r["signature"])
        for r in plans
        if r["signature"] is not None
    }
    signatures = list(dict.fromkeys(table.values()))
    binary = load_launch(root / "kv.so")
    handles = {sig: (binary, i) for i, sig in enumerate(signatures)}
    original = flash_attn.reshape_and_cache_flash
    counts = Counter()
    logfile = root / f"kv-worker-{worker.rank}-{os.getpid()}.jsonl"

    def note(key, message):
        counts[key] += 1
        if counts[key] == 1:
            with logfile.open("a") as log:
                print(json.dumps(message, separators=(",", ":")), file=log)

    def finish():
        with logfile.open("a") as log:
            print(
                json.dumps(
                    {
                        "python_dispatch_counts": [
                            [list(k), v] for k, v in counts.items()
                        ]
                    }
                ),
                file=log,
            )

    atexit.register(finish)

    def price(key):
        def tensor(layout, dtype):
            shape, strides, offset = layout
            return {
                "shape": list(shape),
                "strides": list(strides),
                "offset_elements": offset,
                "dtype": dtype,
            }

        inputs = {
            k: tensor(v, "int64" if k == "slots" else "bf16")
            for k, v in zip(("cache", "slots", "key", "value"), key)
        }
        forecast = evaluate_source(
            code=CODE,
            inputs=inputs,
            outputs=inputs["cache"],
            precision={"atol": 0, "rtol": 0},
            profile=profile,
        )
        return signature({"strategy": forecast["selected"]["strategy"]})

    @lru_cache(maxsize=None)
    def select(key):
        chosen = table.get(key)
        if chosen is None:
            chosen = cache.get(key, lambda: price(key))
        if chosen is None:
            return None
        if chosen not in handles:

            def compile_in(directory):
                build([chosen], directory)
                return directory / "kv.so"

            binary = cache.binary(chosen, compile_in)
            handles[chosen] = (load_launch(binary), 0)
        return handles[chosen], chosen

    def layout_of(tensor, shape=None):
        return (
            tuple(tensor.shape if shape is None else shape),
            tuple(tensor.stride()),
            tensor.storage_offset() % (128 // tensor.element_size()),
        )

    def abi_reason(key, value, k, v, slots, mode):
        if mode != "auto" or any(t.dtype != torch.bfloat16 for t in (key, value, k, v)):
            return "KV cache precision or quantization"
        if slots.ndim != 1 or slots.dtype != torch.int64 or slots.stride(0) != 1:
            return "slot tensor ABI"
        if (
            key.ndim != 3
            or key.shape != value.shape
            or k.ndim != 4
            or k.shape != v.shape
        ):
            return "input or cache rank and shape"
        if key.shape[1:] != k.shape[2:] or len(slots) > key.shape[0]:
            return "cache heads/width or padded token count"
        # CODE flattens (page, slot_in_page) into one indexable dimension.
        if k.size(0) > 1 and k.size(1) > 1 and k.stride(0) != k.size(1) * k.stride(1):
            return "page and token dimensions cannot share the declared flat view"
        if (
            k.stride() != v.stride()
            or v.data_ptr() - k.data_ptr()
            != k.shape[-1] * k.stride(-1) * k.element_size()
        ):
            return "K/V field spacing"
        if (
            k.data_ptr() - k.storage_offset() * k.element_size()
            != v.data_ptr() - v.storage_offset() * v.element_size()
        ):
            return "K and V from independent buffers"
        return None

    @torch.library.custom_op(
        "c550_probe::kv_write_out", mutates_args=("key_cache", "value_cache")
    )
    def scatter(
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        slots: torch.Tensor,
        mode: str,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
    ) -> None:
        reason = abi_reason(key, value, key_cache, value_cache, slots, mode)
        labels = (
            tuple(key.shape),
            tuple(key.stride()),
            tuple(value.stride()),
            len(slots),
        )
        if reason:
            note(
                (reason, *labels),
                {"dispatch": "native", "reason": reason, "geometry": labels},
            )
            return original(
                key, value, key_cache, value_cache, slots, mode, k_scale, v_scale
            )
        if len(slots) == 0:
            note(("empty", *labels), {"dispatch": "empty", "geometry": labels})
            return
        # The native ABI permits padded key/value rows. The physical scatter
        # visits exactly one row for each element of slot_mapping.
        pages, page_size, heads, width = key_cache.shape
        page_stride, token_stride, head_stride, column_stride = key_cache.stride()
        packed_strides = (page_stride, head_stride, token_stride, column_stride)
        packed = (
            (pages, heads, page_size, 2 * width),
            packed_strides,
            key_cache.storage_offset() % (128 // key_cache.element_size()),
        )
        live_shape = (len(slots), heads, width)
        request = (
            packed,
            layout_of(slots),
            layout_of(key, live_shape),
            layout_of(value, live_shape),
        )
        selected = select(request)
        if selected is None:
            note(
                ("other strategy", *labels),
                {"dispatch": "native", "reason": "selected DAG", "geometry": labels},
            )
            return original(
                key, value, key_cache, value_cache, slots, mode, k_scale, v_scale
            )
        (launch, index), chosen = selected
        note(
            ("selected", *labels),
            {"dispatch": "selected", "geometry": labels, "signature": chosen},
        )
        layout = Layout(
            len(slots),
            heads,
            width,
            page_size,
            *key.stride(),
            *value.stride(),
            *packed_strides,
        )
        status = launch(
            index,
            key.data_ptr(),
            value.data_ptr(),
            key_cache.data_ptr(),
            slots.data_ptr(),
            layout,
            torch.cuda.current_stream(key.device).cuda_stream,
        )
        if status:
            raise RuntimeError(f"write_slots launch returned {status}")

    @scatter.register_fake
    def fake(key, value, key_cache, value_cache, slots, mode, k_scale, v_scale):
        return None

    # The official backend binds the wrapper by name at module import. Leave
    # every other backend's dispatch untouched and preserve the installed op
    # for layouts this schedule does not implement.
    flash_attn.reshape_and_cache_flash = scatter
    fa_utils.reshape_and_cache_flash = scatter
    return handles, scatter


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plans", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    export(a.plans, a.destination)
