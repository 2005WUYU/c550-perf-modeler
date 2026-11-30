"""Lift the vLLM BF16 auto-cache update from concrete tensor metadata to a PyTorch function."""

from perf_modeler.extractor.pytorch_extractor import parse_dtype


CODE = """def write_slots(cache, slots, key, value):
    n_pages, heads, page_size, packed_width = cache.shape
    channels = key.shape[-1]
    flat = cache.transpose(1, 2).view(n_pages * page_size, heads, packed_width)
    k_cache, v_cache = torch.split(flat, [channels, packed_width - channels], dim=-1)
    key = key[:slots.shape[0]]
    value = value[:slots.shape[0]]
    live = slots >= 0
    locations = slots[live]
    k_cache[locations] = key[live]
    v_cache[locations] = value[live]
    return cache
"""


def request(entry):
    context = entry.get("context_inputs", {})
    if entry["schema"].split("(", 1)[0] != "vllm::unified_kv_cache_update" or not {
        "kv_cache",
        "slot_mapping",
    }.issubset(context):
        raise ValueError("Need the installed backend's cache tensor and slot mapping")
    key, value = entry["args"][:2]
    cache, slots = context["kv_cache"], context["slot_mapping"]
    return write_request(key, value, cache, slots)


def cache_child_request(entry):
    """Recover the one packed allocation behind both mutable dispatcher arguments."""
    from vllm_fused_contracts import storage_overlap

    names = (
        "key", "value", "key_cache", "value_cache", "slot_mapping",
        "kv_cache_dtype", "k_scale", "v_scale",
    )
    args = {**dict(zip(names, entry["args"])), **entry.get("kwargs", {})}
    key, value = args["key"], args["value"]
    k, v = args["key_cache"], args["value_cache"]
    slots = args["slot_mapping"]
    if not {"key_cache", "value_cache"}.issubset(entry["writes"]):
        raise ValueError("The dispatcher schema does not declare both cache destinations mutable")
    if args["kv_cache_dtype"] != "auto" or any(
        t["dtype"] != "torch.bfloat16" for t in (k, v, key, value)
    ):
        raise ValueError("Quantized or converted KV writes need their own scale and rounding semantics")
    if k.get("alias") is None or k["alias"] != v.get("alias") or k["device"] != v["device"]:
        raise ValueError("K/V cache views do not identify the same storage")
    if any(t.get("alias") is None for t in (key, value, slots)):
        raise ValueError("Source/slot storage identities were not captured")
    if len(k["shape"]) != 4 or v["shape"] != k["shape"] or k["stride"] != v["stride"]:
        raise ValueError("K/V cache views differ in rank, extents, or strides")
    pages, page_size, heads, width = k["shape"]
    page_stride, row_stride, head_stride, col_stride = k["stride"]
    if col_stride != 1 or v["offset"] - k["offset"] != width:
        raise ValueError("The two cache views do not occupy adjacent contiguous K/V fields")
    if pages > 1 and page_size > 1 and page_stride != page_size * row_stride:
        raise ValueError("Page and token axes cannot be viewed as one slot axis")
    if key["shape"][1:] != [heads, width] or value["shape"][1:] != [heads, width]:
        raise ValueError("Source and destination head dimensions differ")
    # Inner fields must also be disjoint from the following head, slot and page.
    span = 2 * width
    for stride, extent in sorted(zip(k["stride"][:-1], k["shape"][:-1])):
        if extent > 1:
            if stride < span:
                raise ValueError("The packed cache views overlap across heads, slots or pages")
            span += (extent - 1) * stride
    cache = dict(
        k,
        shape=[pages, heads, page_size, 2 * width],
        stride=[page_stride, head_stride, row_stride, col_stride],
    )
    if any(storage_overlap(cache, t) for t in (key, value, slots)):
        raise ValueError("Packed writes may overwrite one of the live inputs")
    return write_request(key, value, cache, slots)


def write_request(key, value, cache, slots):
    if any(t["dtype"] != "torch.bfloat16" for t in (cache, key, value)) or slots[
        "dtype"
    ] not in ("torch.int64", "torch.int32"):
        raise ValueError("The installed packed BF16 KV backend uses integral slots")
    if (
        cache["shape"][1] != key["shape"][1]
        or cache["shape"][-1] != key["shape"][-1] + value["shape"][-1]
    ):
        raise ValueError("Cache heads or its packed width disagree with key/value")
    if (
        len(slots["shape"]) != 1
        or key["shape"][:2] != value["shape"][:2]
        or slots["shape"][0] > key["shape"][0]
    ):
        raise ValueError("Slot count exceeds the available K/V rows or source dimensions differ")

    def tensor(t):
        return {
            "shape": t["shape"],
            "dtype": parse_dtype(t["dtype"]).value,
            "strides": t["stride"],
            "offset_elements": t["offset"],
        }

    fields = {
        k: tensor(t)
        for k, t in (("cache", cache), ("slots", slots), ("key", key), ("value", value))
    }
    return {
        "code": CODE,
        "inputs": fields,
        "outputs": fields["cache"],
        "precision": {"rtol": 0, "atol": 0},
    }
