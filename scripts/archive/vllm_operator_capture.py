"""Worker extension for diagnostic vLLM runs. The normal service needs no hooks.

Use --worker-cls vllm_operator_capture.CaptureWorker and set VLLM_CAPTURE_BASE
to the precise worker class used by the uninstrumented plugin. Touch the file
`active` in VLLM_CAPTURE_DIR to record execute_model and sample_tokens. With
VLLM_CAPTURE_GRAPH=1 the startup graph-capture phase also records contracts.
"""
import contextvars
from contextlib import ExitStack
from functools import wraps
import gzip
import hashlib
import importlib
import itertools
import json
import os
from pathlib import Path
import time
from unittest.mock import patch


_current = contextvars.ContextVar("vllm_capture", default=None)
_steps = itertools.count()


def implicit_inputs(op_name, bound, aliases):
    """Capture tensors supplied by vLLM's forward context instead of the dispatcher."""
    import torch
    from vllm.forward_context import get_forward_context

    layer_name = bound.get("layer_name")
    if not isinstance(layer_name, str):
        return {}, {}, None
    ctx = get_forward_context()
    if layer_name == "from_forward_context" and ctx.all_moe_layers:
        # The native MoE wrapper consumes and increments this index itself.
        layer_name = ctx.all_moe_layers[ctx.moe_layer_index]
    layer = ctx.no_compile_layers.get(layer_name)
    if layer is None:
        return {}, {}, None
    if op_name in {"unified_attention_with_output", "unified_kv_cache_update"}:
        from vllm.model_executor.layers.attention.attention import get_attention_context
        metadata, layer, cache, slots = get_attention_context(layer_name)
        inputs = {"kv_cache": describe(cache, aliases), "slot_mapping": describe(slots, aliases)}
        for name in ("num_heads", "num_kv_heads", "head_size", "head_size_v", "sliding_window"):
            if hasattr(layer, name):
                inputs[name] = describe(getattr(layer, name), aliases)
        lengths = {}
        if isinstance(slots, torch.Tensor):
            lengths["slot_mapping"] = slots
        for name in ("block_table", "seq_lens", "query_start_loc", "causal", "num_actual_tokens",
                     "num_prefill_reqs", "num_decode_reqs"):
            if hasattr(metadata, name):
                value = getattr(metadata, name)
                inputs[name] = describe(value, aliases)
                if isinstance(value, torch.Tensor) and name in {"seq_lens", "query_start_loc"}:
                    lengths[name] = value
        return inputs, lengths, layer
    weights = {}
    experts = getattr(layer, "routed_experts", None)
    if experts is not None:
        for name in ("w13_weight", "w2_weight"):
            value = getattr(experts, name, None)
            if isinstance(value, torch.Tensor):
                weights[name] = describe(value, aliases)
    gate = getattr(layer, "gate", None)
    if isinstance(getattr(gate, "weight", None), torch.Tensor):
        weights["router_weight"] = describe(gate.weight, aliases)
    config = getattr(layer, "moe_config", None)
    for name in ("experts_per_token", "num_experts", "hidden_dim", "intermediate_size_per_partition",
                 "activation", "skip_final_all_reduce", "is_sequence_parallel", "tp_size", "ep_size"):
        if hasattr(config, name):
            value = getattr(config, name)
            weights[name] = describe(getattr(value, "value", value), aliases)
    router = getattr(layer, "router", None)
    for name in ("renormalize", "scoring_func", "top_k"):
        if hasattr(router, name):
            weights[name] = describe(getattr(router, name), aliases)
    weights["routed_scaling_factor"] = describe(getattr(layer, "routed_scaling_factor", None), aliases)
    return weights, {}, layer


def describe(value, aliases):
    import torch

    if isinstance(value, torch.Tensor):
        def dimension(extent):
            return str(extent) if isinstance(extent, torch.SymInt) else extent

        fields = {"shape": [dimension(x) for x in value.shape], "dtype": str(value.dtype),
                  "device": str(value.device), "layout": str(value.layout)}
        if value.layout == torch.strided:
            storage = value.untyped_storage()
            fields.update(stride=[dimension(x) for x in value.stride()], offset=dimension(value.storage_offset()),
                          alias=aliases.setdefault(storage._cdata, len(aliases)))
        return fields
    if isinstance(value, (tuple, list)):
        return [describe(v, aliases) for v in value]
    if isinstance(value, dict):
        return {str(k): describe(v, aliases) for k, v in value.items()}
    if isinstance(value, (torch.dtype, torch.device, torch.layout, torch.memory_format)):
        return str(value)
    if isinstance(value, (float, int, bool, str, type(None))):
        return value
    return {"python_type": type(value).__qualname__}


def capture_call(function, args, kwargs, directory, rank, phase):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    step = next(_steps)
    pid = os.getpid()
    contracts = {}
    calls = []
    routing_values = []
    dynamic_values = {}
    call_stack = []
    capture_children = phase == "execute_model" and (directory / "inner").exists()
    sample_routes = phase == "execute_model" and (
        (directory / "routing").exists() or os.environ.get("VLLM_CAPTURE_ROUTING") == "1"
    )
    start_ns = time.time_ns()

    class RecordOperations(TorchDispatchMode):
        def __torch_dispatch__(self, op, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if op._schema.name.startswith("profiler::"):
                return op(*args, **kwargs)
            aliases = {}
            schema = op._schema
            entry = {"schema": str(schema), "args": describe(args, aliases),
                     "kwargs": describe(kwargs, aliases),
                     "writes": [arg.name for arg in schema.arguments
                                if arg.alias_info and arg.alias_info.is_write]}
            marker = f"vllm_op/{pid}/{step}/{len(calls)}"
            call = {"marker": marker}
            if call_stack:
                call["parent"] = call_stack[-1]
            calls.append(call)
            op_name = schema.name.rsplit("::", 1)[-1]
            patches = []
            if op_name in {"unified_attention_with_output", "unified_kv_cache_update", "moe_forward", "moe_forward_shared"}:
                bound = {arg.name: value for arg, value in zip(schema.arguments, args)}
                bound.update(kwargs)
                implicit, lengths, layer = implicit_inputs(op_name, bound, aliases)
                router = getattr(layer, "router", None)
                if implicit:
                    entry["context_inputs"] = implicit
                if sample_routes and router is not None and not torch.cuda.is_current_stream_capturing():
                    select = router.select_experts

                    @wraps(select)
                    def capture_ids(*args, **kwargs):
                        weights, ids = select(*args, **kwargs)
                        routing_values.append((marker, ids.detach().clone()))
                        return weights, ids

                    patches.append(patch.object(router, "select_experts", capture_ids))
                if capture_children and layer is not None:
                    owner = layer if op_name.startswith("moe_") else layer.impl
                    method = ("_forward_impl" if owner is layer else
                              "do_kv_cache_update" if op_name == "unified_kv_cache_update" else "forward")
                    child = getattr(owner, method, None)
                    if child is not None:
                        @wraps(child)
                        def record_children(*args, **kwargs):
                            from torch.utils._python_dispatch import _get_current_dispatch_mode
                            if _get_current_dispatch_mode() is self:
                                return child(*args, **kwargs)
                            with self:
                                return child(*args, **kwargs)

                        patches.append(patch.object(owner, method, record_children))
                if sample_routes and lengths and not torch.cuda.is_current_stream_capturing():
                    for name, value in lengths.items():
                        # Metadata is shared across layers for a given scheduler step.
                        key = (name, value.untyped_storage()._cdata, value.storage_offset(),
                               tuple(value.shape), tuple(value.stride()))
                        if key not in dynamic_values:
                            dynamic_values[key] = ([], value.detach().clone())
                        dynamic_values[key][0].append(marker)
            with torch.profiler.record_function(marker), ExitStack() as stack:
                for context in patches:
                    stack.enter_context(context)
                call_stack.append(marker)
                try:
                    out = op(*args, **kwargs)
                finally:
                    call_stack.pop()
            entry["outputs"] = describe(out, aliases)
            signature = json.dumps(entry, sort_keys=True, separators=(",", ":"))
            key = hashlib.sha256(signature.encode()).hexdigest()
            contracts.setdefault(key, entry)
            call["id"] = key
            if sample_routes and schema.name.rsplit("::", 1)[-1] in {"topk_softmax", "topk_sigmoid"}:
                bound = {arg.name: value for arg, value in zip(schema.arguments, args)}
                bound.update(kwargs)
                ids = bound.get("topk_ids")
                if isinstance(ids, torch.Tensor) and not torch.cuda.is_current_stream_capturing():
                    # vLLM reuses the output buffer across layers. Hold a private copy until
                    # the model step has returned; the metadata run is timed separately.
                    routing_values.append((marker, ids.detach().clone()))
            return out

    token = _current.set(step)
    try:
        with RecordOperations():
            result = function(*args, **kwargs)
    finally:
        _current.reset(token)
    data = {"rank": rank, "pid": pid, "step": step, "phase": phase, "start_ns": start_ns,
            "end_ns": time.time_ns(), "contracts": contracts, "calls": calls}
    if routing_values:
        data["expert_histograms"] = {}
        for marker, values in routing_values:
            experts, counts = values.cpu().unique(return_counts=True)
            data["expert_histograms"][marker] = dict(zip(experts.tolist(), counts.tolist()))
    if dynamic_values:
        data["attention_lengths"] = [
            {"name": key[0], "markers": markers, "values": value.cpu().tolist()}
            for key, (markers, value) in dynamic_values.items()
        ]
    if phase == "execute_model":
        scheduled = next((v for v in (*args, *kwargs.values())
                          if hasattr(v, "num_scheduled_tokens")), None)
        if scheduled is not None:
            data["scheduled_tokens_per_request"] = list(scheduled.num_scheduled_tokens.values())
    target = directory / f"contracts-{rank}-{pid}-{step}.json.gz"
    partial = target.with_suffix(".partial")
    with gzip.open(partial, "wt", compresslevel=1) as stream:
        json.dump(data, stream, separators=(",", ":"))
    partial.replace(target)
    return result


def instrument_runner(runner, directory, rank, capture_graph):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    def wrap(name):
        original = getattr(runner, name)

        @wraps(original)
        def measured(*args, **kwargs):
            if _current.get() is not None:
                return original(*args, **kwargs)
            active = capture_graph if name == "capture_model" else (directory / "active").exists()
            if active:
                return capture_call(original, args, kwargs, directory, rank, name)
            return original(*args, **kwargs)

        setattr(runner, name, measured)

    for phase in ("execute_model", "sample_tokens", "capture_model"):
        if hasattr(runner, phase):
            wrap(phase)


def __getattr__(name):
    if name != "CaptureWorker":
        raise AttributeError(name)
    module, _, cls = os.environ["VLLM_CAPTURE_BASE"].rpartition(".")
    base = getattr(importlib.import_module(module), cls)

    class CaptureWorker(base):
        def init_device(self, *args, **kwargs):
            value = super().init_device(*args, **kwargs)
            instrument_runner(self.model_runner, os.environ["VLLM_CAPTURE_DIR"],
                              self.rank, os.environ.get("VLLM_CAPTURE_GRAPH") == "1")
            return value

    return CaptureWorker
