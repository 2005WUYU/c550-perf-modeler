"""双后端（零依赖符号追踪 + 真机 PyTorch __torch_function__ 无缝互操作）参考函数自动提取器。

将用户编写的 10~40 行标准 PyTorch 参考算子函数与样例输入契约一键转换为统一 KernelSpec：
1. 零第三方依赖符号执行：内置 TracerTensor、多维物理步幅与首地址字节对齐精确传播代数，以及
   完整模拟 torch / torch.nn.functional / torch.distributed 的轻量符号运行时，无需安装 PyTorch 即可在任意机器运行；
2. 真机 PyTorch Tensor 无缝兼容：当运行环境装有真实 PyTorch 时，自动读取真实 Tensor 的 shape、stride、dtype、
   data_ptr 对齐模数，并对整数索引张量自动扫描统计特征（独立桶数、热点冲突率、90% 热工作集字节数、变长偏斜比），
   同时通过 __torch_function__ 协议拦截原生算子调用；
3. 自动多候选图合成：
   - unfused_eager_dag (框架默认逐算子全局落盘参考路径)；
   - fused_kernel_dag (合并同域逐元素链并通过片上驻留边连接多阶段生产-消费子图)；
   - flash_online_attn_dag vs explicit_attn_dag (识别 QK^T -> Scale/Mask -> Softmax -> PV 注意力子图，自动生成在线重缩放图参与竞标)。
"""


import importlib.util
import inspect
import math
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)
from .returned_storage import bind_returned_storage
from ..core.engine import PerfModelingPlatform
from .map_reduction import extract_map_reduction
from .row_epilogue import row_epilogue_candidate
from .row_topk import row_topk_candidate
from .simt_contraction import build_simt_contraction_candidate
from .masked_writes import masked_indexed_writes
from .paged_kv import paged_attention_candidate, simt_paged_attention
from .pull_pointwise import pull_pointwise_dag
from ..schemas.kernel_schema import (
    AlgorithmicDAG,
    DynamicStats,
    KernelSpec,
    ModelingReport,
    NumericalContract,
    TensorContract,
)
from ..schemas.profile_schema import HardwareProfile
from ..schemas.types import (
    Difficulty,
    Domain,
    DType,
    ExecutionMode,
    MovementEngine,
    StorageSpace,
)
from .dag_builder import _build_general_dags, _tile_candidates_for_extent
from .symbolic_runtime import (
    SYMBOLIC_DIST,
    SYMBOLIC_F,
    SYMBOLIC_NN,
    SYMBOLIC_TORCH,
    _ACTIVE_CTX,
    _TraceContext,
    _infer_dynamic_stats_from_samples,
    load_pytorch_function_from_file,
)
from .symbolic_tensor import (
    InputSpec,
    TracerTensor,
    _HostScalar,
    parse_dtype,
)


def extract_kernel_spec(
    fn: Callable[..., Any],
    inputs: Union[Mapping[str, Any], Sequence[Any]],
    *,
    op_id: Optional[str] = None,
    name: Optional[str] = None,
    domain: Domain = Domain.LLM_INFERENCE,
    difficulty: Optional[Difficulty] = None,
    numerical_contract: Optional[NumericalContract] = None,
    dynamic_stats: Optional[DynamicStats] = None,
    execution_mode: ExecutionMode = ExecutionMode.STANDALONE_EVENT,
    scalar_kwargs: Optional[Mapping[str, Any]] = None,
    deployment: Optional[Mapping[str, Any]] = None,
    default_world_size: int = 8,
    default_group_source: Optional[str] = None,
    declared_outputs=None,
    wave_size: Optional[int] = None,
) -> KernelSpec:
    """将标准 PyTorch 参考函数与样例输入契约自动追踪转换为统一 KernelSpec。"""
    sig = inspect.signature(fn)
    param_names = list(sig.parameters.keys())
    ctx = _TraceContext(deployment, default_world_size, default_group_source)

    call_args: List[Any] = []
    call_kwargs: Dict[str, Any] = dict(scalar_kwargs or {})

    if isinstance(inputs, Mapping):
        sig.bind_partial(**{**call_kwargs, **inputs})
        for p_name, param in sig.parameters.items():
            if p_name in inputs:
                raw_val = inputs[p_name]
                if isinstance(raw_val, (int, float, bool, str)) and not isinstance(raw_val, DType):
                    call_kwargs[p_name] = raw_val
                else:
                    ispec = InputSpec.from_any(raw_val)
                    call_kwargs[p_name] = ctx.add_input(p_name, ispec)
            elif p_name not in call_kwargs and param.default is inspect.Parameter.empty:
                raise ValueError(f"Missing required parameter {p_name!r} for {fn.__name__}")
    else:
        for idx, raw_val in enumerate(inputs):
            p_name = param_names[idx] if idx < len(param_names) else f"arg_{idx}"
            if isinstance(raw_val, (int, float, bool, str)) and not isinstance(raw_val, DType):
                call_args.append(raw_val)
            else:
                ispec = InputSpec.from_any(raw_val)
                call_args.append(ctx.add_input(p_name, ispec))

    token = _ACTIVE_CTX.set(ctx)
    try:
        fn_globals = getattr(fn, "__globals__", None)
        patched_globals: Dict[str, Any] = {}
        missing_sentinel = object()
        if isinstance(fn_globals, dict):
            if importlib.util.find_spec("torch") is None:
                for g_key, sym_mod in (
                    ("torch", SYMBOLIC_TORCH),
                    ("F", SYMBOLIC_F),
                    ("dist", SYMBOLIC_DIST),
                ):
                    if g_key not in fn_globals:
                        patched_globals[g_key] = missing_sentinel
                        fn_globals[g_key] = sym_mod
            else:
                if "dist" not in fn_globals:
                    patched_globals["dist"] = missing_sentinel
                    fn_globals["dist"] = SYMBOLIC_DIST
                elif getattr(fn_globals["dist"], "__name__", "") == "torch.distributed":
                    patched_globals["dist"] = fn_globals["dist"]
                    fn_globals["dist"] = SYMBOLIC_DIST
        try:
            raw_out = fn(*call_args, **call_kwargs)
        finally:
            if isinstance(fn_globals, dict):
                for g_key, old_v in patched_globals.items():
                    if old_v is missing_sentinel:
                        fn_globals.pop(g_key, None)
                    else:
                        fn_globals[g_key] = old_v
    finally:
        _ACTIVE_CTX.reset(token)

    if getattr(ctx, "routed_call", None):
        from .routed_experts import build_spec
        return build_spec(fn, ctx, raw_out, domain=domain, execution_mode=execution_mode,
                          numerical_contract=numerical_contract, op_id=op_id, name=name)

    if isinstance(raw_out, (TracerTensor, _HostScalar)):
        values = [raw_out]
    elif isinstance(raw_out, (tuple, list)):
        if not raw_out or not all(isinstance(x, (TracerTensor, _HostScalar)) for x in raw_out):
            raise ValueError(f"Reference function {fn.__name__} returned an unsupported value")
        values = list(raw_out)
    else:
        raise ValueError(f"Reference function {fn.__name__} did not return any TracerTensor")
    final_outputs = [v.payload if isinstance(v, _HostScalar) else v for v in values]
    host_reads = [op for op in ctx.ops if op.attrs.get("sub_op") == "item"]

    # SDPA specifies its output values but permits backends to choose the layout.
    # A fresh direct result can be stored in the caller's declared dense order.
    if declared_outputs is not None and len(ctx.ops)==1 and ctx.ops[0].op_type=="sdpa" and len(final_outputs)==1:
        field=declared_outputs
        if isinstance(field, dict) and "shape" not in field:
            field=list(field.values())
        if isinstance(field,(list,tuple)) and len(field)==1:
            field=field[0]
        tensor=final_outputs[0]
        if isinstance(field,dict) and field.get("strides") is not None and tensor is ctx.ops[0].outputs[0]:
            strides=tuple(field["strides"])
            if len(strides)==tensor.ndim and not field.get("offset_elements",0):
                footprint=1
                for stride,extent in sorted((s,n) for s,n in zip(strides,tensor.shape) if n>1):
                    if stride!=footprint:
                        break
                    footprint*=extent
                else:
                    tensor.strides=strides
                    ctx.ops[0].attrs["output_store_strides"]=strides

    last_index_write = {}
    input_producers = {}
    for op in ctx.ops:
        input_producers[op.op_id] = [last_index_write.get(t.root_name, t.producer_op_id) for t in op.inputs]
        if op.op_type == "index_copy":
            last_index_write[op.inputs[0].root_name] = op.op_id
        elif op.attrs.get("sub_op") == "copy_" or op.attrs.get("writes_destination"):
            last_index_write[op.outputs[0].root_name] = op.op_id
    output_contracts = [
        {"name": "out" if len(final_outputs) == 1 else f"out_{i}",
         "shape": list(t.shape), "dtype": t.dtype.value, "strides": list(t.strides),
         "relative_storage_offset_bytes": t.offset_bytes,
         "producer_primitive": last_index_write.get(t.root_name, t.producer_op_id),
         **({"aliases_input": t.storage_origin} if t.storage_origin in ctx.root_tensors else {})}
        for i, t in enumerate(final_outputs)
    ]
    view_only = not ctx.ops
    for i, v in enumerate(values):
        if isinstance(v, _HostScalar):
            dt = v.payload.dtype
            py_type = "float" if dt.is_floating else "bool" if dt == DType.BOOL else "int"
            output_contracts[i] = {"name":output_contracts[i]["name"], "kind":"python_scalar",
                                   "type":py_type, "source_dtype":dt.value, "producer_primitive":v.payload.producer_op_id}
    allocation_only = view_only and any(t.storage_origin not in ctx.root_tensors for t in final_outputs)
    if view_only:
        # 若函数仅做纯视图变换但返回视图结果，补记一次物理物化拷贝以评估独立核代价
        materialized = [t._ctx.record_pointwise("materialize_view", [t], {}, out_dtype=t.dtype) for t in final_outputs]
        final_outputs = materialized

    all_contracts: Dict[str, TensorContract] = dict(ctx.root_tensors)
    # Preserve which of the two distinct result buffers a returned view aliases before assigning public output names.
    returned_topk = {id(t): [v for v in final_outputs if v.root_name == t.root_name]
                     for op in ctx.ops if op.op_type == "topk" for t in op.outputs}
    for out_idx, out_t in enumerate(final_outputs):
        if out_t.root_name not in all_contracts:
            out_nm = "out" if len(final_outputs) == 1 else f"out_{out_idx}"
            out_t.root_name = out_nm
            out_t.name = out_nm
            all_contracts[out_nm] = TensorContract(
                name=out_nm,
                shape=out_t.shape,
                dtype=out_t.dtype,
                storage=StorageSpace.HOST_PINNED if isinstance(values[out_idx], _HostScalar) else StorageSpace.HBM_DEFAULT,
                role="output",
                alignment_bytes=out_t.alignment_bytes,
                stride_elements=1,
                physical_strides=out_t.strides,
            )

    output_writes = bind_returned_storage(ctx.ops, final_outputs, output_contracts, all_contracts)
    materialized_edge_stores = {}
    inferred_dyn = dynamic_stats if dynamic_stats is not None else _infer_dynamic_stats_from_samples(ctx)
    empty_topk = all(op.op_type == "topk" and not op.outputs[0].numel() for op in ctx.ops)
    ragged = [op.attrs["grouped_mm"] for op in ctx.ops if op.op_type == "ragged_grouped_mm"]
    if ragged:
        dags = []
    elif empty_topk:
        dags = [AlgorithmicDAG("empty_selection", "Empty selection", "Empty result buffers need no device work", [], [])]
    else:
        dags = _build_general_dags(ctx, final_outputs, all_contracts, inferred_dyn, returned_topk,
                                   output_writes, materialized_edge_stores)

    if view_only:
        # A returned alias or an uninitialized allocation has no device work. The existing
        # materialized alternative remains available for explicit contiguous-copy comparisons.
        dags.append(AlgorithmicDAG("metadata_only", "Storage alias or allocation", "No device launch", [], []))

    page_metadata, paged_dag = paged_attention_candidate(ctx.ops, final_outputs, all_contracts, dags[0]) if dags else (None,None)
    if paged_dag is not None:
        dags.extend((paged_dag, simt_paged_attention(paged_dag, wave_size)))

    row_map, row_dag = extract_map_reduction(ctx.ops, final_outputs, all_contracts, dags[0]) if dags else (None,None)
    if row_dag is not None:
        dags.append(row_dag)

    indexed_write_info = {}
    masked_write = masked_indexed_writes(ctx.ops, final_outputs, _tile_candidates_for_extent, indexed_write_info)
    if masked_write is not None:
        dags.append(masked_write)

    epilogue, resident = row_epilogue_candidate(ctx.ops, final_outputs, all_contracts, dags[0] if dags else None)
    if resident is not None:
        dags.append(resident)

    topk_meta, topk_dag = row_topk_candidate(ctx.ops, final_outputs, all_contracts, ctx.input_storage_ids,
                                            ctx.root_tensors, wave_size)
    if topk_dag is not None:
        dags.append(topk_dag)

    simt_meta, simt_dag = build_simt_contraction_candidate(ctx.ops, final_outputs, all_contracts, dags[0] if dags else None)
    if simt_dag is not None:
        dags.append(simt_dag)

    pull_meta = None
    if dags and not view_only and not allocation_only and not ragged and not empty_topk:
        pull_res = pull_pointwise_dag(ctx, dags[0].stages, dags[0].edges, final_outputs, all_contracts)
        if pull_res is not None:
            pull_dag, pull_meta = pull_res
            dags.append(pull_dag)

    if dags and not view_only and not allocation_only:
        from ..core.tiled_transpose import candidate as tiled_transpose_candidate
        shared_copy = tiled_transpose_candidate(dags[0], all_contracts)
        if shared_copy is not None:
            dags.append(shared_copy)

    # An offset BF16/byte view can start between two 32-bit words. Such a view
    # still supports a natural scalar load. Keep wide vector paths for aligned inputs.
    alignment = min((t.alignment_bytes for t in all_contracts.values()), default=128)
    for dag in dags:
        if MovementEngine.LSU_SCALAR_VEC in dag.movement_candidates and alignment < min(dag.vector_width_bytes_candidates):
            dag.vector_width_bytes_candidates += (alignment,)

    matmul_types = [op.inputs[0].dtype for op in ctx.ops if op.op_type == "matmul"]
    result_types = [out.dtype for op in ctx.ops for out in op.outputs]
    floating_results = [t for t in result_types if t.is_floating]
    min_mul = max(matmul_types or floating_results or result_types, key=lambda d: d.precision_rank)
    if floating_results:
        min_acc = DType.FP64 if DType.FP64 in floating_results else DType.FP32
    else:
        min_acc = max(result_types, key=lambda d: d.precision_rank)
    num_contract = numerical_contract or NumericalContract(min_mul_dtype=min_mul, min_acc_dtype=min_acc)

    if difficulty is None:
        if len(ctx.ops) >= 5 or any(d.dag_id == "flash_online_attn" for d in dags):
            diff = Difficulty.COMPLEX
        elif len(ctx.ops) >= 2:
            diff = Difficulty.MEDIUM
        else:
            diff = Difficulty.SIMPLE
    else:
        diff = difficulty

    resolved_id = op_id or f"extracted_{fn.__name__}"
    resolved_name = name or fn.__name__
    shape_tag = "_".join("x".join(str(d) for d in tc.shape) for tc in list(all_contracts.values())[:2])

    return KernelSpec(
        op_id=resolved_id,
        name=resolved_name,
        domain=domain,
        difficulty=diff,
        config_id=f"{resolved_id}_{shape_tag}",
        description=f"由 PyTorch 参考函数 {fn.__name__} 自动符号追踪生成的物理算子规格（共捕获 {len(ctx.ops)} 个原语操作）",
        tensors=list(all_contracts.values()),
        candidate_dags=dags,
        numerical_contract=num_contract,
        dynamic_stats=inferred_dyn,
        execution_mode=execution_mode,
        tags={"extractor": "pytorch_symbolic_v1", "traced_ops": len(ctx.ops),
              **({"row_map_reduction": row_map} if row_map else {}),
              **({"paged_kv": page_metadata} if page_metadata else {}),
              **({"ragged_grouped_mm":ragged} if ragged else {}),
              **({"pull_pointwise": pull_meta} if pull_meta else {}),
              "communication_groups": [dict(op.attrs) for op in ctx.ops if op.op_type == "collective"],
              "queried_default_group": ctx.queried_default_group,
              "binary_iterators": {str(op.op_id): op.attrs["binary_iterator"] for op in ctx.ops
                                   if "binary_iterator" in op.attrs},
              "primitive_contracts": [
                  {"id": op.op_id, "op": op.attrs.get("sub_op", op.attrs.get("red_kind", op.op_type)),
                   **({"row_input": {"dtype": op.inputs[0].dtype.value,
                                     "unit_stride": bool(op.inputs[0].strides and op.inputs[0].strides[-1] == 1),
                                     "affine_weight": op.attrs.get("affine_weight", False),
                                     "affine_bias": op.attrs.get("affine_bias", False)}}
                      if op.op_type in {"reduction", "softmax", "rms_norm", "layer_norm"} else {}),
                   **({"collective": dict(op.attrs)} if op.op_type == "collective" else {}),
                   **({"sdpa": dict(op.attrs)} if op.op_type == "sdpa" else {}),
                   **({"cumsum": dict(op.attrs)} if op.op_type == "cumsum" else {}),
                   **({"topk": dict(op.attrs)} if op.op_type == "topk" else {}),
                   **({op.op_type: dict(op.attrs)} if op.op_type in ("repeat_interleave", "cat") else {}),
                   **({"grouped_mm":op.attrs["grouped_mm"]} if "grouped_mm" in op.attrs else {}),
                   **({"writes_input": op.inputs[0].root_name, "dim": op.attrs["dim"]} if op.op_type == "index_copy" else {}),
                   **({"row_lookup_dim": op.attrs["dim"]} if op.op_type == "gather" and
                      op.attrs["gather_kind"] in {"embedding", "index_select"} else {}),
                   "input_producers": input_producers[op.op_id],
                   "output_dtypes": [t.dtype.value for t in op.outputs]}
                  for op in ctx.ops
              ] if not view_only else [],
              **({"masked_row_capacities": {
                  op.outputs[0].name: op.inputs[0].shape[0] for op in ctx.ops
                  if op.op_type == "gather" and op.attrs.get("gather_kind") == "masked_rows"
              }} if any(op.attrs.get("gather_kind") == "masked_rows" for op in ctx.ops) else {}),
              **({"row_resident_epilogue":epilogue} if epilogue else {}),
              **({"row_resident_topk": topk_meta} if topk_meta else {}),
              **({"simt_contraction": simt_meta} if simt_meta else {}),
              **({"masked_write": indexed_write_info} if indexed_write_info else {}),
              "output_contracts": output_contracts, "materialized_edge_stores": materialized_edge_stores, "view_only": view_only, "allocation_only":allocation_only,
              **({"host_scalar_reads": [{"primitive":op.op_id, "payload_bytes":math.ceil(op.inputs[0].dtype.bytes_exact),
                                         "source_dtype":op.inputs[0].dtype.value} for op in host_reads]}
                 if host_reads else {}),
              "empty_selection": empty_topk,
              "input_contracts": [
                  {"name": t.name, "shape": list(t.shape), "dtype": t.dtype.value,
                   "strides": list(t.physical_strides or ())} for t in ctx.root_tensors.values()
              ]},
    )


def predict_pytorch_function(
    fn: Callable[..., Any],
    inputs: Union[Mapping[str, Any], Sequence[Any]],
    *,
    profile: Optional[HardwareProfile] = None,
    profile_path: Optional[Union[str, Path]] = None,
    max_candidates_per_dag: int = 240,
    return_spec: bool = False,
    **extract_kwargs: Any,
) -> Union[ModelingReport, Tuple[KernelSpec, ModelingReport]]:
    """一键完成 PyTorch 参考函数到 KernelSpec 的提取及 C550 最优耗时与策略寻优评估（默认直接返回 ModelingReport）。"""
    if profile is None:
        prof_file = Path(profile_path) if profile_path else (Path(__file__).resolve().parents[2] / "profiles/c550_measured_profile.json")
        resolved_prof = HardwareProfile.load_json(str(prof_file))
    else:
        resolved_prof = profile
    extract_kwargs.setdefault("wave_size", resolved_prof.quota.wave_size)
    spec = extract_kernel_spec(fn, inputs, **extract_kwargs)
    platform = PerfModelingPlatform(profile=resolved_prof, max_candidates_per_dag=max_candidates_per_dag)
    report = platform.evaluate_kernel(spec)
    if return_spec:
        return spec, report
    return report

# Preserve backward-compatible module-level exports for existing callers and tests.
__all__ = [
    "InputSpec",
    "SYMBOLIC_DIST",
    "SYMBOLIC_F",
    "SYMBOLIC_NN",
    "SYMBOLIC_TORCH",
    "TracerTensor",
    "extract_kernel_spec",
    "load_pytorch_function_from_file",
    "parse_dtype",
    "predict_pytorch_function",
]
_REEXPORTS = (
    InputSpec,
    SYMBOLIC_DIST,
    SYMBOLIC_F,
    SYMBOLIC_NN,
    SYMBOLIC_TORCH,
    TracerTensor,
    load_pytorch_function_from_file,
    parse_dtype,
)
