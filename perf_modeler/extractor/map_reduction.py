"""Trace a last-axis FP32 arithmetic expression evaluated in its reduction owner's lanes."""
from dataclasses import replace
from math import prod

from ..schemas.kernel_schema import StageOpCounts, TensorAccessSpec
from ..schemas.types import DType


def extract_map_reduction(ops, outputs, contracts, eager):
    if len(ops) < 2 or len(outputs) != 1:
        return None, None
    reduction = ops[-1]
    if reduction.op_type != "reduction" or reduction.attrs["red_kind"] not in ("sum", "mean"):
        return None, None
    source = reduction.inputs[0]
    if not source.shape or reduction.attrs["dims"] != (source.ndim - 1,) or outputs[0] is not reduction.outputs[0]:
        return None, None
    if source.dtype != DType.FP32 or outputs[0].dtype != DType.FP32 or not all(source.shape):
        return None, None

    instructions, operands, depth, used = [], {}, {}, set()
    tag = {}
    def argument(t):
        if t.producer_op_id is not None:
            owner = ops[t.producer_op_id].outputs[0]
            # Views between primitives change which lane owns a value.
            if t.shape != owner.shape or t.strides != owner.strides or t.offset_bytes != owner.offset_bytes:
                return None
            return tag.get(t.producer_op_id)
        if t.strides[-1:] != (1,) or t.shape[-1:] != source.shape[-1:]:
            return None
        pad = source.ndim - t.ndim
        shape = (1,) * pad + t.shape
        strides = (0,) * pad + t.strides
        if pad < 0 or any(x != y and x != 1 for x,y in zip(shape,source.shape)):
            return None
        layout = tuple(0 if n == 1 else s for n,s in zip(shape,strides))
        key = (t.root_name, t.offset_bytes, layout)
        if key not in operands:
            name = f"input{len(operands)}"
            operands[key] = {"slot":name, "name":t.root_name, "offset_elements":t.offset_bytes//4,
                             "outer_strides":layout[:-1]}
            depth[name] = 0
        return operands[key]["slot"]

    for op in ops[:-1]:
        kind = op.attrs.get("sub_op")
        if op.op_type != "pointwise" or kind not in ("add","sub","mul") or len(op.inputs) != 2:
            return None, None
        if op.attrs.get("op_counts") != {"valu_f32":1.0} or any(t.dtype != DType.FP32 for t in (*op.inputs,*op.outputs)):
            return None, None
        if op.outputs[0].shape != source.shape:
            return None, None
        args = [argument(t) for t in op.inputs]
        if None in args:
            return None, None
        used.update(args)
        label = f"p{op.op_id}"
        instructions.append({"result":label,"op":kind,"arguments":args})
        depth[label] = 1 + max(depth[a] for a in args)
        tag[op.op_id] = label
    output = argument(source)
    if output is None or any(i["result"] not in used | {output} for i in instructions):
        return None, None
    stage = eager.stages[-1]
    axes = [a for a in eager.axes if a.name in stage.active_axes]
    program = {"primitive":reduction.attrs["red_kind"],"outer_shape":source.shape[:-1],
               "rows":prod(source.shape[:-1]),"columns":source.shape[-1],"inputs":list(operands.values()),
               "instructions":instructions,"output":output,"map_depth":depth[output]}
    reads = [TensorAccessSpec(name,"read",stage.active_axes) for name in dict.fromkeys(o["name"] for o in operands.values())]
    physical = replace(stage, name="wave_map_" + program["primitive"], primitive_ids=tuple(op.op_id for op in ops),
                       accesses=[*reads,*stage.accesses], op_counts=StageOpCounts(
                           per_iter_ops={"valu_f32":1+len(instructions)}, logical_flops_per_iter=1+len(instructions)))
    dag = replace(eager, dag_id="wave_map_reduction",name="逐元素算术与行归约共用一个 wave",
                  axes=axes, stages=[physical],edges=[],is_framework_baseline=False)
    return program, dag
