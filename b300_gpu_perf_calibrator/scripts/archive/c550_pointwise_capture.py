"""Lower the signed FP32 pointwise expression and lane mapping for native validation."""
import argparse
import ast
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path

from c550_diverse_capture import compile_tiles, digest, measure_tile


BINARY = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/",
          ast.Lt: "<", ast.Gt: ">", ast.GtE: ">=", ast.LtE: "<="}
UNARY = {"tanh": "tanhf", "abs": "fabsf", "sigmoid": "pointwise_sigmoid",
         "exp": "expf", "sqrt": "sqrtf"}


def expression(node, names):
    def emit(child):
        return expression(child, names)

    if isinstance(node, ast.Name):
        return names[node.id]
    if isinstance(node, ast.Constant) and type(node.value) in (float, int):
        return f"{float(node.value)!r}f"
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return f"(-{emit(node.operand)})"
    if isinstance(node, ast.BinOp):
        return f"({emit(node.left)} {BINARY[type(node.op)]} {emit(node.right)})"
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        return f"({emit(node.left)} {BINARY[type(node.ops[0])]} {emit(node.comparators[0])})"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        base, op = node.func.value, node.func.attr
        args = list(node.args) if isinstance(base, ast.Name) and base.id == "torch" else [base, *node.args]
        if op == "where" and len(args) == 3:
            return f"({emit(args[0])} ? {emit(args[1])} : {emit(args[2])})"
        if op in UNARY and len(args) == 1:
            return f"{UNARY[op]}({emit(args[0])})"
    raise ValueError(f"Native pointwise lowering does not support {ast.dump(node)}")


def input_layout(shape, m, n):
    if list(shape) == [m, n]:
        return "Dense"
    if list(shape) in ([n], [1, n]):
        return "Channel"
    if list(shape) == [m, 1]:
        return "Row"
    if not shape or all(x == 1 for x in shape):
        return "Scalar"
    raise ValueError(f"Unsupported broadcast {shape} onto {(m,n)}")


def binding(index, case, plan):
    strategy = plan["strategy"]
    if len(plan["stage_ctas"]) != 1 or strategy["edge_residences"]:
        raise ValueError("This native lane mapping realizes a single pointwise stage")
    inputs = case["inputs"]
    names = {name: f"arg{i}" for i, name in enumerate(inputs)}
    fn, = [node for node in ast.parse(case["code"]).body if isinstance(node, ast.FunctionDef)]
    body = []
    for stmt in fn.body:
        if isinstance(stmt, ast.Assign):
            value = expression(stmt.value, names)
            var = f"v{len(body)}"
            names[stmt.targets[0].id] = var
            body.append(f"const auto {var} = {value};")
        elif isinstance(stmt, ast.Return):
            body.append(f"return {expression(stmt.value, names)};")
        else:
            raise ValueError(f"Unsupported native statement {ast.dump(stmt)}")
    m, n = case["outputs"][0]["shape"]
    layouts = [input_layout(t["shape"], m, n) for t in inputs.values()]
    layouts.extend(["Unused"] * (3 - len(layouts)))
    tiles = [size for _, size in strategy["tile_sizes"]]
    threads = strategy["block_threads"]
    vector = strategy["axis_vector_elements"] or strategy["row_vector_elements"] or strategy["vector_width_bytes"] // 4
    flat = int(bool(strategy["row_vector_elements"]))
    grid, = plan["stage_ctas"]
    linear = strategy.get("linear_vector_elements", 0)
    if linear:
        memory_issue = plan["stages"][0].get("pointwise_memory_issue") or {}
        fixed = plan.get("fixed_full_pack", memory_issue.get("full_pack_lowering") == "compile_time_unrolled")
        kernel = "fixed_contiguous_pointwise" if fixed else "contiguous_pointwise"
        vector = linear
        params = [m * n, threads, vector, *["Layout::" + x for x in layouts]]
    else:
        kernel = "pointwise"
        params = [m, n, *tiles, threads, vector, flat, *["Layout::" + x for x in layouts]]
    args = ",".join(map(str, params))
    statements = "\n        ".join(body)
    code = f"""
struct Expr{index} {{
    __device__ static float eval(float arg0,float arg1,float arg2) {{
        {statements}
    }}
}};
extern "C" int run_{index}(const float* a,const float* b,const float* c,float* out,mcStream_t s) {{
    {kernel}<Expr{index},{args}><<<{grid},{threads},0,s>>>(a,b,c,out);
    return mcGetLastError();
}}
"""
    return code, {"kernel": kernel, "specialization": params, "grid": grid,
                  "threads": threads, "vector_elements": vector}


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "plans", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    manifest, plans = [json.loads(p.read_bytes()) for p in (args.manifest,args.plans)]
    Path("diverse_bindings.inc").write_text("")
    by_case = {r["case_id"]: r["implementations"] for r in plans["cases"]}
    lib, evidence, variants = compile_tiles(
        manifest["cases"], by_case, binding, "operator_pointwise_tiles.cu",
        "pointwise_bindings.inc", ("-ffp-contract=off",),
    )
    prop = torch.cuda.get_device_properties(0)
    raw = {
        "device": prop.name, "uuid": str(prop.uuid), "torch": torch.__version__,
        "manifest_sha256": digest(args.manifest), "plans_sha256": digest(args.plans),
        "captured_at": datetime.now(timezone.utc).isoformat(), "compiler": {"other_tiles": evidence}, "cases": [],
    }
    with torch.inference_mode():
        flush = torch.empty(32 * 1024**2, device="cuda", dtype=torch.uint8)
        for i, case in enumerate(manifest["cases"]):
            row = measure_tile(torch, case, variants[case["case_id"]], lib, flush, 11, manifest["seed"] + i)
            row["compiler_key"] = "other_tiles"
            raw["cases"].append(row)
            print(case["case_id"], flush=True)
    with gzip.open(args.out, "wt") as output:
        json.dump(raw, output, separators=(",", ":"))


if __name__ == "__main__":
    main()
