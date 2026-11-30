"""Four-field contracts for the captured vLLM multi-axis RoPE compiled on C550."""

# The source graph selects frequency lanes 1 mod 3 and 2 mod 3 from the second
# and third coordinate up to dimension 60. Remaining lanes use the first one.
# Slices express the same fixed rearrangement as its remainder/where predicates.
SELECT = """def select_angles(positions, table):
    n = positions.shape[1]
    half = table.shape[1] // 2
    ids = torch.where(positions < 0, positions + table.shape[0], positions)
    rows = F.embedding(ids, table)
    c, s = torch.split(rows, half, dim=-1)
    c_front = torch.cat((c[0,:,0:60:3].unsqueeze(-1), c[1,:,1:60:3].unsqueeze(-1), c[2,:,2:60:3].unsqueeze(-1)),dim=-1)
    s_front = torch.cat((s[0,:,0:60:3].unsqueeze(-1), s[1,:,1:60:3].unsqueeze(-1), s[2,:,2:60:3].unsqueeze(-1)),dim=-1)
    return torch.cat((c_front.reshape(n,60), c[0,:,60:]),dim=-1), torch.cat((s_front.reshape(n,60), s[0,:,60:]),dim=-1)
"""

ROTATE = """def rotate_key_query(k, q, cosine, sine):
    c = cosine.float().unsqueeze(1)
    s = sine.float().unsqueeze(1)
    kl, kr = k.float().chunk(2, dim=-1)
    ql, qr = q.float().chunk(2, dim=-1)
    k_out = torch.cat((kl*c-kr*s, kr*c+kl*s), dim=-1).to(k.dtype)
    q_out = torch.cat((ql*c-qr*s, qr*c+ql*s), dim=-1).to(q.dtype)
    return k_out, q_out
"""


def tensor(shape, dtype="bf16", strides=None):
    spec = {"shape": list(shape), "dtype": dtype}
    if strides is not None:
        spec["strides"] = list(strides)
    return spec


def contracts(tokens, position_pitch):
    angles = tensor((tokens, 64))
    k = tensor((tokens, 2, 128))
    q = tensor((tokens, 16, 128))
    return {
        "select_angles": {
            "code": SELECT,
            "inputs": {
                "positions": tensor((3, tokens), "int64", (position_pitch, 1)),
                "table": tensor((1048576, 128)),
            },
            "outputs": [angles, angles],
            "precision": {"atol": 0, "rtol": 0},
        },
        "rotate_key_query": {
            "code": ROTATE,
            "inputs": {"k": k, "q": q, "cosine": angles, "sine": angles},
            "outputs": [k, q],
            "precision": {"atol": 0.001, "rtol": 0.016},
        },
    }


def predict(output, tokens, source_name, pitch):
    from datetime import datetime, timezone
    import gzip, json
    from source_operator_round import evaluate_source, predictor_fingerprint

    result = {
        "model_hash": predictor_fingerprint(),
        "native_source": source_name,
        "position_pitch_assumption": f"s7={pitch} from the same compiled package example; per-request binding is verified separately if captured",
        "cases": [],
    }
    for n in tokens:
        for family, contract in contracts(n, pitch).items():
            estimate = evaluate_source(**contract)
            selected = estimate["selected"]
            result["cases"].append(
                {
                    "tokens": n,
                    "family": family,
                    "contract": contract,
                    "P_us": estimate["device_body_us"],
                    "P_stream": estimate["optimal_us"],
                    "scope": estimate["body_scope"],
                    "dag": selected["dag"],
                    "strategy": selected["strategy"],
                    "stages": selected["stages"],
                    "launches": selected["launches"],
                }
            )
    result["completed"] = datetime.now(timezone.utc).isoformat()
    with gzip.open(output, "wt") as f:
        json.dump(result, f, separators=(",", ":"))


def export_native(source, target):
    """Use the same JIT functions as the compiled service, with the captured launch shape supplied by the probe."""
    import ast

    keys = (
        "triton_poi_fused_1",
        "triton_poi_fused_arange_bitwise_and_eq_index_lt_remainder_select_split_where_0",
    )
    functions = {}
    for statement in ast.parse(source.read_text()).body:
        if not isinstance(statement, ast.Assign) or not isinstance(
            statement.value, ast.Call
        ):
            continue
        arguments = statement.value.args
        if (
            len(arguments) < 2
            or not isinstance(arguments[1], ast.Constant)
            or not isinstance(arguments[1].value, str)
        ):
            continue
        for function in ast.parse(arguments[1].value).body:
            if (
                isinstance(function, ast.FunctionDef)
                and function.name in keys
                and function.name not in functions
            ):
                function.decorator_list = [
                    ast.Attribute(ast.Name("triton", ast.Load()), "jit", ast.Load())
                ]
                functions[function.name] = ast.unparse(function)
    if set(functions) != set(keys):
        raise ValueError("Expected the two compiled M-RoPE functions")
    target.write_text(
        "import triton\nimport triton.language as tl\nfrom torch._inductor.runtime import triton_helpers\n"
        + "\n\n".join(functions.values())
        + "\n"
    )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("output", type=Path)
    plan.add_argument("source")
    plan.add_argument("pitch", type=int)
    plan.add_argument("tokens", nargs="+", type=int)
    native = commands.add_parser("native")
    native.add_argument("source", type=Path)
    native.add_argument("module", type=Path)
    a = parser.parse_args()
    if a.cmd == "plan":
        predict(a.output, a.tokens, a.source, a.pitch)
    else:
        export_native(a.source, a.module)
