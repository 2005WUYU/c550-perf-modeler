"""Profile the supplied PyTorch MLA and two equivalent layouts for the rotary and score paths."""

import argparse
import ast
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
from statistics import median

import torch
from operator_mla_kernels import rotary_pair, add_mask, softcap_table, table_mask, normalize_rows, rms


def head_dimensions(source):
    fn = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef))
    dims = next(
        st
        for st in fn.body
        if isinstance(st, ast.Assign)
        and isinstance(st.targets[0], ast.Tuple)
        and [v.id for v in st.targets[0].elts] == ["H", "d_nope", "d_rope", "d_v"]
    )
    return ast.literal_eval(dims.value)


def functions(source, variant, table=None):
    tree = ast.parse(source)
    fn = next(s for s in tree.body if isinstance(s, ast.FunctionDef))
    statements = []
    for idx, statement in enumerate(fn.body):
        target = ast.unparse(statement.targets[0]) if isinstance(statement, ast.Assign) else "return"
        if "rms" in variant:
            if target == "h":
                continue
            if target == "h_norm":
                statement = ast.parse("h_norm = rms(x, in_norm_w, residual)").body[0]
            elif target in ("c_q", "c_kv") and "rsqrt" in ast.unparse(statement):
                weight = "q_norm_w" if target == "c_q" else "kv_norm_w"
                statement = ast.parse(f"{target} = rms({target}, {weight})").body[0]
        if variant.startswith(("fused", "lookup", "rope", "row")):
            # Replace the two RoPE paths and their final concatenations together.
            if target in ("(q_pe1, q_pe2)", "q_pe", "(k_pe1, k_pe2)", "k_pe"):
                continue
            if target in ("q_full", "k_full"):
                inputs = "q_nope, q_pe" if target == "q_full" else "k_nope, k_pe.unsqueeze(1)"
                statement = ast.parse(f"{target} = rotary_pair({inputs}, cos, sin)").body[0]
            if target == "probs" and variant.startswith("row"):
                call = "normalize_rows(scores, attn_mask, table, d_nope+d_rope, use_table, write_logits)"
                if "logits" in variant:
                    call = f"F.softmax({call}, dim=-1)"
                statement = ast.parse("probs = " + call).body[0]
            if target == "scores" and variant.startswith("row") and "tanh" in ast.unparse(statement):
                continue
            if target == "scores" and not variant.startswith("rope") and "tanh" in ast.unparse(statement):
                update = (
                    "table_mask(scores, attn_mask, table)"
                    if variant.startswith("lookup")
                    else "add_mask(torch.tanh(scores / 50.0), attn_mask)"
                )
                statement = ast.parse("scores = " + update).body[0]
            elif target == "scores" and variant.startswith(("lookup", "row")):
                statement = ast.parse("scores = torch.matmul(q_full, k_full.transpose(-2, -1))").body[0]
        if variant.endswith("annotated"):
            label = f"line/{idx:02d}/{target}"
            context = ast.parse(f"with torch.profiler.record_function({label!r}): pass").body[0]
            context.body = [statement]
            statement = context
        statements.append(statement)
    fn.body = statements
    ns = dict(
        rms=rms,
        rotary_pair=rotary_pair,
        add_mask=add_mask,
        table_mask=table_mask,
        table=table,
        normalize_rows=normalize_rows,
        use_table=variant.startswith("row_table"),
        write_logits="logits" in variant,
    )
    exec(compile(ast.fix_missing_locations(tree), "mla-contract", "exec"), ns)
    return ns[fn.name]


def make_inputs(case, seed, causal):
    torch.manual_seed(seed)
    inputs = {}
    for name, sig in case["inputs"].items():
        x = torch.randn(sig["shape"], device="cuda")
        if name.startswith("w_"):
            x *= sig["shape"][-1] ** -0.5
        elif "norm_w" in name:
            x = 1.0 + 0.1 * x
        inputs[name] = x.bfloat16()
    theta = inputs["cos"].float()
    inputs["cos"], inputs["sin"] = theta.cos().bfloat16(), theta.sin().bfloat16()
    if causal:
        mask = inputs["attn_mask"]
        mask.zero_().add_(torch.triu(torch.full_like(mask, -float("inf")), diagonal=1))
    return inputs


def compare(a, b):
    diff = (a.float() - b.float()).abs()
    return dict(
        shape=list(a.shape),
        dtype=str(a.dtype),
        unequal=int((a != b).sum().item()),
        max_abs=diff.max().item(),
        finite=bool(a.isfinite().all().item()),
    )


@torch.inference_mode()
def main():
    from c550_source_candidates import trace_pair
    from perf_modeler.c550_harness.operator_trace import extract_invocations

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--row", action="store_true")
    parser.add_argument("--logits", action="store_true")
    parser.add_argument("--rms", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    case = manifest["cases"][0]
    source = case["code"]
    spec = {}
    exec(compile(source, "user-mla", "exec"), spec)
    eager = spec[case["op"]]
    _, nope, rope, _ = head_dimensions(source)
    table = softcap_table(nope + rope)
    names = ["rope", "row_math", "row_table"] if args.row else ["fused", "lookup"]
    if args.logits:
        names = ["row_math_logits", "row_table_logits"]
    if args.rms:
        names = ["row_math_logits", "row_math_logits_rms"]
    variants = {name: functions(source, name, table) for name in names}
    checks = {}
    for causal in (False, True):
        inputs = make_inputs(case, manifest["seed"] + int(causal), causal)
        reference = eager(**inputs)
        checks["causal" if causal else "dense_bias"] = {
            k: compare(fn(**inputs), reference) for k, fn in variants.items()
        }
    ops = {name: (lambda fn=fn: fn(**inputs)) for name, fn in dict(eager=eager, **variants).items()}
    marks, events = trace_pair(ops, 7)
    durations = {}
    for mode in ops:
        fn = functions(source, mode + "_annotated", table)
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            for _ in range(3):
                fn(**inputs)
        torch.cuda.synchronize()
        trace = Path("mla-stages-" + mode + ".json")
        prof.export_chrome_trace(str(trace))
        raw = json.loads(trace.read_bytes())["traceEvents"]
        trace.unlink()
        labels = [e for e in raw if e.get("cat") == "user_annotation" and e["name"].startswith("line/")]
        mapping = {}
        for e in labels:
            label = e["name"]
            names = mapping.setdefault(label, [])
            e["name"] = f"{label}/{len(names)}"
            names.append(e["name"])
        inv = extract_invocations(
            raw, [s for names in mapping.values() for s in names], include_cpu_stack=True
        )
        durations[mode] = {k: [inv[tag] for tag in names] for k, names in mapping.items()}
    data = dict(
        time=datetime.now(timezone.utc).isoformat(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        torch=torch.__version__,
        inputs="normalized Gaussian linear weights, unit-centered RMS weights, paired cos/sin; causal mask for profiling",
        checks=checks,
        markers=marks,
        trace_events=events,
        stages=durations,
    )
    with gzip.open(args.raw, "wt") as f:
        json.dump(data, f, separators=(",", ":"))
    inv = extract_invocations(events, [m for group in marks.values() for m in group])
    print(
        checks,
        {name: median(sum(e["duration_us"] for e in inv[m]) for m in group) for name, group in marks.items()},
    )


if __name__ == "__main__":
    main()
