"""Round 2 C550 source contracts and predicted device launches."""
import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import tempfile
import shutil
import tarfile
from types import FunctionType


sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build/round2_3d"
PROFILE = ROOT / "profiles/c550_operator_profile.json"
PRECISION = {"min_mul_dtype": "fp32", "min_acc_dtype": "fp32", "atol": 1e-5, "rtol": 0.005}


def r2_op01_gated_gelu_fast_tanh(x, gate, res):
    return (F.gelu(gate.float(), approximate="tanh") * x.float() + res.float()).to(x.dtype)


def r2_op02_strided_qknorm_rope_reg(q, cos, sin, w):
    h = F.rms_norm(q.float(), (128,), w.float(), 1e-6)
    left, right = h.chunk(2, dim=-1)
    rotated = torch.cat((-right, left), dim=-1)
    return (h * cos.float() + rotated * sin.float()).to(q.dtype)


def r2_op03_moe_routing_combine_reg(x, logits):
    w = F.softmax(logits.float(), dim=-1)
    return (x.float() * w.unsqueeze(-1)).sum(dim=1).to(x.dtype)


def r2_op04_decode_gemv_qkv(x, w):
    return F.linear(x, w)


def r2_op05_skinny_gemm_bias_res(x, w, bias, res):
    return (F.linear(x, w, bias).float() + res.float()).to(x.dtype)


def r2_op06_gqa_decode_splitkv(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)


def r2_op07_moe_topk_router(logits):
    probs = F.softmax(logits.float(), dim=-1)
    vals, idx = torch.topk(probs, 6, dim=-1)
    return vals


def r2_op08_tp2_allreduce_rmsnorm(x, res, w):
    dist.all_reduce(x)
    h = x.float() + res.float()
    inv = torch.rsqrt((h * h).mean(dim=-1, keepdim=True) + 1e-6)
    return (h * inv * w.float()).to(x.dtype)


def r2_op08_compute_only(x, res, w):
    h = x.float() + res.float()
    inv = torch.rsqrt((h * h).mean(dim=-1, keepdim=True) + 1e-6)
    return (h * inv * w.float()).to(x.dtype)


def tensor(shape, role="input", dtype="bf16", strides=None):
    if strides is None:
        strides = [math.prod(shape[i + 1:]) for i in range(len(shape))]
    return {"role": role, "dtype": dtype, "shape": list(shape), "strides": list(strides),
            "alignment_bytes": 128, "storage": "hbm_default"}


def case(fn, archetype, inputs, output_shape, output_dtype="bf16", deployment=None, mul_dtype="fp32"):
    spec = {
        "case_id": fn.__name__, "archetype": archetype,
        "shape_desc": ", ".join(f"{n}{t['shape']} {t['dtype']}" for n, t in inputs.items()),
        "code": inspect.getsource(fn).strip(), "inputs": inputs,
        "outputs": tensor(output_shape, role="output", dtype=output_dtype), "precision": {**PRECISION, "min_mul_dtype": mul_dtype},
    }
    if deployment:
        spec["deployment"] = deployment
    return spec


SPECS = [
    case(r2_op01_gated_gelu_fast_tanh, "Gated GELU + residual",
         {n: tensor((384, 3072)) for n in ("x", "gate", "res")}, (384, 3072)),
    case(r2_op02_strided_qknorm_rope_reg, "Strided Q normalization + RoPE", {
        "q": tensor((256, 32, 128), strides=(6144, 128, 1)), "cos": tensor((256, 1, 128)),
        "sin": tensor((256, 1, 128)), "w": tensor((128,), "weight")}, (256, 32, 128)),
    case(r2_op03_moe_routing_combine_reg, "MoE routing combine",
         {"x": tensor((384, 6, 2048)), "logits": tensor((384, 6))}, (384, 2048)),
    case(r2_op04_decode_gemv_qkv, "Decode QKV projection",
         {"x": tensor((1, 3584)), "w": tensor((4608, 3584), "weight")}, (1, 4608), mul_dtype="bf16"),
    case(r2_op05_skinny_gemm_bias_res, "Skinny linear + bias + residual", {
        "x": tensor((5, 3584)), "w": tensor((3584, 3584), "weight"),
        "bias": tensor((3584,), "weight"), "res": tensor((5, 3584))}, (5, 3584), mul_dtype="bf16"),
    case(r2_op06_gqa_decode_splitkv, "Grouped-query decode attention", {
        "q": tensor((8, 32, 1, 128)), "k": tensor((8, 4, 1536, 128)),
        "v": tensor((8, 4, 1536, 128))}, (8, 32, 1, 128), mul_dtype="bf16"),
    case(r2_op07_moe_topk_router, "MoE softmax + top-k values",
         {"logits": tensor((512, 64))}, (512, 6), output_dtype="fp32"),
    case(r2_op08_tp2_allreduce_rmsnorm, "TP2 AllReduce + residual RMSNorm", {
        "x": tensor((512, 3584), "inout"), "res": tensor((512, 3584)),
        "w": tensor((3584,), "weight")}, (512, 3584), deployment={"world_size": 2}),
]


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def planned_kernel_geometry(selected):
    """Extract physical grid counts only when the modeled device launch specifies them."""
    stages = selected["stages"]
    stage_by_id = {stage["stage_id"]: stage for stage in stages}
    strategy = selected["strategy"]
    for stage in stages:
        issue = (stage.get("matrix_loop") or {}).get("attention_issue", {})
        split = issue.get("split_kv")
        if split:
            return [{"kind": name, "stages": [stage["stage_id"]], "grid_blocks": split[name]["grid_blocks"],
                     "block_threads": split[name]["block_threads"], "predicted_us": split[name]["body_us"],
                     "source": f"matrix_loop.attention_issue.split_kv.{name}"} for name in ("partial", "combine")]
        wave_service = stage.get("wave_reduction") or {}
        if "effective_grid_blocks" in wave_service:
            return [{"kind": wave_service["primitive"], "stages": [stage["stage_id"]],
                     "grid_blocks": wave_service["effective_grid_blocks"], "block_threads": strategy["block_threads"],
                     "source": "wave_reduction.effective_grid_blocks"}]
    if selected["launches"]:
        launches = []
        for allocation in selected["launches"]:
            names = list(allocation["stages"])
            if all(stage_by_id[name]["comm_protocol"] for name in names):
                launches.append({"kind": "collective", "stages": names, "grid_blocks": None, "block_threads": None,
                                 "source": "library dispatch", "predicted_us": sum(stage_by_id[n]["comm_net_us"] for n in names)})
            else:
                launches.append({"kind": "compute", "stages": names, "grid_blocks": allocation["occupancy"]["grid_blocks"],
                                 "block_threads": allocation["strategy"]["block_threads"], "source": "selected.launches"})
        return launches
    return [{"kind": "compute", "stages": list(stage_by_id), "grid_blocks": selected["occupancy"]["grid_blocks"],
             "block_threads": strategy["block_threads"], "source": "selected.occupancy"}]


def evaluate_contract(spec, profile):
    from perf_modeler.extractor.pytorch_extractor import SYMBOLIC_DIST, SYMBOLIC_F, SYMBOLIC_TORCH
    from perf_modeler.extractor.symbolic_tensor import InputSpec
    from perf_modeler.operator_entry import evaluate_function, evaluate_source

    options = dict(outputs=spec["outputs"], precision=spec["precision"], deployment=spec.get("deployment"),
                   profile=profile, include_kernel_spec=True)
    report = evaluate_source(spec["code"], spec["inputs"], **options)
    cid = spec["case_id"]
    fn = FunctionType(globals()[cid].__code__, {"F": SYMBOLIC_F, "torch": SYMBOLIC_TORCH, "dist": SYMBOLIC_DIST}, cid)
    declared = {name: InputSpec.from_any(arg) for name, arg in spec["inputs"].items()}
    callable_report = evaluate_function(fn, declared, **options)
    kernel_spec = report["kernel_spec"]
    assert callable_report["kernel_spec"] == kernel_spec and callable_report["selected"] == report["selected"], cid
    tensors = {item["name"]: item for item in kernel_spec["tensors"]}
    for name, contract in {**spec["inputs"], "out": spec["outputs"]}.items():
        saved = tensors[name]
        assert list(saved["physical_strides"]) == contract["strides"] and list(saved["shape"]) == contract["shape"]
        assert all(saved[key] == contract[key] for key in ("dtype", "role", "alignment_bytes", "storage"))
    path = OUT / "kernel_specs" / f"{cid}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, kernel_spec)
    selected = report["selected"]
    predictor = {
        **selected, "modeled_launch_geometry": planned_kernel_geometry(selected), "predicted_us": report["device_body_us"], "reference_us": report["reference_us"],
        "body_scope": report["body_scope"], "same_stream_us": report["optimal_us"],
        "total_hbm_bytes": sum(st["hbm_bytes"] for st in selected["stages"]),
    }
    strat = selected["strategy"]
    print(cid, selected["dag"], selected["occupancy"].get("grid_blocks"), strat.get("block_threads"),
          strat.get("vector_width_bytes"), strat.get("tile_sizes"), flush=True)
    return {**spec, "kernel_spec_file": str(path.relative_to(ROOT)),
            "kernel_spec_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "dim1_predictor": predictor}


def plan_case(spec):
    sys.path.insert(0, str(ROOT))
    from perf_modeler.schemas.profile_schema import HardwareProfile

    profile = HardwareProfile.load_json(str(PROFILE))
    row = evaluate_contract(spec, profile)
    if spec["case_id"] == "r2_op08_tp2_allreduce_rmsnorm":
        inputs = {**spec["inputs"], "x": {**spec["inputs"]["x"], "role": "input"}}
        compute = case(r2_op08_compute_only, "Post-AllReduce residual RMSNorm", inputs, spec["outputs"]["shape"])
        row["compute_only_plan"] = evaluate_contract(compute, profile)
    return row


def build_plan():
    rows = [plan_case(spec) for spec in SPECS]
    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    write_json(OUT / "plan_round2.json", {"profile_id": profile["profile_id"], "cases": rows})
    return rows

def torch_dtype(name):
    return {"bf16": torch.bfloat16, "fp32": torch.float32, "int64": torch.int64}[name]


def observe_tensor(t, spec):
    assert t.device.type == "cuda" and t.dtype == torch_dtype(spec["dtype"])
    assert list(t.shape) == spec["shape"]
    assert list(t.stride()) == spec["strides"]
    assert t.data_ptr() % spec["alignment_bytes"] == 0
    return dict(shape=list(t.shape), strides=list(t.stride()), dtype=str(t.dtype), device=str(t.device),
                alignment_bytes=math.gcd(128, t.data_ptr()), storage_offset=t.storage_offset())


def compare_output(actual, expected, case):
    observed = observe_tensor(actual, case["outputs"])
    assert expected.dtype == torch.float32 and actual.shape == expected.shape
    tol = case["precision"]
    diff = (actual.float() - expected).abs()
    within = diff <= (tol["atol"] + tol["rtol"] * expected.abs())
    outside = int((~within).sum().item())
    return {"precision_ok": outside == 0, "outside": outside, "max_err": diff.max().item(),
            "elements": actual.numel(), "atol": tol["atol"], "rtol": tol["rtol"], "output": observed}


def measured_implementation(samples, precision):
    from probe_trace_utils import representative

    median, times, events = representative(samples)
    if not all(t > 0 for t in times):
        raise RuntimeError("Kineto did not attribute device activity to every invocation")
    kernels = []
    for event in events:
        args = event["details"]
        kernels.append({
            "name": event["name"], "start_us": event["start_us"], "duration_us": event["duration_us"],
            "grid": args.get("grid"), "block": args.get("block"), "stream": args.get("stream"),
            "registers_per_thread": args.get("registers per thread"),
            "shared_memory_bytes": args.get("shared memory"), "occupancy_pct": args.get("est. achieved occupancy %"),
        })
    return {**precision, "median_us": median, "all_samples_us": times, "kernel_count": len(kernels), "kernels": kernels}


def load_maca(library_path):
    lib = ctypes.CDLL(str(Path(library_path).resolve()))
    lib.ks_launch.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 7
    lib.ks_launch.restype = ctypes.c_int
    return lib


def compile_maca():
    gcc_major = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    library = Path.cwd() / "round2.so"
    subprocess.run(["mxcc", f"-gcc-version={gcc_major}", "-x", "maca", "-offload-arch=xcore1002",
                    "-O3", "-std=c++17", "-ffp-contract=off", "-fPIC", "-shared",
                    str(Path(__file__).with_suffix(".cu")), "-lmcruntime", "-o", library], check=True)
    return library


def launch_schedule(op, case):
    # Entries are independently checked against the concrete kernel's tiling.
    # A future replan can change the model without silently relabeling old code.
    pred = (case["compute_only_plan"] if op == 18 else case)["dim1_predictor"]
    modeled = [r for r in pred["modeled_launch_geometry"] if r["kind"] != "collective"]
    tiles = dict(pred["strategy"]["tile_sizes"])
    expected_tiles = {
        1: {"P0_384": 1, "P1_3072": 1024},
        2: {"P0_256": 1, "P1_32": 32, "P2_128": 64, "R2_128": 128},
        3: {"P0_384": 1, "P1_2048": 1024, "R1_6": 6},
        4: {"M0_1": 1, "N1_4608": 32, "K2_3584": 256},
        5: {"M0_5": 5, "N1_3584": 16, "K2_3584": 128},
        6: {"AB0_8": 1, "AB1_32": 8, "AQ0_1": 1, "AV1_128": 32, "AK2_1536": 32},
        7: {"columns": 64}, 18: {"rows": 1, "columns": 3584},
    }
    for name, size in expected_tiles.get(op - 10 if op in (13, 14, 15) else op, {}).items():
        assert tiles[name] == size, (case["case_id"], name, size, tiles)
    kernels = {
        1: [("gated_gelu", [1152, 1, 1], 128)], 11: [("gated_gelu", [1152, 1, 1], 128)],
        2: [("qknorm_rope", [256, 1, 1], 512)],
        3: [("moe_combine", [384, 2048 // tiles.get("P2_2048", 512), 1], 128)],
        13: [("moe_combine", [384, 4, 1], 128)],
        4: [("decode_gemv", [144, 1, 1], 512)],
        5: [("skinny_mma" if modeled[0]["block_threads"] == 256 else "skinny_gemm_compensated",
             [224, 1, 1], modeled[0]["block_threads"])],
        15: [("skinny_gemm_compensated", [224, 1, 1], 512)],
        6: [("splitkv_main", [512, 1, 1], 512), ("splitkv_combine", [1024, 1, 1], 64)],
        7: [("router_topk", [128, 1, 1], 64)],
        8: [("cast_weights", [14, 1, 1], 256), ("tiled_row_norm", [2, 1, 1], 512)],
        18: [("row_norm", [512, 1, 1], 512)],
    }[op]
    if op == 5:
        assert modeled[0]["block_threads"] in (256, 512)
    if op == 3:
        assert tiles["P2_2048"] in (512, 1024)
    if op == 6:
        assert pred["strategy"]["split_k"] == 4
    if op not in (13, 15):
        assert [(math.prod(g), b) for _, g, b in kernels] == [
            (r["grid_blocks"], r["block_threads"]) for r in modeled], (op, kernels, modeled)
    return kernels


def maca_callable(op, case, inputs, lib):
    schedule = launch_schedule(op, case)
    out = torch.empty(case["outputs"]["shape"], dtype=torch_dtype(case["outputs"]["dtype"]), device="cuda")
    workspace = None
    if op == 6:
        split = case["dim1_predictor"]["stages"][0]["matrix_loop"]["attention_issue"]["split_kv"]
        assert split["workspace_bytes"] == 557056
        workspace = torch.empty(split["workspace_bytes"] // 4, device="cuda", dtype=torch.float32)
    elif op == 8:
        workspace = torch.empty_like(inputs["w"], dtype=torch.float32)
    pointers = [t.data_ptr() for t in inputs.values()] + [None] * (4 - len(inputs))
    stream = torch.cuda.current_stream().cuda_stream
    def run():
        for stage, (_, (gx, gy, _), threads) in enumerate(schedule):
            status = lib.ks_launch(op, stage, gx, gy, threads, *pointers, out.data_ptr(),
                                   workspace.data_ptr() if workspace is not None else None, stream)
            if status:
                raise RuntimeError(f"{case['case_id']} MACA stage {stage} returned {status}")
        return out
    return run, schedule


def geometry_lock(case, schedule, samples):
    pred = case["dim1_predictor"]
    rows = []
    for stage, (symbol, grid, block) in enumerate(schedule):
        events = [inv[stage] for inv in samples if len(inv) == len(schedule)]
        observed = events[0]["details"] if events else {}
        matches = len(events) == len(samples) and all(
            symbol in e["name"] and e["details"].get("grid") == grid and
            e["details"].get("block") == [block, 1, 1] for e in events)
        rows.append({"kernel": symbol, "predicted_grid": math.prod(grid), "predicted_block": block,
                     "predicted_grid_xyz": grid, "launched_grid_xyz": observed.get("grid"),
                     "launched_block_xyz": observed.get("block"), "exact_match": matches})
    first = rows[0]
    return {**first, "launched_grid": math.prod(first["launched_grid_xyz"] or [0]),
            "launched_block": math.prod(first["launched_block_xyz"] or [0]),
            "vector_width_bytes": pred["strategy"]["vector_width_bytes"], "tile_sizes": pred["strategy"]["tile_sizes"],
            "launches": rows, "samples_checked": len(samples), "exact_match": all(r["exact_match"] for r in rows),
            "source": "Kineto kernel symbol, grid and block for every invocation"}


def allocate_inputs(case):
    tensors = {}
    for name, spec in case["inputs"].items():
        shape = spec["shape"]
        if name == "q" and len(shape) == 3:
            value = torch.randn((256, 48, 128), device="cuda", dtype=torch.bfloat16)[:, :32, :]
        else:
            value = torch.randn(shape, device="cuda", dtype=torch_dtype(spec["dtype"]))
        tensors[name] = value
    return tensors


def attention_math(q, k, v):
    # Keep K/V grouped: no materialized replication of heads.
    batch, heads, _, width = q.shape
    groups = k.shape[1]
    query = q.reshape(batch, groups, heads // groups, width).float()
    logits = (query @ k.float().transpose(-1, -2)) * (width ** -0.5)
    return (logits.softmax(dim=-1) @ v.float()).reshape(q.shape)


def round_fp64_to_bf16(value):
    """Return a binary64 value exactly equal to correctly rounded BF16 (single round, ties even)."""
    import math

    if not math.isfinite(value) or value == 0:
        return value
    magnitude = abs(value)
    if magnitude >= 2.0**128 - 2.0**119:
        return math.copysign(math.inf, value)
    exponent = math.frexp(magnitude)[1]
    step = math.ldexp(1.0, max(-133, exponent - 8))
    return math.copysign(round(magnitude / step) * step, value)


def op05_round_bf16_cpu(tensor):
    import torch

    values = [round_fp64_to_bf16(float(value)) for value in tensor.reshape(-1).tolist()]
    return torch.tensor(values, dtype=torch.float64).reshape(tensor.shape)


def op05_dot_reference(inputs):
    x, w, bias, residual = (inputs[key].detach().cpu().double() for key in ("x", "w", "bias", "res"))
    dot = x @ w.T
    return dot, bias, residual


def op05_exact_reference(inputs):
    """CPU binary64 dot with one direct BF16 rounding at the source's visible linear boundary."""
    dot, bias, residual = op05_dot_reference(inputs)
    linear = op05_round_bf16_cpu(dot + bias).float()
    return (linear + residual.float()).to(inputs["x"].device)


def op05_nearest_midpoint(value):
    """Nearest rounding boundary in BF16, including the asymmetric spacing at binade boundaries."""
    import math

    magnitude = abs(value)
    rounded = round_fp64_to_bf16(magnitude)
    exponent = math.frexp(rounded)[1]
    up_step = math.ldexp(1.0, max(-133, exponent - 8)) if rounded else 2.0**-133
    down_step = up_step
    if rounded > 2.0**-126 and math.frexp(rounded)[0] == .5:
        down_step *= .5
    upper = rounded + up_step / 2
    lower = rounded - down_step / 2
    midpoint = min((lower, upper), key=lambda boundary: abs(boundary - magnitude))
    return math.copysign(abs(midpoint), value)


def diagnose_op05_rounding(case, inputs, outputs):
    """Read-only full-array comparison for the exact inputs and outputs used in the benchmark."""
    import math
    import torch

    dot, bias, residual = op05_dot_reference(inputs)
    dot_bias = dot + bias
    rounded = op05_round_bf16_cpu
    ideal = rounded(dot_bias)
    references = {
        "f64_dot_bias_direct_bf16": ideal,
        "f64_dot_bias_via_f32_bf16": rounded(dot_bias.float().double()),
        "f64_dot_via_f32_add_bias_f32_then_bf16": rounded((dot.float() + bias.float()).double()),
        "bf16_dot_then_bf16_bias_add": rounded(rounded(dot) + bias),
        "no_intermediate_bf16": dot_bias,
    }
    expected = (ideal.float() + residual.float()).double()
    final = {name: rounded((linear.float() + residual.float()).double()) for name, linear in references.items()}
    # Keep the vendor's actual FP64-to-BF16 cast path as a separately observed conversion.
    target = inputs["x"].device
    observed_cast = dot_bias.to(target).bfloat16().cpu().double()
    device_dot_bias = torch.nn.functional.linear(inputs["x"].double(), inputs["w"].double(),
                                                 inputs["bias"].double())
    vendor_reference = device_dot_bias.bfloat16().cpu().double()
    device_dot_bias = device_dot_bias.cpu().double()
    device_linear = torch.nn.functional.linear(inputs["x"], inputs["w"], inputs["bias"]).detach().cpu().double()
    cast_diff = observed_cast != ideal
    result = {
        "reference": "CPU FP64 dot+bias, scalar single-round BF16 ties-even, then FP32 residual addition",
        "torch_matmul_precision": torch.get_float32_matmul_precision(),
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_bf16_reduced_precision_reduction": bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
        "tf32_input_facts": "Original BF16 values are exactly representable in TF32. This CPU FP64 oracle bypasses CUDA's FP32 math mode.",
        "device_fp64_cast_vs_single_bf16_round": int(cast_diff.sum()),
        "device_fp64_dot_bias_max_abs_vs_cpu": float((device_dot_bias - dot_bias).abs().max()),
        "original_device_reference_linear_vs_single_cpu_round": int((vendor_reference != ideal).sum()),
        "eager_linear_vs_correctly_rounded_dot_bias": int((device_linear != ideal).sum()),
        "f32_then_bf16_vs_single_bf16_round": int((references["f64_dot_bias_via_f32_bf16"] != ideal).sum()),
        "implementations": {},
    }
    # Only these two diagnostic matmuls use FP32 inputs. The measured BF16 calls stay as captured.
    modes = {}
    saved_precision = torch.get_float32_matmul_precision()
    x32, w32, b32 = (inputs[key].float() for key in ("x", "w", "bias"))
    try:
        for flag in (False, True):
            torch.backends.cuda.matmul.allow_tf32 = flag
            modes[flag] = torch.nn.functional.linear(x32, w32, b32).cpu().double()
    finally:
        torch.set_float32_matmul_precision(saved_precision)
    result["fp32_replay_tf32"] = {
        "fp32_outputs_changed_by_tf32_flag": int((modes[True] != modes[False]).sum()),
        "max_abs_output_change": float((modes[False] - modes[True]).abs().max()),
        "bf16_linear_mismatches_vs_ideal": {str(flag): int((rounded(v) != ideal).sum())
                                            for flag, v in modes.items()},
    }
    tolerance = case["precision"]
    for name, tensor in outputs.items():
        actual = tensor.detach().cpu().double()
        failures = (actual - expected).abs() > tolerance["atol"] + tolerance["rtol"] * expected.abs()
        ij = failures.nonzero().tolist()
        report = {
            "outside": len(ij), "outside_examples": [], "elements": actual.numel(),
            "output_bitwise_mismatches_by_reference": {
                variant: int((actual != value).sum()) for variant, value in final.items()
            },
        }
        for m, n in ij[:8]:
            value = dot_bias[m, n].item()
            midpoint = op05_nearest_midpoint(value)
            ulp32 = math.ldexp(1.0, max(-149, math.frexp(abs(midpoint))[1] - 24))
            report["outside_examples"].append({
                "index": [m, n], "dot64": dot[m, n].item(), "bias": bias[n].item(),
                "residual": residual[m, n].item(), "dot_bias_f64": value, "bf16_midpoint": midpoint,
                "signed_distance_to_midpoint_fp32_ulps": (value - midpoint) / ulp32,
                "correct_linear_bf16": ideal[m, n].item(), "actual_eager_linear_bf16": device_linear[m, n].item(),
                "expected_before_final_round": expected[m, n].item(), "actual": actual[m, n].item(),
                "output_by_reference": {variant: v[m, n].item() for variant, v in final.items()},
            })
        result["implementations"][name] = report
    return result


def fp32_reference(op, inputs, source):
    values = list(inputs.values())
    if op == 5:
        return op05_exact_reference(inputs)
    if op == 6:
        return attention_math(*values)
    if op == 4:
        return F.linear(*(v.double() for v in values)).float()
    return source(*(v.float() for v in values))


def baseline_calls(op, source, inputs):
    values = list(inputs.values())
    def native_rope(q, cos, sin, w):
        h = F.rms_norm(q.float(), (128,), w.float(), 1e-6)
        left, right = h.chunk(2, dim=-1)
        return torch.addcmul(h * cos.float(), torch.cat((-right, left), -1), sin.float()).to(q.dtype)
    natives = {
        1: lambda x, gate, res: torch.addcmul(res.float(), F.gelu(gate.float(), approximate="tanh"), x.float()).to(x.dtype),
        2: native_rope,
        3: lambda x, logits: torch.bmm(logits.float().softmax(-1).unsqueeze(1), x.float()).squeeze(1).to(x.dtype),
        4: F.linear, 5: source, 6: source,
        7: lambda logits: torch.topk(logits.float().softmax(-1), 6, dim=-1).values,
    }
    eager = (lambda: attention_math(*values).to(values[0].dtype)) if op == 6 else lambda: source(*values)
    # This vendor F.sdpa wrapper calls flash_sdp_enabled() in Python, which
    # Dynamo rejects in fullgraph. Compile the ATen entry used by its math path.
    def aten_gqa(q, k, v):
        return torch.ops.aten.scaled_dot_product_attention.default(q, k, v, enable_gqa=True)

    opts = {"emulate_precision_casts": True, "pattern_matcher": False} if op == 5 else None
    compiled = torch.compile(aten_gqa if op == 6 else source, fullgraph=True, backend="inductor", options=opts)
    return {"pytorch_eager": eager, "pytorch_native_opt": lambda: natives[op](*values),
            "torch_compile_inductor": lambda: compiled(*values)}


def capture_single(op, case, lib, cache):
    from probe_trace_utils import profile
    source = globals()[case["case_id"]]
    assert inspect.getsource(source).strip() == case["code"]
    torch.manual_seed(42)
    inputs = allocate_inputs(case)
    observed = {name: observe_tensor(t, case["inputs"][name]) for name, t in inputs.items()}
    ref = fp32_reference(op, inputs, source)
    calls = baseline_calls(op, source, inputs)
    calls["strategy_maca"], schedule = maca_callable(op, case, inputs, lib)
    comparison = {1: ("maca_scalar_tanhf", 11), 3: ("maca_requested_col512", 13), 
                  5: ("maca_requested_512", 15)}.get(op)
    if comparison:
        name, variant = comparison
        calls[name], requested = maca_callable(variant, case, inputs, lib)
    outputs = {name: run() for name, run in calls.items()}
    precision = {name: compare_output(value, ref, case) for name, value in outputs.items()}
    extra = {"rounding_diagnostics": diagnose_op05_rounding(case, inputs, outputs)} if op == 5 else {}
    samples = profile(calls, repeats=15, prepare=lambda: cache.add_(1))
    timings = {name: measured_implementation(samples[name], precision[name]) for name in calls}
    if comparison:
        requested_lock = geometry_lock(case, requested, samples[name])
        requested_lock["source"] = "Task-requested launch vs Kineto; independent of predictor selection"
        timings[name]["requested_geometry"] = requested_lock
    if op == 4:
        timings["pytorch_native_opt"]["source"] = "F.linear(x, w), the same native projection called by eager"
    if op == 5:
        timings["torch_compile_inductor"]["compiler_options"] = {"emulate_precision_casts": True, "pattern_matcher": False}
    if op == 6:
        timings["torch_compile_inductor"]["compiled_source"] = "torch.ops.aten.scaled_dot_product_attention.default(q, k, v, enable_gqa=True)"
        timings["pytorch_eager"]["source"] = "grouped FP32 QK matmul, softmax, PV matmul, BF16 output"
    dim3 = timings.pop("strategy_maca")
    prediction = case["dim1_predictor"]
    dim3["geometry_lock"] = geometry_lock(case, schedule, samples["strategy_maca"])
    details = {
        1: "SFU __expf tanh identity; MACA BF16 round-to-nearest-even output",
        2: "32 register-resident heads/CTA in 16-lane groups; lane-xor half rotation",
        3: "Two wave64 workers reduce three routes each; only one publishes shared partials",
        4: "Requested uint4 cooperative SIMT K reduction at the selected grid, block and tiles; the predictor prices MMA/BSM",
        5: "Four-stage BSM panels, BF16 MMA with four product groups and compensated FP32 carry for bias rounding; the predictor prices a single MMA carry",
        6: "Two-stage BSM K/V panels; a second BF16 probability component per PV fragment preserves FP32 precision near cancellation",
        7: "Four 16-lane subgroups per wave, using the effective grid in the row-topk service",
    }
    dim3["implementation"] = details[op]
    dim3["ape_vs_pred_pct"] = 100 * abs(prediction["predicted_us"] - dim3["median_us"]) / dim3["median_us"]
    dim3["effective_io_bw_gbs"] = prediction["total_hbm_bytes"] / (1000 * dim3["median_us"])
    return {**case, **extra, "observed_inputs": observed, "dim2_existing_pytorch": {"implementations": timings},
            "dim3_strategy_maca": dim3, "precision_ok": all(p["precision_ok"] for p in precision.values())}


def emit_row(row):
    cid = row["case_id"]
    with gzip.open(f"case_{cid}.json.gz", "wt", encoding="utf-8") as out:
        json.dump(row, out, allow_nan=False)
    maca = row["dim3_strategy_maca"]
    print(f"{cid}: {maca['median_us']:.3f} us, precision={row['precision_ok']}, "
          f"geometry={maca['geometry_lock']['exact_match']}", flush=True)


def container_capture(mode, cases):
    global torch, F
    bdfs = os.environ["ROUND2_PCI"].split(",")
    actual = tp2_visible_bdfs(bdfs)
    import torch
    import torch.nn.functional as F
    plan = json.loads(Path("plan_round2.json").read_bytes())
    library = Path.cwd() / "round2.so"
    if not library.exists():
        compile_maca()
    if mode == "_tp2":
        emit_row(capture_tp2(plan["cases"][7], bdfs=bdfs, library_path=library))
        return
    lib = load_maca(library)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    write_json(Path("single_meta.json"), dict(
        physical_pci=bdfs[0], logical_gpu_0_pci=actual[0], hostname=socket.gethostname(),
        device=torch.cuda.get_device_name(0), torch_version=torch.__version__))
    cache = torch.zeros(64 * 1024 * 1024 // 4, device="cuda", dtype=torch.int32)
    with torch.inference_mode():
        errors = []
        for op in cases:
            try:
                emit_row(capture_single(op, plan["cases"][op-1], lib, cache))
            except Exception as exc:
                import traceback
                traceback.print_exc()
                errors.append(f"op{op:02d}: {exc}")
        if errors:
            raise RuntimeError("\n".join(errors))



def tp2_visible_bdfs(expected):
    """Query runtime device enumeration before either worker creates a Torch GPU context."""
    rt = ctypes.CDLL("/opt/maca/lib/libmcruntime.so")
    count = ctypes.c_int()
    if rt.mcGetDeviceCount(ctypes.byref(count)) != 0 or count.value != len(expected):
        raise RuntimeError(f"Expected {len(expected)} visible MACA devices, found {count.value}")
    actual = []
    for logical, physical in enumerate(expected):
        bus = ctypes.create_string_buffer(64)
        if rt.mcDeviceGetPCIBusId(bus, len(bus), logical) != 0:
            raise RuntimeError(f"Cannot read logical device {logical} PCI BDF")
        bdf = bus.value.decode().lower()
        def pci_numbers(value):
            return tuple(int(field, 16) for field in re.split(r"[:.]", value))
        if pci_numbers(bdf) != pci_numbers(physical):
            raise RuntimeError(f"Logical device {logical} maps to {bdf}, expected {physical}")
        actual.append(bdf)
    return actual


def tp2_inputs_and_reference(case, rank):
    """Generate both ranks' source values on CPU without consulting the collective result."""
    shape = tuple(case["inputs"]["x"]["shape"])
    def draw(dims, seed):
        g = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randn(dims, generator=g, dtype=torch.float32).bfloat16()

    contributions = [draw(shape, 8100 + r) for r in range(2)]
    residual = draw(shape, 8200 + rank)
    weight = draw((shape[-1],), 8300)
    # SUM writes back into BF16 x. Use that stored value as the input to the FP32 residual path.
    reduced = (contributions[0].double() + contributions[1].double()).bfloat16()
    h = reduced.double() + residual.double()
    normalized = h / (h.square().mean(-1, keepdim=True) + 1e-6).sqrt()
    reference = (normalized * weight.double()).float()
    inputs = {"x": contributions[rank].cuda(), "res": residual.cuda(), "w": weight.cuda()}
    return inputs, reduced.cuda(), reference.cuda()


def tp2_tensor_record(tensor, spec):
    return {
        **observe_tensor(tensor, spec), "role": spec["role"], "address": hex(tensor.data_ptr()),
        "storage_nbytes": tensor.untyped_storage().nbytes(), "pointer_mod_128": tensor.data_ptr() % 128,
    }


def tp2_callable(name, case, inputs, lib):
    x, res, w = (inputs[key] for key in ("x", "res", "w"))
    if name == "pytorch_eager":
        eager = globals()[case["case_id"]]
        return lambda: eager(x, res, w), []
    if name == "pytorch_native_opt":
        def native():
            dist.all_reduce(x)
            h = x.float() + res.float()
            return F.rms_norm(h, (h.shape[-1],), weight=w.float(), eps=1e-6).to(x.dtype)
        return native, []
    op = {"strategy_maca": 8, "maca_row_norm_512": 18}[name]
    compute, launches = maca_callable(op, case, inputs, lib)
    def with_collective():
        dist.all_reduce(x)
        return compute()
    return with_collective, launches


def tp2_trace_samples(trace_events, tags):
    """Each synchronized rank-0 marker encloses all device streams for exactly one call."""
    markers = {event["name"]: event for event in trace_events
               if event.get("cat") == "user_annotation" and event.get("ph") == "X"}
    device_events = sorted((e for e in trace_events if e.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"}
                            and e.get("ph") == "X"), key=lambda e: e["ts"])
    samples = {}
    for name, keys in tags.items():
        invocations = []
        for key in keys:
            marker = markers[key]
            begin, end = marker["ts"], marker["ts"] + marker["dur"]
            events = [e for e in device_events if begin <= e["ts"] and e["ts"] + e["dur"] <= end]
            converted = [{"name": e["name"], "start_us": e["ts"] - events[0]["ts"],
                          "duration_us": e["dur"], "details": {**e.get("args", {}), "kind": e["cat"],
                                                              "timestamp_us": e["ts"]}}
                         for e in events]
            if not any(tp2_is_collective(e) for e in converted):
                raise RuntimeError(f"{key}: Kineto did not record the AllReduce kernel")
            if not any(e["details"]["kind"] == "kernel" and not tp2_is_collective(e) for e in converted):
                raise RuntimeError(f"{key}: Kineto did not record the RMSNorm compute path")
            invocations.append(converted)
        samples[name] = invocations
    return samples


def tp2_is_collective(event):
    return event["details"]["kind"] == "kernel" and re.search("all.?reduce", event["name"], re.I) is not None


def tp2_measure_rank(rank, case, bdfs, lib, raw_dir, repeats, host_barrier):
    from contextlib import nullcontext
    from statistics import median
    import shutil

    names = ["pytorch_eager", "pytorch_native_opt", "strategy_maca", "maca_row_norm_512"]
    inputs, reduced, reference = tp2_inputs_and_reference(case, rank)
    x0 = inputs["x"].clone()
    layout = {key: tp2_tensor_record(value, case["inputs"][key]) for key, value in inputs.items()}
    observed_outputs, checks = {}, {}
    for name in names:
        run, _ = tp2_callable(name, case, inputs, lib)
        for _ in range(4):
            inputs["x"].copy_(x0)
            run()
        inputs["x"].copy_(x0)
        output = run()
        checks[name] = compare_output(output, reference, case)
        outside = int((inputs["x"] != reduced).sum().item())
        checks[name].update(inout_mismatches=outside, inout_elements=reduced.numel(),
                            inout_max_abs_err=(inputs["x"].float() - reduced.float()).abs().max().item())
        checks[name]["precision_ok"] = checks[name]["precision_ok"] and outside == 0
        observed_outputs[name] = tp2_tensor_record(output, case["outputs"])

    # Allocate independent inout storage for every measured invocation. No reset copy is traced.
    schedule = []
    launch_groups = {}
    tags = {name: [] for name in names}
    for index in range(repeats):
        first = index % len(names)
        for name in names[first:] + names[:first]:
            fresh = {**inputs, "x": x0.clone()}
            run, sample_launches = tp2_callable(name, case, fresh, lib)
            tag = f"tp2_{name}_{index}"
            tags[name].append(tag)
            schedule.append((tag, fresh, run))
            if sample_launches:
                launch_groups[name] = sample_launches

    cache = torch.zeros(64 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    capture = torch.profiler.profile(activities=activities) if rank == 0 else nullcontext()
    with capture as profiler:
        for tag, _, run in schedule:
            cache.add_(1)
            torch.cuda.synchronize()
            # Synchronization before closing the marker includes launches on the MCCL stream
            # even when Kineto records their runtime call on a separate host thread.
            marker = torch.profiler.record_function(tag) if rank == 0 else nullcontext()
            with marker:
                host_barrier.wait()
                run()
                torch.cuda.synchronize()
    rank_record = {"rank": rank, "logical_device": rank, "physical_pci": bdfs[rank],
                   "device_name": torch.cuda.get_device_name(rank), "inputs": layout,
                   "outputs": observed_outputs, "checks": checks, "x_seed": 8100 + rank,
                   "res_seed": 8200 + rank, "weight_seed": 8300}
    write_json(raw_dir / f"rank{rank}-tensors.json", rank_record)
    if rank == 1:
        return
    with tempfile.TemporaryDirectory(dir=raw_dir) as tmp:
        uncompressed = Path(tmp) / "rank0.json"
        profiler.export_chrome_trace(str(uncompressed))
        with uncompressed.open("rb") as source, gzip.open(raw_dir / "rank0.json.gz", "wb") as target:
            shutil.copyfileobj(source, target)
        samples = tp2_trace_samples(json.loads(uncompressed.read_bytes())["traceEvents"], tags)
    results = {}
    for name, invocations in samples.items():
        row = measured_implementation(invocations, checks[name])
        row["collective_samples_us"] = [sum(e["duration_us"] for e in sample if tp2_is_collective(e))
                                        for sample in invocations]
        row["noncollective_samples_us"] = [sum(e["duration_us"] for e in sample if not tp2_is_collective(e))
                                           for sample in invocations]
        row["collective_median_us"] = median(row["collective_samples_us"])
        row["collective_geometry_by_sample"] = [
            [{"name": e["name"], "grid": e["details"].get("grid"), "block": e["details"].get("block"),
              "stream": e["details"].get("stream"), "duration_us": e["duration_us"]}
             for e in sample if tp2_is_collective(e)] for sample in invocations
        ]
        if name in launch_groups:
            compute_samples = [[e for e in sample if e["details"]["kind"] == "kernel" and not tp2_is_collective(e)]
                               for sample in invocations]
            compute_plan = case["compute_only_plan"] if name == "maca_row_norm_512" else case
            row["geometry_lock"] = geometry_lock(compute_plan, launch_groups[name], compute_samples)
            row["geometry_scope"] = "MACA compute kernels; MCCL-selected geometry recorded per iteration"
            row["compute_samples_us"] = [sum(e["duration_us"] for e in sample) for sample in compute_samples]
            row["compute_median_us"] = median(row["compute_samples_us"])
            if name == "maca_row_norm_512":
                predicted = compute_plan["dim1_predictor"]["predicted_us"]
                measured = row["compute_median_us"]
                row["compute_only_predicted_us"] = predicted
                row["compute_only_ape_pct"] = 100 * abs(predicted - measured) / measured
        results[name] = row
    write_json(raw_dir / "rank0-timings.json", results)


def tp2_worker(rank, case, expected_bdfs, library_path, raw_dir, repeats, port, host_barrier):
    global torch, F, dist
    bdfs = tp2_visible_bdfs(expected_bdfs)
    import torch
    import torch.nn.functional as F
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    store = dist.TCPStore("127.0.0.1", port, None, False, use_libuv=False)
    dist.init_process_group(backend="nccl", store=store, world_size=2, rank=rank)
    try:
        with torch.inference_mode():
            tp2_measure_rank(rank, case, bdfs, load_maca(library_path), Path(raw_dir), repeats, host_barrier)
    finally:
        dist.destroy_process_group()


def capture_tp2(case, *, bdfs, library_path, raw_dir="raw_traces", repeats=15):
    """Run inside the container with two ordered visible devices and a precompiled MACA library."""
    import torch.distributed as distributed
    import torch.multiprocessing as mp

    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    # The parent owns the listener throughout the run. TCP rendezvous stays within this container.
    store = distributed.TCPStore("127.0.0.1", 0, None, True, wait_for_workers=False, use_libuv=False)
    barrier = mp.get_context("spawn").Barrier(2)
    mp.spawn(tp2_worker, nprocs=2, args=(case, bdfs, str(Path(library_path).resolve()),
                                         str(raw_dir.resolve()), repeats, store.port, barrier))
    ranks = [json.loads((raw_dir / f"rank{i}-tensors.json").read_bytes()) for i in range(2)]
    timings = json.loads((raw_dir / "rank0-timings.json").read_bytes())
    for name, measurement in timings.items():
        measurement["precision_by_rank"] = {str(r["rank"]): r["checks"][name] for r in ranks}
        measurement["precision_ok"] = all(r["checks"][name]["precision_ok"] for r in ranks)
    strategy = timings.pop("strategy_maca")
    pred = case["dim1_predictor"]
    strategy["ape_vs_pred_pct"] = 100 * abs(pred["predicted_us"] - strategy["median_us"]) / strategy["median_us"]
    strategy["effective_io_bw_gbs"] = pred["total_hbm_bytes"] / (1000 * strategy["median_us"])
    return {
        **case, "observed_inputs": ranks[0]["inputs"], "rank_evidence": ranks,
        "raw_trace": str(raw_dir / "rank0.json.gz"), "timing_rank": 0,
        "timing_scope": "Median sum of rank-0 device activities including the MCCL AllReduce and dependent compute; "
                        "rotating order, independent preinitialized inout storage, 64 MiB cache sweep on both ranks",
        "reference": "Independent seeded CPU BF16 contributions from both ranks, exact BF16 in-place SUM check, "
                     "CPU FP64 residual and RMSNorm then comparison with FP32 reference on each rank",
        "dim2_existing_pytorch": {"implementations": timings}, "dim3_strategy_maca": strategy,
        "precision_ok": all(r["precision_ok"] for record in ranks for r in record["checks"].values()),
    }



CONTAINER = "c550-probe-qwen-vllm-020"
HOST_STAGE = os.environ.get("C550_STAGE_ROOT", "/tmp") + "/tmp_ks_r2"
CONTAINER_STAGE = "/tmp/tmp_ks_r2"


def transport_cases(cases=None):
    if cases is None:
        return list(range(1, 9))
    if isinstance(cases, str):
        cases = cases.split(",")
    result = list(dict.fromkeys(int(value) for value in cases))
    if not result or any(value not in range(1, 9) for value in result):
        raise ValueError("Case numbers must be in 1..8")
    return result


def idle_c550s(count, evidence):
    def query(*args):
        return subprocess.check_output(["mx-smi", *args], text=True)

    def boards(raw):
        return re.findall(r"^\|\s*\d+\s+MetaX C550\s*\|\s*(\d+)\s+\w+\s*\|\s*(\S+)\s*\|\s*(\d+)%", raw, re.M)

    inventory = query()
    evidence.update(checked_utc=datetime.now(timezone.utc).isoformat(), process_table=inventory, checked_devices=[], selected=[])
    busy = {int(g) for g in re.findall(r"^\|\s*(\d+)\s+\d+\s+", inventory.split("| Process:", 1)[1], re.M)}
    inventory_boards = boards(inventory)
    if not inventory_boards:
        raise RuntimeError("mx-smi returned no C550 board rows")
    for gpu, pci, util in inventory_boards:
        if int(gpu) in busy or int(util):
            continue
        card = query("-i", gpu)
        evidence["checked_devices"].append({"gpu": int(gpu), "mx_smi": card})
        if (gpu, pci, "0") in boards(card) and "no process found" in card.split("| Process:", 1)[1].lower():
            evidence["selected"].append({"gpu": int(gpu), "physical_pci": pci})
        if len(evidence["selected"]) == count:
            break
    return evidence["selected"]


def run_on_node():
    cases = transport_cases(os.environ.get("ROUND2_CASES"))
    modes = [("_single", [n for n in cases if n < 8], 1), ("_tp2", [n for n in cases if n == 8], 2)]
    evidence, errors = {}, []
    scratch = CONTAINER_STAGE
    for mode, selected_cases, count in modes:
        if not selected_cases:
            continue
        record = {"cases": selected_cases}
        evidence[mode] = record
        try:
            devices = idle_c550s(count, record)
            if len(devices) < count:
                if mode == "_tp2":
                    text = f"Found {len(devices)} idle C550 device(s) immediately before TP2; 2 are required"
                    write_json(Path("skip_op08.json"), {"case_id": "r2_op08_tp2_allreduce_rmsnorm", "reason": text})
                    print(text, flush=True)
                    continue
                raise RuntimeError("No idle C550 available for single-GPU capture")

            indices = ",".join(str(card["gpu"]) for card in devices)
            bdfs = ",".join(card["physical_pci"] for card in devices)
            env = {
                "MACA_VISIBLE_DEVICES": indices, "CUDA_VISIBLE_DEVICES": indices, "ROUND2_PCI": bdfs,
                "ROUND2_CASES": ",".join(map(str, selected_cases)), "HOME": scratch + "/home",
                "TMPDIR": scratch + "/tmp", "TMP": scratch + "/tmp", "TEMP": scratch + "/tmp",
                "XDG_CACHE_HOME": scratch + "/cache", "TORCH_HOME": scratch + "/cache/torch",
                "TORCH_EXTENSIONS_DIR": scratch + "/cache/extensions", "TORCHINDUCTOR_CACHE_DIR": scratch + "/cache/inductor",
                "TRITON_HOME": scratch + "/cache", "TRITON_CACHE_DIR": scratch + "/cache/triton",
                "CUDA_CACHE_PATH": scratch + "/cache/cuda", "MPLCONFIGDIR": scratch + "/cache/mpl",
                "TORCHINDUCTOR_COMPILE_THREADS": "1", "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1",
            }
            cmd = ["docker", "exec", "-w", scratch]
            for key, value in env.items():
                cmd += ["-e", f"{key}={value}"]
            cmd += [CONTAINER, "sh", "-ec", 'export PATH="/opt/conda/bin:$PATH"; exec /opt/conda/bin/python3 -B "$1" "$2"',
                    "round2", Path(__file__).name, mode]
            write_json(Path("gpu_round2.json"), evidence)
            print(f"{mode} devices {indices} ({bdfs}), cases {env['ROUND2_CASES']}", flush=True)
            completed = subprocess.run(cmd)
            record["returncode"] = completed.returncode
            if completed.returncode:
                errors.append(f"{mode} exited {completed.returncode}")
        except (OSError, IndexError, RuntimeError, subprocess.SubprocessError) as exc:
            record["error"] = str(exc)
            errors.append(f"{mode}: {exc}")
        finally:
            write_json(Path("gpu_round2.json"), evidence)
    if errors:
        raise RuntimeError("\n".join(errors))


def unpack_capture(archive, attempt, cases):
    case_files = {f"case_{row['case_id']}.json.gz" for row in cases}
    accepted = case_files | {
        "capture.log", "gpu_round2.json", "skip_op08.json", "single_meta.json",
        "raw_traces/rank0.json.gz", "raw_traces/rank0-timings.json",
        "raw_traces/rank0-tensors.json", "raw_traces/rank1-tensors.json",
    }
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            name = member.name.removeprefix("./")
            if member.isfile() and name in accepted:
                target = attempt / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, target.open("wb") as dest:
                    shutil.copyfileobj(source, dest)


def assemble_round2(plan, chosen, attempt, transport, errors):
    result = OUT / "results_round2.json"
    previous = json.loads(result.read_bytes()) if result.exists() else {}
    prior = {row["case_id"]: row for row in previous.get("rows", [])}
    old_skips = {row["case_id"]: row for row in previous.get("skipped", [])}
    skip = attempt / "skip_op08.json"
    meta_file = attempt / "single_meta.json"
    meta = json.loads(meta_file.read_bytes()) if meta_file.exists() else {}
    rows, skipped = [], []
    for op, spec in enumerate(plan["cases"], 1):
        cid = spec["case_id"]
        if op in chosen:
            path = attempt / f"case_{cid}.json.gz"
            if not path.exists():
                if op == 8 and skip.exists():
                    skipped.append({**json.loads(skip.read_bytes()), "capture_run": attempt.name})
                else:
                    errors.append(f"{cid} produced no completed capture in {attempt.name}")
                continue
            try:
                with gzip.open(path, "rt", encoding="utf-8") as stream:
                    row = json.load(stream)
                if (row["case_id"] != cid or row["kernel_spec_sha256"] != spec["kernel_spec_sha256"] or
                        row["dim1_predictor"] != spec["dim1_predictor"]):
                    raise ValueError("returned case disagrees with the measured plan")
            except (ValueError, KeyError, EOFError, OSError) as exc:
                errors.append(f"{cid}: {exc}")
                continue
            relative = str(attempt.relative_to(OUT))
            row["capture_provenance"] = {"run": attempt.name, "raw_case": f"{relative}/{path.name}",
                                         "transport": f"{relative}/transport_round2.json",
                                         "source_sha256": transport["source_sha256"], "captured_utc": transport["started_utc"]}
            if op == 8:
                raw = attempt / "raw_traces/rank0.json.gz"
                if raw.is_file():
                    row["capture_provenance"]["rank0_trace"] = str(raw.relative_to(OUT))
                    (OUT / "raw_traces").mkdir(exist_ok=True)
                    shutil.copyfile(raw, OUT / "raw_traces/rank0.json.gz")
            rows.append(row)
        elif cid in prior:
            old = prior[cid]
            if old.get("kernel_spec_sha256") == spec["kernel_spec_sha256"] and old.get("dim1_predictor") == spec["dim1_predictor"]:
                rows.append(old)
        elif cid in old_skips:
            skipped.append(old_skips[cid])
    # Preserve the single-GPU environment for a TP2-only retry. Each row records its own capture run.
    if not meta and any(r["case_id"] != plan["cases"][-1]["case_id"] for r in rows):
        meta = {key: previous[key] for key in ("physical_pci", "logical_gpu_0_pci", "hostname", "device", "torch_version")
                if key in previous}
    payload = {**meta, "suite_id": "round2_3d", "profile_id": plan["profile_id"],
               "captured_utc": datetime.now(timezone.utc).isoformat(), "seed": 42,
               "reference": "Promoted FP32 outputs; linear includes its specified intermediate BF16 rounding; TP2 checks the BF16 inout sum separately on both ranks.",
               "timing_scope": "Median sum of Kineto device activity durations per invocation, 15 rotating rounds.",
               "capture_run": attempt.name, "requested_cases": chosen, "rows": rows, "skipped": skipped, "errors": errors}
    staged = attempt / "results_round2.json"
    write_json(staged, payload)
    temporary = staged.with_suffix(".json.tmp")
    shutil.copyfile(staged, temporary)
    temporary.replace(result)
    compressed = attempt / "results_round2.json.gz.tmp"
    with staged.open("rb") as source, gzip.open(compressed, "wb") as dest:
        shutil.copyfileobj(source, dest)
    compressed.replace(OUT / "results_round2.json.gz")
    return result


def evaluate_remote(cases=None):
    def fleet(*args):
        command = [sys.executable, str(ROOT / "work/vllm-c550/fleet.py"), "110", *map(str, args)]
        proc = subprocess.run(command, cwd=ROOT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if proc.returncode:
            raise RuntimeError(proc.stdout.strip() or f"fleet {args[0]} exited {proc.returncode}")
        return proc.stdout.strip()

    def host(cmd, timeout=120):
        return fleet("exec", cmd, "--timeout", timeout)

    def container(cmd):
        return shlex.join(["docker", "exec", CONTAINER, "sh", "-ec", cmd])

    chosen = transport_cases(cases)
    plan_file = OUT / "plan_round2.json"
    plan = json.loads(plan_file.read_bytes())
    started = datetime.now(timezone.utc)
    attempt = OUT / "attempts" / started.strftime("%Y%m%dT%H%M%S%fZ")
    attempt.mkdir(parents=True)
    script = Path(__file__).resolve()
    cu = script.with_suffix(".cu")
    transport = {"node": "110", "container": CONTAINER, "started_utc": started.isoformat(),
                 "requested_cases": chosen, "plan_sha256": hashlib.sha256(plan_file.read_bytes()).hexdigest(),
                 "source_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in (script, cu)}}
    errors = []
    h, c = HOST_STAGE, CONTAINER_STAGE
    host_owned = container_owned = False
    try:
        transport["du_before"] = host("du -sh /tmp")
        host(f"mkdir -m 700 {h}")
        host_owned = True
        host(container(f"mkdir -m 700 {c}"))
        container_owned = True
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            probe = Path(tmp) / "probe_trace_utils.py"
            probe.write_text((ROOT / "scripts/probe_trace_utils.py").read_text().replace(
                "from perf_modeler.c550_harness.operator_trace import", "from operator_trace import"), encoding="utf-8")
            fleet("put", h, script, cu, plan_file, probe, ROOT / "perf_modeler/c550_harness/operator_trace.py")
        host(f"docker cp {h}/. {CONTAINER}:{c}/ && " + container(f"cd {c} && mkdir -p home tmp cache raw_traces"))
        selection = ",".join(map(str, chosen))
        node = shlex.join(["env", "ROUND2_CASES=" + selection, "PYTHONDONTWRITEBYTECODE=1", "python3", "-B", script.name, "_node"])
        host(f"cd {h} && {node} >capture.log 2>&1", timeout=7200)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        errors.append(str(exc))
    finally:
        if host_owned:
            try:
                host(f"mkdir -p {h}/returned")
                if container_owned:
                    select = ("find . -maxdepth 1 -type f \\( -name 'case_*.json.gz' -o -name 'single_meta.json' \\) -print; "
                              "if test -d raw_traces; then find raw_traces -maxdepth 1 -type f -print; fi")
                    tarcmd = f"cd {c} && ( {select} ) | tar -cf - -T -"
                    host(f"cd {h} && " + container(tarcmd) + " > device.tar && tar -xf device.tar -C returned")
                host(f"cd {h} && for f in capture.log gpu_round2.json skip_op08.json; do "
                     'if test -f "$f"; then cp -- "$f" returned/; fi; done && tar -czf capture.tar.gz -C returned .')
                with tempfile.TemporaryDirectory(dir=OUT) as tmp:
                    archive = Path(tmp) / "capture.tar.gz"
                    fleet("get", f"{h}/capture.tar.gz", archive)
                    unpack_capture(archive, attempt, [plan["cases"][op - 1] for op in chosen])
            except (OSError, RuntimeError, tarfile.TarError) as exc:
                errors.append(f"collecting capture: {exc}")
        for owned, cmd, key in ((container_owned, container(f"rm -rf -- {c} && test ! -e {c}"), "container_scratch_removed"),
                                (host_owned, f"rm -rf -- {h} && test ! -e {h}", "host_scratch_removed")):
            if owned:
                try:
                    host(cmd)
                    transport[key] = True
                except (OSError, RuntimeError) as exc:
                    transport[key] = False
                    errors.append(f"{key}: {exc}")
        if "du_before" in transport:
            try:
                transport["du_after"] = host("du -sh /tmp")
            except (OSError, RuntimeError) as exc:
                errors.append(f"du after: {exc}")
        gpu = attempt / "gpu_round2.json"
        if gpu.is_file():
            transport["selection"] = json.loads(gpu.read_bytes())
        capture = attempt / "capture.log"
        if capture.is_file():
            print(capture.read_text(encoding="utf-8", errors="replace"), flush=True)
        result = assemble_round2(plan, chosen, attempt, transport, errors)
        transport["errors"] = errors
        write_json(attempt / "transport_round2.json", transport)
        write_json(OUT / "transport_round2.json", transport)
    if errors:
        raise RuntimeError(f"Round 2 capture {attempt.name} reported:\n" + "\n".join(errors))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "replan", "eval", "_node", "_single", "_tp2"))
    parser.add_argument("--cases", help="comma-separated 1-based case numbers for eval")
    args = parser.parse_args()
    if args.command in ("plan", "replan"):
        build_plan()
    elif args.command == "_node":
        run_on_node()
    elif args.command in ("_single", "_tp2"):
        selected = [int(n) for n in os.environ["ROUND2_CASES"].split(",")]
        container_capture(args.command, [n for n in selected if n != 8])
    else:
        if not (OUT / "plan_round2.json").exists():
            build_plan()
        path = evaluate_remote(args.cases)
        result = json.loads(path.read_bytes())
        checked = {SPECS[n - 1]["case_id"] for n in transport_cases(args.cases)}
        for row in result["rows"]:
            if row["case_id"] not in checked:
                continue
            assert row["dim3_strategy_maca"]["geometry_lock"]["exact_match"], row["case_id"]
            assert row["precision_ok"], f"{row['case_id']}: see per-implementation tolerances in {path}"


if __name__ == "__main__":
    main()
