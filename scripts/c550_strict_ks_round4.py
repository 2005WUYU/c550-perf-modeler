"""Round 4 strict KernelSpec planning and MACA benchmarks for the MetaX C550."""
import argparse
from collections import deque
import ctypes
from datetime import datetime, timezone
import gzip
import hashlib
import inspect
from itertools import cycle
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build/round4_3d"
PROFILE = ROOT / "profiles/c550_operator_profile.json"
FP32 = dict(min_mul_dtype="fp32", min_acc_dtype="fp32", atol=1e-5, rtol=0.005)
BF16 = dict(min_mul_dtype="bf16", min_acc_dtype="fp32", atol=1e-3, rtol=1.6e-2)


def r4_op01_gqa_decode_bsm(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)


def r4_op02_dit_adaln_zero_gate(x, scale, shift, gate, res):
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = ((xf - mean) * (xf - mean)).mean(dim=-1, keepdim=True)
    normed = (xf - mean) * torch.rsqrt(var + 1e-6)
    mod = normed * (1.0 + scale.float()) + shift.float()
    return (res.float() + gate.float() * F.silu(mod)).to(x.dtype)


def r4_op03_rec_gather_sum_ln(table, indices, w, b):
    gathered = table[indices]
    pooled = gathered.float().sum(dim=1)
    return F.layer_norm(pooled, (256,), w.float(), b.float(), 1e-5).to(table.dtype)


def r4_op04_tp2_allreduce_rmsnorm(x, res, w):
    dist.all_reduce(x)
    h = x.float() + res.float()
    inv = torch.rsqrt((h * h).mean(dim=-1, keepdim=True) + 1e-6)
    return (h * inv * w.float()).to(x.dtype)


def tensor(shape, role="input", dtype="bf16"):
    return {"role": role, "dtype": dtype, "shape": list(shape),
            "strides": [math.prod(shape[i + 1:]) for i in range(len(shape))],
            "alignment_bytes": 128, "storage": "hbm_default"}


def case(fn, archetype, inputs, output_shape, precision=FP32, deployment=None):
    spec = {"case_id": fn.__name__, "archetype": archetype,
            "shape_desc": ", ".join(f"{name}{t['shape']} {t['dtype']}" for name, t in inputs.items()),
            "code": inspect.getsource(fn).strip(), "inputs": inputs,
            "outputs": tensor(output_shape, "output"), "precision": precision}
    if deployment:
        spec["deployment"] = deployment
    return spec


def gqa_case(fn, batch, heads, length):
    q = tensor((batch, heads, 1, 128))
    kv = tensor((batch, 4, length, 128))
    return case(fn, f"GQA {heads // 4}:1 decode, context {length}", {"q": q, "k": kv, "v": kv}, q["shape"], BF16)


SPECS = [
    gqa_case(r4_op01_gqa_decode_bsm, 8, 32, 1536),
    case(r4_op02_dit_adaln_zero_gate, "DiT AdaLN-Zero modulation, SiLU and residual gate",
         {name: tensor((256, 1536)) for name in ("x", "scale", "shift", "gate", "res")}, (256, 1536)),
    case(r4_op03_rec_gather_sum_ln, "Embedding bag sum + LayerNorm",
         {"table": tensor((16384, 256), "weight"), "indices": tensor((512, 16), "index", "int64"),
          "w": tensor((256,), "weight"), "b": tensor((256,), "weight")}, (512, 256)),
    case(r4_op04_tp2_allreduce_rmsnorm, "TP2 AllReduce + residual RMSNorm",
         {"x": tensor((512, 3584), "inout"), "res": tensor((512, 3584)), "w": tensor((3584,), "weight")},
         (512, 3584), deployment={"world_size": 2}),
]


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def planned_kernel_geometry(selected):
    """Keep the launch-local strategy, including the BSM pipeline and reduction split."""
    stages = {stage["stage_id"]: stage for stage in selected["stages"]}

    def geometry(kind, ids, grid, threads, strategy, source):
        return {"kind": kind, "stages": list(ids), "grid_blocks": grid, "block_threads": threads,
                "tile_sizes": dict(strategy["tile_sizes"]), "split_k": strategy["split_k"],
                "pipeline_stages": strategy["pipeline_stages"], "movement_engine": strategy["movement_engine"],
                "source": source}

    def compute(ids, occupancy, strategy):
        for stage_id in ids:
            stage = stages[stage_id]
            issue = (stage.get("matrix_loop") or {}).get("attention_issue") or {}
            if issue.get("split_kv"):
                split = issue["split_kv"]
                return [geometry(kind, ids, split[kind]["grid_blocks"], split[kind]["block_threads"],
                                 strategy, "attention_issue.split_kv." + kind) for kind in ("partial", "combine")]
            wave = stage.get("wave_reduction") or {}
            if "effective_grid_blocks" in wave:
                return [geometry("compute", ids, wave["effective_grid_blocks"], strategy["block_threads"],
                                 strategy, "wave_reduction.effective_grid_blocks")]
        return [geometry("compute", ids, occupancy["grid_blocks"], strategy["block_threads"],
                         strategy, "selected occupancy")]

    if not selected["launches"]:
        return compute(list(stages), selected["occupancy"], selected["strategy"])
    launches = []
    for allocation in selected["launches"]:
        ids, strategy = allocation["stages"], allocation["strategy"]
        if all(stages[name]["comm_protocol"] for name in ids):
            launches.append(geometry("collective", ids, None, None, strategy, "MCCL dispatch"))
        else:
            launches.extend(compute(ids, allocation["occupancy"], strategy))
    return launches


def build_plan():
    from types import FunctionType

    sys.path.insert(0, str(ROOT))
    from perf_modeler.extractor.pytorch_extractor import SYMBOLIC_DIST, SYMBOLIC_F, SYMBOLIC_TORCH
    from perf_modeler.operator_entry import evaluate_function, evaluate_source
    from perf_modeler.schemas.profile_schema import HardwareProfile

    spec_dir = OUT / "kernel_specs"
    spec_dir.mkdir(parents=True, exist_ok=True)
    profile = HardwareProfile.load_json(str(PROFILE))
    symbolic_globals = {"torch": SYMBOLIC_TORCH, "F": SYMBOLIC_F, "dist": SYMBOLIC_DIST}
    rows = []
    for op, spec in enumerate(SPECS, 1):
        cid = spec["case_id"]
        options = dict(outputs=spec["outputs"], precision=spec["precision"], deployment=spec.get("deployment"),
                       profile=profile, include_kernel_spec=True)
        report = evaluate_source(spec["code"], spec["inputs"], **options)
        fn = FunctionType(globals()[cid].__code__, symbolic_globals, cid)
        callable_report = evaluate_function(fn, spec["inputs"], **options)
        kernel_spec, selected = report["kernel_spec"], report["selected"]
        assert callable_report["kernel_spec"] == kernel_spec and callable_report["selected"] == selected, cid
        actual = {t["name"]: t for t in kernel_spec["tensors"]}
        for name, contract in {**spec["inputs"], "out": spec["outputs"]}.items():
            t = actual[name]
            assert list(t["shape"]) == contract["shape"] and list(t["physical_strides"]) == contract["strides"], name
            assert all(t[k] == contract[k] for k in ("role", "dtype", "storage", "alignment_bytes")), name
        path = spec_dir / f"{cid}.json"
        write_json(path, kernel_spec)
        predictor = {**selected, "modeled_launch_geometry": planned_kernel_geometry(selected),
                     "predicted_us": report["device_body_us"], "reference_us": report["reference_us"],
                     "same_stream_us": report["optimal_us"], "body_scope": report["body_scope"],
                     "total_hbm_bytes": sum(stage["hbm_bytes"] for stage in selected["stages"])}
        row = {**spec, "kernel_spec_file": str(path.relative_to(ROOT)),
               "kernel_spec_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "dim1_predictor": predictor}
        schedule = launch_schedule(op, row)
        print(cid, predictor["predicted_us"], "us", [(s.kernel, s.grid, s.threads) for s in schedule], flush=True)
        rows.append(row)
    write_json(OUT / "plan_round4.json", {"profile_id": profile.profile_id, "cases": rows})


def torch_dtype(name):
    return {"bf16": torch.bfloat16, "fp32": torch.float32, "int64": torch.int64}[name]


def observe_tensor(t, spec):
    ptr = t.data_ptr()
    observed = dict(shape=list(t.shape), strides=list(t.stride()), dtype=str(t.dtype), device=str(t.device),
                    role=spec["role"], alignment_bytes=math.gcd(spec["alignment_bytes"], ptr),
                    pointer_mod_128=ptr % 128, address=hex(ptr), storage_offset=t.storage_offset(),
                    storage_nbytes=t.untyped_storage().nbytes())
    if (t.device.type != "cuda" or t.dtype != torch_dtype(spec["dtype"]) or
            observed["shape"] != spec["shape"] or observed["strides"] != spec["strides"] or
            ptr % spec["alignment_bytes"] != 0):
        raise ValueError(f"Tensor contract {spec} differs from observed {observed}")
    return observed


def compare_output(actual, expected, case):
    observed = observe_tensor(actual, case["outputs"])
    assert expected.dtype == torch.float32 and actual.shape == expected.shape
    tol = case["precision"]
    actual_fp32 = actual.float()
    diff = (actual_fp32 - expected).abs()
    allowed = tol["atol"] + tol["rtol"] * expected.abs()
    within = torch.isfinite(actual_fp32) & torch.isfinite(expected) & (diff <= allowed)
    outside = int((~within).sum().item())
    maximum = diff.max().item()
    failures = []
    if outside:
        for idx in (~within).nonzero()[:4].tolist():
            key = tuple(idx)
            values = [actual_fp32[key].item(), expected[key].item(), allowed[key].item()]
            failures.append({"index": idx, **dict(zip(("actual", "reference", "allowed_abs_err"),
                                [x if math.isfinite(x) else str(x) for x in values]))})
    return {"precision_ok": outside == 0, "outside": outside, "max_err": maximum if math.isfinite(maximum) else None,
            "mismatch_examples": failures,
            "elements": actual.numel(), "atol": tol["atol"], "rtol": tol["rtol"], "output": observed}


def measured_implementation(samples, precision):
    from probe_trace_utils import representative

    if len(samples) != 15 or not all(any(e["details"]["kind"] == "kernel" for e in s) for s in samples):
        raise RuntimeError("Expected 15 Kineto samples with device kernels for each implementation")
    median, times, events = representative(samples)
    if not all(math.isfinite(t) and t > 0 for t in times):
        raise RuntimeError("Kineto returned an invalid duration for an invocation")
    kernels = []
    for event in events:
        args = event["details"]
        kernels.append({
            "name": event["name"], "kind": args["kind"], "start_us": event["start_us"], "duration_us": event["duration_us"],
            "grid": args.get("grid"), "block": args.get("block"), "stream": args.get("stream"),
            "registers_per_thread": args.get("registers per thread"),
            "shared_memory_bytes": args.get("shared memory"), "occupancy_pct": args.get("est. achieved occupancy %"),
        })
    return {**precision, "median_us": median, "all_samples_us": times, "sample_count": len(times),
            "kernel_count": sum(e["kind"] == "kernel" for e in kernels), "kernels": kernels}


class Launch(ctypes.Structure):
    """Integer fields shared with the C entry point. The pointer arguments follow separately."""
    _fields_ = [(key, ctypes.c_int) for key in
                ("op", "stage", "gx", "gy", "threads", "tile", "depth", "stages", "splits", "heads", "row_tile", "use_bsm")]

    @property
    def grid(self):
        return [self.gx, self.gy, 1]


def launch_schedule(op, case):
    # The CUDA entry points implement one specialization per modeled launch.
    # Check its constants before dispatch so a different plan cannot be mislabeled.
    expected = {
        1: [("splitkv_main", 512, 512, 128, 32, 16, 8, 0, 1),
            ("splitkv_combine", 256, 64, 128, 32, 16, 8, 0, 1)],
        2: [("dit_adaln", 256, 512, 1536, 1536, 1, 0, 1, 0)],
        3: [("gather_pool_norm", 512, 256, 256, 16, 1, 0, 1, 0)],
        4: [("row_norm_resident", 512, 512, 0, 3584, 1, 0, 1, 0)],
    }
    schedule = []
    for geometry in case["dim1_predictor"]["modeled_launch_geometry"]:
        if geometry["kind"] == "collective":
            continue
        tiles = geometry["tile_sizes"]
        stage = tile = depth = heads = row_tile = 0
        if op == 1:
            heads, depth, tile = tiles["AB1_32"], tiles["AK2_1536"], tiles["AV1_128"]
            stage = int(geometry["kind"] == "combine")
            kernel = "splitkv_combine" if stage else "splitkv_main"
        elif op == 2:
            row_tile, tile = tiles["rows"], tiles["columns"]
            depth = tile
            kernel = "dit_adaln"
        elif op == 3:
            row_tile, depth, tile = tiles["P0_512"], tiles["P1_16"], tiles["P2_256"]
            kernel = "gather_pool_norm"
        else:
            stage = 1
            row_tile, depth = tiles["rows"], tiles["columns"]
            kernel = "row_norm_resident"
        launch = Launch(op, stage, geometry["grid_blocks"], 1, geometry["block_threads"], tile, depth,
                        geometry["pipeline_stages"], geometry["split_k"], heads, row_tile,
                        int(geometry["movement_engine"] == "bsm_direct"))
        launch.kernel, launch.modeled = kernel, geometry
        schedule.append(launch)
    specialization = [(s.kernel, s.gx, s.threads, s.tile, s.depth, s.splits, s.heads, s.row_tile, s.use_bsm)
                      for s in schedule]
    if specialization != expected[op] or any(s.stages != 1 for s in schedule):
        raise ValueError(f"{case['case_id']}: modeled launch differs from the compiled specialization: {specialization}")
    return schedule


def load_maca(path):
    lib = ctypes.CDLL(str(Path(path).resolve()))
    lib.ks_launch.argtypes = [ctypes.POINTER(Launch)] + [ctypes.c_void_p] * 8
    lib.ks_launch.restype = ctypes.c_int
    return lib


def compile_maca():
    gcc_major = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    library = Path.cwd() / "round4.so"
    subprocess.run(["mxcc", f"-gcc-version={gcc_major}", "-x", "maca", "-offload-arch=xcore1002",
                    "-O3", "-std=c++17", "-ffp-contract=off", "-fPIC", "-shared",
                    str(Path(__file__).with_suffix(".cu")), "-lmcruntime", "-o", library], check=True)
    return library


def maca_callable(op, case, inputs, lib, *, output_slots=1):
    schedule = launch_schedule(op, case)
    outputs = cycle([torch.empty(case["outputs"]["shape"], dtype=torch_dtype(case["outputs"]["dtype"]), device="cuda")
                     for _ in range(output_slots)])
    workspace = None
    if any(s.kernel == "splitkv_combine" for s in schedule):
        layout = next(st["matrix_loop"]["attention_issue"]["split_kv"] for st in case["dim1_predictor"]["stages"]
                      if (st.get("matrix_loop") or {}).get("attention_issue", {}).get("split_kv"))
        workspace = torch.empty(layout["workspace_bytes"] // 4, dtype=torch.float32, device="cuda")
    pointers = [t.data_ptr() for t in inputs.values()] + [None] * (5 - len(inputs))
    stream = torch.cuda.current_stream().cuda_stream

    def run():
        out = next(outputs)
        for s in schedule:
            status = lib.ks_launch(ctypes.byref(s), *pointers, out.data_ptr(),
                                   workspace.data_ptr() if workspace is not None else None, stream)
            if status:
                raise RuntimeError(f"{case['case_id']} {s.kernel} returned MACA status {status}")
        return out
    return run, schedule


def matches_kernel(launch, name):
    """Kineto demangles integer template arguments. Runtime arguments are recorded by the caller."""
    match = re.search(r"\b" + launch.kernel + r"(?:<([^>]+)>)?\s*\(", name)
    if not match:
        return False
    args = (match[1] or "").replace(" ", "").split(",") if match[1] else []
    if launch.kernel == "splitkv_combine":
        expected = [launch.tile, launch.splits]
    elif launch.kernel == "splitkv_main":
        expected = [launch.tile, launch.depth, launch.threads, launch.splits]
    else:
        expected = [launch.threads]
    return args == [str(value) for value in expected]


def geometry_lock(schedule, samples):
    rows = []
    for i, s in enumerate(schedule):
        events = [sample[i] for sample in samples if len(sample) == len(schedule)]
        observed = events[0]["details"] if events else {}
        matches = (len(events) == len(samples) == 15 and math.prod(s.grid) == s.modeled["grid_blocks"] and all(
            event["details"]["kind"] == "kernel" and matches_kernel(s, event["name"]) and event["details"].get("grid") == s.grid and
            event["details"].get("block") == [s.threads, 1, 1] for event in events))
        rows.append({"kernel": s.kernel, "predicted_grid": s.modeled["grid_blocks"], "predicted_block": s.threads,
                     "predicted_grid_xyz": s.grid, "launched_grid_xyz": observed.get("grid"),
                     "launched_block_xyz": observed.get("block"),
                     "observed_symbol": events[0]["name"] if events else None,
                     "tile_sizes": s.modeled["tile_sizes"],
                     "split_k": s.splits, "pipeline_stages": s.stages,
                     "movement_engine": s.modeled["movement_engine"], "exact_match": matches,
                     "runtime_arguments": {field: getattr(s, field) for field, _ in Launch._fields_}})
    return {**rows[0], "launched_grid": math.prod(rows[0]["launched_grid_xyz"] or [0]),
            "launched_block": math.prod(rows[0]["launched_block_xyz"] or [0]),
            "launches": rows, "samples_checked": len(samples), "exact_match": all(r["exact_match"] for r in rows),
            "observed_by_sample": [[{"symbol": e["name"], "kind": e["details"]["kind"],
                                     "grid": e["details"].get("grid"), "block": e["details"].get("block"),
                                     "stream": e["details"].get("stream"), "duration_us": e["duration_us"]}
                                    for e in invocation] for invocation in samples],
            "source": "Selected runtime arguments and Kineto template specialization, grid and block for each invocation"}


def allocate_inputs(case):
    inputs = {}
    for name, spec in case["inputs"].items():
        if spec["role"] == "index":
            inputs[name] = torch.randint(case["inputs"]["table"]["shape"][0], spec["shape"],
                                         device="cuda", dtype=torch.int64)
        else:
            inputs[name] = torch.randn(spec["shape"], dtype=torch_dtype(spec["dtype"]), device="cuda")
    return inputs


def attention_math(q, k, v):
    # Keep K/V grouped: no materialized replication of heads.
    batch, heads, _, width = q.shape
    groups = k.shape[1]
    query = q.reshape(batch, groups, heads // groups, width).float()
    logits = (query @ k.float().transpose(-1, -2)) * (width ** -0.5)
    return (logits.softmax(dim=-1) @ v.float()).reshape(q.shape)


def reference_output(op, source, inputs):
    if op == 1:
        return attention_math(*inputs.values())
    return source(*(v.float() if v.is_floating_point() else v for v in inputs.values()))


def baseline_calls(op, source, inputs):
    def aten_gqa(q, k, v):
        return torch.ops.aten.scaled_dot_product_attention.default(q, k, v, enable_gqa=True)

    def native_adaln(x, scale, shift, gate, res):
        norm = F.layer_norm(x.float(), (x.size(-1),), eps=1e-6)
        mod = norm * (1 + scale.float()) + shift.float()
        return (res.float() + gate.float() * F.silu(mod)).to(x.dtype)

    def native_bag(table, indices, w, b):
        bags = F.embedding(indices, table).sum(1, dtype=torch.float32)
        return F.layer_norm(bags, (table.size(-1),), w.float(), b.float(), 1e-5).to(table.dtype)

    values = list(inputs.values())
    eager = lambda: source(*values)
    if op == 1:
        native = lambda: attention_math(*values).to(values[0].dtype)
    elif op == 2:
        native = lambda: native_adaln(*values)
    elif op == 3:
        native = lambda: native_bag(*values)
    else:
        native = eager
    compiled = torch.compile(aten_gqa if op == 1 else source, fullgraph=True, backend="inductor")
    return {"pytorch_eager": eager, "pytorch_native_opt": native, "torch_compile_inductor": lambda: compiled(*values)}


def capture_single(op, case, lib, cache):
    from probe_trace_utils import profile

    source = globals()[case["case_id"]]
    assert inspect.getsource(source).strip() == case["code"]
    torch.manual_seed(42)
    inputs = allocate_inputs(case)
    observed = {name: observe_tensor(t, case["inputs"][name]) for name, t in inputs.items()}
    reference = reference_output(op, source, inputs)
    calls = baseline_calls(op, source, inputs)
    repeats = 15
    calls["strategy_maca"], schedule = maca_callable(op, case, inputs, lib, output_slots=repeats)
    # The final 15 calls are the profiled invocations. Retain their outputs without adding device copies to the markers.
    retained = {name: deque(maxlen=repeats) for name in calls}
    def retain(name, run):
        def measured():
            result = run()
            retained[name].append(result)
            return result
        return measured
    samples = profile({name: retain(name, run) for name, run in calls.items()}, repeats=repeats,
                      prepare=lambda: cache.add_(1))
    checks = {}
    for name, outputs in retained.items():
        per_sample = [compare_output(output, reference, case) for output in outputs]
        worst = max(per_sample, key=lambda c: (c["outside"], c["max_err"] or 0))
        checks[name] = {**worst, "precision_by_sample": per_sample}
    timings = {name: measured_implementation(samples[name], checks[name]) for name in calls}
    strategy = timings.pop("strategy_maca")
    strategy["geometry_lock"] = geometry_lock(schedule, samples["strategy_maca"])
    predictor = case["dim1_predictor"]
    strategy["ape_vs_pred_pct"] = 100 * abs(predictor["predicted_us"] - strategy["median_us"]) / strategy["median_us"]
    strategy["effective_io_bw_gbs"] = predictor["total_hbm_bytes"] / (1000 * strategy["median_us"])
    if op == 1:
        timings["pytorch_native_opt"]["source"] = "Grouped FP32 QK, softmax and PV with BF16 output"
    if op == 3:
        strategy["moment_evaluations_per_bag"] = schedule[0].gy
    return {**case, "observed_inputs": observed, "observed_outputs": {k: c["output"] for k, c in checks.items()},
            "dim2_existing_pytorch": {"implementations": timings},
            "dim3_strategy_maca": strategy, "precision_ok": all(check["precision_ok"] for check in checks.values())}


def emit_row(row):
    cid = row["case_id"]
    dest = Path(f"case_{cid}.json.gz")
    pending = dest.with_suffix(".writing")
    with gzip.open(pending, "wt", encoding="utf-8") as out:
        json.dump(row, out, allow_nan=False)
    pending.replace(dest)
    maca = row["dim3_strategy_maca"]
    print(f"{cid}: {maca['median_us']:.3f} us, precision={row['precision_ok']}, "
          f"geometry={maca['geometry_lock']['exact_match']}", flush=True)


def container_capture(mode, cases):
    global torch, F
    if os.environ.get("ROUND4_MONITORED"):
        if os.getpgrp() != os.getpid():
            os.setpgid(0, 0)
        ticks = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]
        ready = Path("worker-group.tmp")
        ready.write_text(f"{os.getpid()} {ticks}")
        ready.rename("worker-group")
        if Path("cancel").exists():
            return
    bdfs = os.environ["ROUND4_PCI"].split(",")
    actual = tp2_visible_bdfs(bdfs)
    if mode == "_single":
        # Open the verified device's primary context before the slow Python imports. This
        # makes the active capture visible to other process-based GPU selectors immediately.
        runtime = ctypes.CDLL("/opt/maca/lib/libmcruntime.so")
        if runtime.mcSetDevice(0) or runtime.mcFree(ctypes.c_void_p()):
            raise RuntimeError(f"Could not initialize the verified C550 at {actual[0]}")
    import torch
    import torch.nn.functional as F
    source_dir = Path(__file__).resolve().parent
    plan = json.loads((source_dir / "plan_round4.json").read_bytes())
    library = source_dir / "round4.so"
    if mode == "_tp2":
        emit_row(capture_tp2(plan["cases"][3], bdfs=bdfs, library_path=library))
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
                row = capture_single(op, plan["cases"][op-1], lib, cache)
                row["logical_gpu_0_pci"] = actual[0]
                row["physical_pci"] = bdfs[0]
                emit_row(row)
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


def tp2_epilogue(x, res, w):
    h = x.float() + res.float()
    inv = torch.rsqrt((h * h).mean(dim=-1, keepdim=True) + 1e-6)
    return (h * inv * w.float()).to(x.dtype)


def tp2_callable(name, case, inputs, lib, compiled_epilogue):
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
    if name == "torch_compile_inductor":
        compute, launches = lambda: compiled_epilogue(x, res, w), []
    else:
        compute, launches = maca_callable(4, case, inputs, lib)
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

    names = ["pytorch_eager", "pytorch_native_opt", "torch_compile_inductor", "strategy_maca"]
    compiled_epilogue = torch.compile(tp2_epilogue, fullgraph=True, backend="inductor")
    inputs, reduced, reference = tp2_inputs_and_reference(case, rank)
    x0 = inputs["x"].clone()
    layout = {key: observe_tensor(value, case["inputs"][key]) for key, value in inputs.items()}
    observed_outputs, checks = {}, {}
    for name in names:
        run, _ = tp2_callable(name, case, inputs, lib, compiled_epilogue)
        for _ in range(4):
            inputs["x"].copy_(x0)
            run()

    # Allocate independent inout storage for every measured invocation. No reset copy is traced.
    schedule = []
    launch_groups = {}
    tags = {name: [] for name in names}
    for index in range(repeats):
        first = index % len(names)
        for name in names[first:] + names[:first]:
            fresh = {**inputs, "x": x0.clone()}
            run, sample_launches = tp2_callable(name, case, fresh, lib, compiled_epilogue)
            tag = f"tp2_{name}_{index}"
            tags[name].append(tag)
            schedule.append((name, tag, fresh, run))
            if sample_launches:
                launch_groups[name] = sample_launches

    cache = torch.zeros(64 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    capture = torch.profiler.profile(activities=activities) if rank == 0 else nullcontext()
    retained = {name: [] for name in names}
    with capture as profiler:
        for name, tag, fresh, run in schedule:
            cache.add_(1)
            torch.cuda.synchronize()
            # Synchronization before closing the marker includes launches on the MCCL stream
            # even when Kineto records their runtime call on a separate host thread.
            marker = torch.profiler.record_function(tag) if rank == 0 else nullcontext()
            with marker:
                host_barrier.wait()
                output = run()
                torch.cuda.synchronize()
            retained[name].append((fresh["x"], output))
    for name, invocations in retained.items():
        per_sample = []
        for inout, output in invocations:
            check = compare_output(output, reference, case)
            observe_tensor(inout, case["inputs"]["x"])
            mismatches = int((inout != reduced).sum().item())
            check.update(inout_mismatches=mismatches, inout_elements=reduced.numel(),
                         precision_ok=check["precision_ok"] and mismatches == 0)
            per_sample.append(check)
        worst = max(per_sample, key=lambda c: (c["inout_mismatches"], c["outside"], c["max_err"] or 0))
        checks[name] = {**worst, "precision_by_sample": per_sample,
                        "precision_ok": all(c["precision_ok"] for c in per_sample)}
        observed_outputs[name] = worst["output"]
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
            row["geometry_lock"] = geometry_lock(launch_groups[name], compute_samples)
            row["geometry_scope"] = "MACA compute kernels; MCCL-selected geometry recorded per iteration"
            row["collective_precedes_compute"] = all(
                max(e["details"]["timestamp_us"] + e["duration_us"] for e in sample if tp2_is_collective(e))
                <= min(e["details"]["timestamp_us"] for e in compute)
                for sample, compute in zip(invocations, compute_samples) if compute
            )
            row["compute_samples_us"] = [sum(e["duration_us"] for e in sample) for sample in compute_samples]
            row["compute_median_us"] = median(row["compute_samples_us"])
        if name == "torch_compile_inductor":
            row["source"] = "MCCL in-place dist.all_reduce followed by a fullgraph Inductor residual/RMSNorm epilogue"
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
    except BaseException:
        host_barrier.abort()
        raise
    dist.destroy_process_group()


def capture_tp2(case, *, bdfs, library_path, raw_dir="raw_traces", repeats=15):
    """Run inside the container with two ordered visible devices and a precompiled MACA library."""
    import torch.distributed as distributed
    import torch.multiprocessing as mp

    if inspect.getsource(globals()[case["case_id"]]).strip() != case["code"]:
        raise ValueError(f"TP2 source differs from plan for {case['case_id']}")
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
        **case, "observed_inputs": ranks[0]["inputs"], "observed_outputs": ranks[0]["outputs"], "rank_evidence": ranks,
        "raw_trace": str(raw_dir / "rank0.json.gz"), "timing_rank": 0,
        "timing_scope": "Median sum of rank-0 device activities including the MCCL AllReduce and dependent compute; "
                        "rotating order, independent preinitialized inout storage, 64 MiB cache sweep on both ranks",
        "reference": "Independent seeded CPU BF16 contributions from both ranks, exact BF16 in-place SUM check, "
                     "CPU FP64 residual and RMSNorm then comparison with FP32 reference on each rank",
        "dim2_existing_pytorch": {"implementations": timings}, "dim3_strategy_maca": strategy,
        "precision_ok": all(r["precision_ok"] for record in ranks for r in record["checks"].values()),
    }


CONTAINER = "c550-probe-qwen-vllm-020"
HOST_STAGE = os.environ.get("C550_STAGE_ROOT", "/tmp") + "/tmp_ks_r4"
CONTAINER_STAGE = "/tmp/tmp_ks_r4"


def transport_cases(cases=None):
    if cases is None:
        return list(range(1, 5))
    if isinstance(cases, str):
        cases = cases.split(",")
    result = list(dict.fromkeys(int(value) for value in cases))
    if not result or any(value not in range(1, 5) for value in result):
        raise ValueError("Case numbers must be in 1..4")
    return result


def idle_c550s(count, evidence):
    def query(*args):
        return subprocess.check_output(["mx-smi", *args], text=True)

    def boards(raw):
        return re.findall(r"^\|\s*\d+\s+MetaX C550\s*\|\s*(\d+)\s+\w+\s*\|\s*(\S+)\s*\|", raw, re.M)

    inventory = query()
    evidence.update(checked_utc=datetime.now(timezone.utc).isoformat(), process_table=inventory,
                    checked_devices=[], selected=[])
    inventory_boards = boards(inventory)
    if not inventory_boards:
        raise RuntimeError("mx-smi returned no C550 board rows")
    process_table = inventory.partition("| Process:")[2]
    occupied = set(re.findall(r"^\|\s*(\d+)\s+\d+\s+", process_table, re.M))
    for gpu, pci in inventory_boards:
        if gpu in occupied:
            continue
        card = query("-i", gpu)
        evidence["checked_devices"].append({"gpu": int(gpu), "mx_smi": card})
        process_table = card.partition("| Process:")[2].lower()
        if (gpu, pci) in boards(card) and "no process found" in process_table:
            evidence["selected"].append({"gpu": int(gpu), "physical_pci": pci})
        if len(evidence["selected"]) == count:
            break
    return evidence["selected"]


def container_python(mode, devices, cases, monitor=None):
    scratch = CONTAINER_STAGE
    indices = ",".join(str(card["gpu"]) for card in devices)
    env = {
        "MACA_VISIBLE_DEVICES": indices, "CUDA_VISIBLE_DEVICES": indices,
        "ROUND4_PCI": ",".join(card["physical_pci"] for card in devices),
        "ROUND4_CASES": ",".join(map(str, cases)), "HOME": scratch + "/home",
        "TMPDIR": scratch + "/tmp", "TMP": scratch + "/tmp", "TEMP": scratch + "/tmp",
        "XDG_CACHE_HOME": scratch + "/cache", "TORCH_HOME": scratch + "/cache/torch",
        "TORCH_EXTENSIONS_DIR": scratch + "/cache/extensions", "TORCHINDUCTOR_CACHE_DIR": scratch + "/cache/inductor",
        "TRITON_HOME": scratch + "/cache", "TRITON_CACHE_DIR": scratch + "/cache/triton",
        "CUDA_CACHE_PATH": scratch + "/cache/cuda", "MPLCONFIGDIR": scratch + "/cache/mpl",
        "TORCHINDUCTOR_COMPILE_THREADS": "1", "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1",
    }
    workdir = scratch
    if monitor is not None:
        init_pid = subprocess.check_output(["docker", "inspect", "-f", "{{.State.Pid}}", CONTAINER], text=True).strip()
        init = Path("/proc") / init_pid
        pid_ns = (init / "ns/pid").stat().st_ino
        shared = init / "root" / scratch.lstrip("/")
        trial = Path(tempfile.mkdtemp(prefix=mode.strip("_") + "-", dir=shared))
        workdir += "/" + trial.name
        env["ROUND4_MONITORED"] = "1"
    cmd = ["docker", "exec", "-w", workdir]
    for key, value in env.items():
        cmd += ["-e", f"{key}={value}"]
    cmd += [CONTAINER, "sh", "-ec", 'export PATH="/opt/conda/bin:$PATH"; exec /opt/conda/bin/python3 -B "$1" "$2"',
            "round4", scratch + "/" + Path(__file__).name, mode]
    if monitor is None:
        return subprocess.run(cmd, check=True)

    monitor.update(directory=trial.name, started_utc=datetime.now(timezone.utc).isoformat(), clean_cases=[],
                   target_period_s=0.65, samples=0, max_poll_gap_s=0.0, pid_changes=[], contended=False)
    selected = {device["gpu"] for device in devices}
    known_owned = set()
    group_file = trial / "worker-group"

    def owned(pid, pgid):
        process = Path("/proc") / str(pid)
        try:
            if (process / "ns/pid").stat().st_ino != pid_ns:
                return False
            status = (process / "status").read_text()
            group = re.search(r"^NSpgid:\s*(.+)$", status, re.M)
            return bool(pgid and group and int(group[1].split()[-1]) == pgid)
        except (FileNotFoundError, ProcessLookupError):
            return pid in known_owned

    def stop_worker():
        # If the worker has not started its GPU setup yet, it observes this cancellation itself.
        (trial / "cancel").touch()
        if group_file.exists() and proc.poll() is None:
            # Check the namespace-local leader's start time before signaling its private group.
            sig = ("import os, pathlib, signal, sys\n"
                   "pid, ticks = map(int, sys.argv[1:])\n"
                   "try:\n"
                   "    stat = pathlib.Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()\n"
                   "    if int(stat[19]) == ticks and int(stat[2]) == pid:\n"
                   "        os.killpg(pid, signal.SIGKILL)\n"
                   "except ProcessLookupError: pass\n"
                   "except FileNotFoundError: pass\n")
            subprocess.run(["docker", "exec", CONTAINER, "/opt/conda/bin/python3", "-B", "-c", sig,
                            *group_file.read_text().split()], check=True)
        proc.wait()

    proc = subprocess.Popen(cmd)
    previous = None
    last_poll = None
    try:
        while True:
            start = time.monotonic()
            if last_poll is not None:
                monitor["max_poll_gap_s"] = max(monitor["max_poll_gap_s"], round(start - last_poll, 3))
            last_poll = start
            closed_rows = list(trial.glob("case_*.json.gz")) if mode == "_single" else []
            smi = subprocess.check_output(["mx-smi"], text=True)
            table = smi.partition("| Process:")[2]
            if not table:
                raise RuntimeError("mx-smi did not return a GPU process table during capture")
            pgid = int(group_file.read_text().split()[0]) if group_file.exists() else None
            if pgid is not None:
                monitor["container_worker_pgid"] = pgid
            snapshot, external = {}, []
            for gpu_text, pid_text in re.findall(r"^\|\s*(\d+)\s+(\d+)\s+", table, re.M):
                gpu, pid = int(gpu_text), int(pid_text)
                if gpu in selected:
                    is_ours = owned(pid, pgid)
                    snapshot.setdefault(str(gpu), []).append({"pid": pid, "owned": is_ours})
                    if is_ours:
                        known_owned.add(pid)
                    else:
                        external.append(pid)
            monitor["samples"] += 1
            if snapshot != previous:
                monitor["pid_changes"].append({"utc": datetime.now(timezone.utc).isoformat(), "gpu_pids": snapshot})
                previous = snapshot
            if external:
                monitor.update(contended=True, external_pids=external, collision_mx_smi=smi)
                stop_worker()
                return False
            for path in closed_rows:
                # The row was closed before this clean poll. Later contention only invalidates unfinished work.
                path.replace(shared / path.name)
                monitor["clean_cases"].append(path.name[len("case_"):-len(".json.gz")])
                shutil.copyfile(trial / "single_meta.json", shared / "single_meta.json")
            if proc.poll() is not None:
                break
            time.sleep(max(0.0, monitor["target_period_s"] - (time.monotonic() - start)))
    except BaseException:
        stop_worker()
        raise
    finally:
        monitor["finished_utc"] = datetime.now(timezone.utc).isoformat()
        monitor["returncode"] = proc.poll()

    # Only files from a clean observation interval enter the transport's collection directory.
    for name in [p.name for p in trial.glob("case_*.json.gz")] + ["single_meta.json"]:
        if (trial / name).is_file():
            (trial / name).replace(shared / name)
    traces = trial / "raw_traces"
    if traces.is_dir():
        (shared / "raw_traces").mkdir(exist_ok=True)
        for path in traces.iterdir():
            if path.is_file():
                path.replace(shared / "raw_traces" / path.name)
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    return True


def run_on_node():
    cases = transport_cases(os.environ.get("ROUND4_CASES"))
    modes = [("_single", [n for n in cases if n < 4], 1), ("_tp2", [n for n in cases if n == 4], 2)]
    evidence = {}
    # Compile the explicitly targeted xcore1002 binary on the CPU before checking cards.
    # This keeps the compiler out of the interval between idle selection and capture.
    container_python("_compile", [], [])
    print("mxcc built round4.so for xcore1002", flush=True)
    for mode, selected_cases, count in modes:
        if not selected_cases:
            continue
        record = {"cases": selected_cases, "capture_attempts": []}
        evidence[mode] = record
        try:
            deadline = time.monotonic() + 600
            while True:
                devices = idle_c550s(count, record)
                if len(devices) < count:
                    record["last_idle_count"] = len(devices)
                    if mode == "_tp2":
                        text = f"Found {len(devices)} idle C550 device(s) immediately before TP2; 2 are required"
                        write_json(Path("skip_op04.json"), {"case_id": "r4_op04_tp2_allreduce_rmsnorm", "reason": text})
                        print(text, flush=True)
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError("No idle C550 available for single-GPU capture")
                    record.setdefault("waiting_since_utc", record["checked_utc"])
                    write_json(Path("gpu_round4.json"), evidence)
                    time.sleep(5)
                    continue
                attempt = {"checked_utc": record["checked_utc"], "selected": list(devices)}
                record["capture_attempts"].append(attempt)
                write_json(Path("gpu_round4.json"), evidence)
                print(f"{mode} devices {devices}, cases {selected_cases}", flush=True)
                if container_python(mode, devices, selected_cases, monitor=attempt):
                    record["returncode"] = 0
                    break
                raise RuntimeError(f"{mode}: stopped capture on foreign GPU PID(s) {attempt['external_pids']}")
        except (OSError, IndexError, RuntimeError, subprocess.SubprocessError) as exc:
            record["error"] = str(exc)
            raise
        finally:
            write_json(Path("gpu_round4.json"), evidence)


def unpack_capture(archive, attempt, cases):
    case_files = {f"case_{row['case_id']}.json.gz" for row in cases}
    accepted = case_files | {
        "capture.log", "gpu_round4.json", "skip_op04.json", "single_meta.json",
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


def assemble_round4(plan, chosen, attempt, transport, errors):
    result = OUT / "results_round4.json"
    previous = json.loads(result.read_bytes()) if result.exists() else {}
    prior = {row["case_id"]: row for row in previous.get("rows", [])}
    old_skips = {row["case_id"]: row for row in previous.get("skipped", [])}
    skip = attempt / "skip_op04.json"
    meta_file = attempt / "single_meta.json"
    meta = json.loads(meta_file.read_bytes()) if meta_file.exists() else {}
    rows, skipped = [], []
    for op, spec in enumerate(plan["cases"], 1):
        cid = spec["case_id"]
        if op in chosen:
            path = attempt / f"case_{cid}.json.gz"
            if not path.exists():
                if op == 4 and skip.exists():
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
            strategy = row["dim3_strategy_maca"]
            implementations = row["dim2_existing_pytorch"]["implementations"]
            for name, measured in {**implementations, "strategy_maca": strategy}.items():
                if not measured["precision_ok"]:
                    errors.append(f"{cid} {name}: outside declared precision (see capture)")
            geometry = strategy["geometry_lock"]
            if not geometry["exact_match"] or geometry["samples_checked"] != 15:
                errors.append(f"{cid}: launch geometry differs from the locked plan")
            relative = str(attempt.relative_to(OUT))
            row["capture_provenance"] = {"run": attempt.name, "raw_case": f"{relative}/{path.name}",
                                         "transport": f"{relative}/transport_round4.json",
                                         "source_sha256": transport["source_sha256"], "captured_utc": transport["started_utc"]}
            if op == 4:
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
    single_bdfs = sorted({r["physical_pci"] for r in rows if "physical_pci" in r})
    if len(single_bdfs) > 1:
        meta.pop("physical_pci", None)
        meta.pop("logical_gpu_0_pci", None)
        meta["physical_pci_by_case"] = {r["case_id"]: r["physical_pci"] for r in rows if "physical_pci" in r}
    payload = {**meta, "suite_id": "round4_3d", "profile_id": plan["profile_id"],
               "captured_utc": datetime.now(timezone.utc).isoformat(), "seed": 42,
               "reference": "Promoted FP32 outputs. TP2 checks the in-place BF16 sum on both ranks.",
               "timing_scope": "Median sum of Kineto device activity durations per invocation, 15 rotating rounds.",
               "capture_run": attempt.name, "requested_cases": chosen, "rows": rows, "skipped": skipped, "errors": errors}
    staged = attempt / "results_round4.json"
    write_json(staged, payload)
    temporary = staged.with_suffix(".json.tmp")
    shutil.copyfile(staged, temporary)
    temporary.replace(result)
    compressed = attempt / "results_round4.json.gz.tmp"
    with staged.open("rb") as source, gzip.open(compressed, "wb") as dest:
        shutil.copyfileobj(source, dest)
    compressed.replace(OUT / "results_round4.json.gz")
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
    plan_file = OUT / "plan_round4.json"
    plan_bytes = plan_file.read_bytes()
    plan = json.loads(plan_bytes)
    for op in chosen:
        spec = plan["cases"][op - 1]
        kernel_spec = ROOT / spec["kernel_spec_file"]
        if hashlib.sha256(kernel_spec.read_bytes()).hexdigest() != spec["kernel_spec_sha256"]:
            raise ValueError(f"{spec['case_id']}: KernelSpec differs from replan")
        launch_schedule(op, spec)
    started = datetime.now(timezone.utc)
    attempt = OUT / "attempts" / started.strftime("%Y%m%dT%H%M%S%fZ")
    attempt.mkdir(parents=True)
    script = Path(__file__).resolve()
    cu = script.with_suffix(".cu")
    sources = {script.name: script.read_bytes(), cu.name: cu.read_bytes(), plan_file.name: plan_bytes}
    transport = {"node": "110", "container": CONTAINER, "started_utc": started.isoformat(),
                 "requested_cases": chosen, "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
                 "source_sha256": {path.name: hashlib.sha256(sources[path.name]).hexdigest() for path in (script, cu)}}
    errors = []
    h, c = HOST_STAGE, CONTAINER_STAGE
    host_owned = container_owned = False
    try:
        transport["du_before"] = host("du -sh /tmp")
        transport["part_files_before"] = host("find /tmp -name '*.part' -print").splitlines()
        host(f"mkdir -m 700 {h}")
        host_owned = True
        host(container(f"mkdir -m 700 {c}"))
        container_owned = True
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            staged_sources = [Path(tmp) / name for name in sources]
            for path in staged_sources:
                path.write_bytes(sources[path.name])
            probe = Path(tmp) / "probe_trace_utils.py"
            probe.write_text((ROOT / "scripts/probe_trace_utils.py").read_text().replace(
                "from perf_modeler.c550_harness.operator_trace import", "from operator_trace import"), encoding="utf-8")
            fleet("put", h, *staged_sources, probe, ROOT / "perf_modeler/c550_harness/operator_trace.py")
        host(f"docker cp {h}/. {CONTAINER}:{c}/ && " + container(f"cd {c} && mkdir -p home tmp cache raw_traces"))
        selection = ",".join(map(str, chosen))
        node = shlex.join(["env", "ROUND4_CASES=" + selection, "PYTHONDONTWRITEBYTECODE=1", "python3", "-B", script.name, "_node"])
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
                host(f"cd {h} && for f in capture.log gpu_round4.json skip_op04.json; do "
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
                transport["part_files_after"] = host("find /tmp -name '*.part' -print").splitlines()
                if transport["part_files_after"]:
                    errors.append(f"Remaining host .part files: {transport['part_files_after']}")
                if any(transport[key].split()[0] != "5.2G" for key in ("du_before", "du_after")):
                    errors.append("Host disk usage differed from 5.2G")
            except (OSError, RuntimeError) as exc:
                errors.append(f"du after: {exc}")
        gpu = attempt / "gpu_round4.json"
        if gpu.is_file():
            transport["selection"] = json.loads(gpu.read_bytes())
        capture = attempt / "capture.log"
        if capture.is_file():
            print(capture.read_text(encoding="utf-8", errors="replace"), flush=True)
        result = assemble_round4(plan, chosen, attempt, transport, errors)
        transport["errors"] = errors
        write_json(attempt / "transport_round4.json", transport)
        write_json(OUT / "transport_round4.json", transport)
    if errors:
        raise RuntimeError(f"Round 4 capture {attempt.name} reported:\n" + "\n".join(errors))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "replan", "eval", "_node", "_compile", "_single", "_tp2"))
    parser.add_argument("--cases", help="comma-separated 1-based case numbers for eval")
    args = parser.parse_args()
    if args.command in ("plan", "replan"):
        build_plan()
    elif args.command == "_node":
        run_on_node()
    elif args.command == "_compile":
        compile_maca()
    elif args.command in ("_single", "_tp2"):
        selected = [int(n) for n in os.environ["ROUND4_CASES"].split(",")]
        container_capture(args.command, [n for n in selected if n != 4])
    else:
        path = evaluate_remote(args.cases)
        print(path)


if __name__ == "__main__":
    main()
