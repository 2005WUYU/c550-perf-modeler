"""Plan nine C550 operator contracts locally and benchmark the selected launches on node 110."""
import argparse
import ctypes
from datetime import datetime, timezone
import gzip
import hashlib
import inspect
import json
import math
import os
import re
import shlex
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from types import FunctionType


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build/round1_3d"
PROFILE = ROOT / "profiles/c550_operator_profile.json"
PRECISION = {"min_mul_dtype": "fp32", "min_acc_dtype": "fp32", "atol": 1e-5, "rtol": 0.005}


def op01_gated_gelu_res(x, gate, res):
    return (F.gelu(gate.float(), approximate="tanh") * x.float() + res.float()).to(x.dtype)


def op02_softmax_temp(x):
    return F.softmax(x.float() * 0.125, dim=-1).to(x.dtype)


def op03_layernorm_strided(x, w, b):
    return F.layer_norm(x.float(), (1536,), w.float(), b.float(), 1e-5).to(x.dtype)


def op04_rmsnorm_residual(x, res, w):
    h = x.float() + res.float()
    inv = torch.rsqrt((h * h).mean(dim=-1, keepdim=True) + 1e-6)
    return (h * inv * w.float()).to(x.dtype)


def op05_swiglu_mlp(gate, up):
    return (F.silu(gate.float()) * up.float()).to(gate.dtype)


def op06_strided_qknorm_rope(q, cos, sin, w):
    h = F.rms_norm(q.float(), (128,), w.float(), 1e-6)
    left, right = h.chunk(2, dim=-1)
    rotated = torch.cat((-right, left), dim=-1)
    return (h * cos.float() + rotated * sin.float()).to(q.dtype)


def op07_weighted_reduce(x, w):
    return (x.float() * w.unsqueeze(-1)).sum(dim=1).to(x.dtype)


def op08_gather_scale(table, idx, scale):
    return (table[idx].float() * scale.unsqueeze(-1)).to(table.dtype)


def op09_moe_routing_combine(x, logits):
    w = F.softmax(logits.float(), dim=-1)
    return (x.float() * w.unsqueeze(-1)).sum(dim=1).to(x.dtype)


def tensor(shape, role="input", dtype="bf16", strides=None):
    if strides is None:
        strides = [math.prod(shape[i + 1:]) for i in range(len(shape))]
    return dict(role=role, dtype=dtype, shape=list(shape), strides=list(strides),
                alignment_bytes=128, storage="hbm_default")


def case(fn, archetype, inputs, output_shape):
    return {
        "case_id": fn.__name__, "archetype": archetype,
        "shape_desc": ", ".join(f"{n}{t['shape']} {t['dtype']}" for n, t in inputs.items()),
        "code": inspect.getsource(fn).strip(), "inputs": inputs,
        "outputs": tensor(output_shape, role="output"), "precision": dict(PRECISION),
    }


SPECS = [
    case(op01_gated_gelu_res, "Gated GELU + residual", {n: tensor((384, 3072)) for n in ("x", "gate", "res")}, (384, 3072)),
    case(op02_softmax_temp, "Temperature-scaled softmax", {"x": tensor((512, 1536))}, (512, 1536)),
    case(op03_layernorm_strided, "Pitched layer norm", {"x": tensor((320, 1536), strides=(2048, 1)),
         "w": tensor((1536,), "weight"), "b": tensor((1536,), "weight")}, (320, 1536)),
    case(op04_rmsnorm_residual, "Residual RMSNorm", {"x": tensor((333, 3584)), "res": tensor((333, 3584)),
         "w": tensor((3584,), "weight")}, (333, 3584)),
    case(op05_swiglu_mlp, "SwiGLU", {n: tensor((640, 12288)) for n in ("gate", "up")}, (640, 12288)),
    case(op06_strided_qknorm_rope, "Strided Q normalization + RoPE", {
         "q": tensor((256, 32, 128), strides=(6144, 128, 1)), "cos": tensor((256, 1, 128)),
         "sin": tensor((256, 1, 128)), "w": tensor((128,), "weight")}, (256, 32, 128)),
    case(op07_weighted_reduce, "Weighted reduction", {"x": tensor((256, 12, 1024)), "w": tensor((256, 12), "weight", "fp32")}, (256, 1024)),
    case(op08_gather_scale, "Gather + scale", {"table": tensor((8192, 768), "weight"), "idx": tensor((192,), dtype="int64"),
         "scale": tensor((192,), dtype="fp32")}, (192, 768)),
    case(op09_moe_routing_combine, "MoE routing combine", {"x": tensor((384, 6, 2048)), "logits": tensor((384, 6))}, (384, 2048)),
]


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def build_plan():
    sys.path.insert(0, str(ROOT))
    from perf_modeler.extractor.pytorch_extractor import SYMBOLIC_F, SYMBOLIC_TORCH
    from perf_modeler.extractor.symbolic_tensor import InputSpec
    from perf_modeler.operator_entry import evaluate_function, evaluate_source
    from perf_modeler.schemas.profile_schema import HardwareProfile

    spec_dir = OUT / "kernel_specs"
    spec_dir.mkdir(parents=True, exist_ok=True)
    profile = HardwareProfile.load_json(str(PROFILE))
    rows = []
    for spec in SPECS:
        cid = spec["case_id"]
        options = dict(outputs=spec["outputs"], precision=spec["precision"], profile=profile, include_kernel_spec=True)
        source_report = evaluate_source(spec["code"], spec["inputs"], **options)
        fn = FunctionType(globals()[cid].__code__, {"F": SYMBOLIC_F, "torch": SYMBOLIC_TORCH}, cid)
        declared = {name: InputSpec.from_any(arg) for name, arg in spec["inputs"].items()}
        function_report = evaluate_function(fn, declared, **options)
        kernel_spec = function_report["kernel_spec"]
        assert source_report["kernel_spec"] == kernel_spec, cid
        selected = source_report["selected"]
        assert selected == function_report["selected"], cid
        predictor = {
            **selected, "predicted_us": source_report["device_body_us"],
            "reference_us": source_report["reference_us"], "body_scope": source_report["body_scope"],
            "total_hbm_bytes": sum(st["hbm_bytes"] for st in selected["stages"]),
        }
        file = spec_dir / f"{cid}.json"
        for name, declared_tensor in {**spec["inputs"], "out": spec["outputs"]}.items():
            saved = next(t for t in kernel_spec["tensors"] if t["name"] == name)
            assert list(saved["physical_strides"]) == declared_tensor["strides"]
            assert list(saved["shape"]) == declared_tensor["shape"]
            assert all(saved[k] == declared_tensor[k] for k in ("dtype", "role", "alignment_bytes", "storage"))
        write_json(file, kernel_spec)
        rows.append({**spec, "kernel_spec_file": str(file.relative_to(ROOT)),
                     "kernel_spec_sha256": hashlib.sha256(file.read_bytes()).hexdigest(), "dim1_predictor": predictor})
        print(cid, selected["dag"], selected["occupancy"]["grid_blocks"], selected["strategy"]["block_threads"],
              selected["strategy"]["vector_width_bytes"], selected["strategy"]["tile_sizes"], flush=True)
    write_json(OUT / "plan_round1.json", {"profile_id": profile.profile_id, "cases": rows})
    return rows


def native_fn(op, torch, F):
    if op == 1:
        return lambda x, gate, res: torch.addcmul(
            res.float(), F.gelu(gate.float(), approximate="tanh"), x.float()).to(x.dtype)
    if op == 2:
        return lambda x: torch.softmax(x.float() / 8, dim=-1).to(x.dtype)
    if op == 3:
        return lambda x, w, b: torch.native_layer_norm(
            x.float(), (1536,), w.float(), b.float(), 1e-5)[0].to(x.dtype)
    if op == 4:
        return lambda x, res, w: F.rms_norm(
            x.float() + res.float(), (3584,), weight=w.float(), eps=1e-6).to(x.dtype)
    if op == 5:
        return lambda gate, up: torch.ops.aten.silu.default(gate.float()).mul(up.float()).to(gate.dtype)
    if op == 6:
        def native_rope(q, cos, sin, w):
            h = F.rms_norm(q.float(), (128,), weight=w.float(), eps=1e-6)
            half = h.shape[-1] // 2
            rotated = torch.cat((-h[..., half:], h[..., :half]), dim=-1)
            return torch.addcmul(h * cos.float(), rotated, sin.float()).to(q.dtype)
        return native_rope
    if op == 7:
        return lambda x, w: torch.bmm(w.float().unsqueeze(1), x.float()).squeeze(1).to(x.dtype)
    if op == 8:
        return lambda table, idx, scale: (F.embedding(idx, table).float() * scale.unsqueeze(-1)).to(table.dtype)
    if op == 9:
        return lambda x, logits: torch.bmm(
            torch.softmax(logits.float(), dim=-1).unsqueeze(1), x.float()).squeeze(1).to(x.dtype)
    raise ValueError(op)


def torch_dtype(name):
    return {"bf16": torch.bfloat16, "fp32": torch.float32, "int64": torch.int64}[name]


def allocate_inputs(case):
    inputs = {}
    for name, spec in case["inputs"].items():
        shape = spec["shape"]
        kw = {"device": "cuda", "dtype": torch_dtype(spec["dtype"])}
        if case["case_id"] == "op03_layernorm_strided" and name == "x":
            value = torch.randn((320, 2048), **kw)[:, :1536]
        elif case["case_id"] == "op06_strided_qknorm_rope" and name == "q":
            value = torch.randn((256, 48, 128), **kw)[:, :32, :]
        elif name == "idx":
            value = torch.randint(case["inputs"]["table"]["shape"][0], shape, **kw)
        else:
            value = torch.randn(shape, **kw)
        inputs[name] = value
    return inputs


def observe_tensor(t, spec):
    assert t.device.type == "cuda" and t.dtype == torch_dtype(spec["dtype"])
    assert list(t.shape) == spec["shape"]
    assert list(t.stride()) == spec["strides"]
    assert t.data_ptr() % spec["alignment_bytes"] == 0
    return dict(shape=list(t.shape), strides=list(t.stride()), dtype=str(t.dtype), device=str(t.device),
                alignment_bytes=math.gcd(128, t.data_ptr()), storage_offset=t.storage_offset())


def compile_maca():
    gcc_major = subprocess.check_output(["g++", "-dumpversion"], text=True).strip().split(".")[0]
    source = Path(__file__).with_suffix(".cu")
    library = Path.cwd() / "round1.so"
    subprocess.run(["mxcc", f"-gcc-version={gcc_major}", "-x", "maca", "-offload-arch=xcore1002", "-O3", "-std=c++17",
                    "-ffp-contract=off", "-fPIC", "-shared", str(source), "-lmcruntime", "-o", str(library)], check=True)
    lib = ctypes.CDLL(str(library))
    lib.ks_launch.argtypes = [ctypes.c_int] * 16 + [ctypes.c_void_p] * 6
    lib.ks_launch.restype = ctypes.c_int
    return lib


def launch_parameters(op, case, inputs):
    prediction = case["dim1_predictor"]
    strategy = prediction["strategy"]
    blocks = prediction["occupancy"]["grid_blocks"]
    tiles = dict(strategy["tile_sizes"])
    cols = case["outputs"]["shape"][-1]
    rows = math.prod(case["outputs"]["shape"][:-1])
    a, *others = inputs.values()
    grid = [blocks, 1, 1]
    outer_stride = a.stride(0)
    a_row_stride = a.stride(-2)
    b_row_stride = others[0].stride(0) if others else 0
    k = tile_k = tile_rows = 1

    if op == 8:
        tile_cols = tiles["Points"]
    elif op == 4:
        tile_rows = tiles["rows"]
        tile_cols = tile_k = tiles["columns"]
    elif op == 6:
        tokens, k, _ = a.shape
        tile_rows = tiles[f"P0_{tokens}"] * tiles[f"P1_{k}"]
        tile_cols = tiles[f"P2_{cols}"]
        tile_k = tiles[f"R2_{cols}"]
        assert tiles[f"P0_{cols}"] == tiles[f"P2_{cols // 2}"] == tile_cols
        assert tiles["P1_1"] == 1
    elif op in (7, 9):
        k = a.shape[1]
        tile_rows = tiles[f"P0_{rows}"]
        tile_cols = tiles[f"P2_{cols}"]
        tile_k = tiles[f"R1_{k}"]
        assert tile_k == tiles[f"P1_{k}"]
        grid = [math.ceil(rows / tile_rows), math.ceil(cols / tile_cols), 1]
    else:
        tile_rows = tiles[f"P0_{rows}"]
        tile_cols = tiles[f"P1_{cols}"]
        if op in (2, 3):
            tile_k = tiles[f"R1_{cols}"]
            if op == 3:
                assert tile_cols == tiles[f"P0_{cols}"]

    tile_out_cols = tiles[f"P1_{cols}"] if op in (7, 9) else tile_cols
    assert math.prod(grid) == blocks
    args = [op, *grid, strategy["block_threads"], strategy["vector_width_bytes"],
            tile_rows, tile_cols, tile_k, tile_out_cols, rows, cols, k, a_row_stride, b_row_stride, outer_stride]
    return args, grid


def maca_callable(op, case, inputs, lib):
    out = torch.empty(case["outputs"]["shape"], dtype=torch_dtype(case["outputs"]["dtype"]), device="cuda")
    args, grid = launch_parameters(op, case, inputs)
    pointers = [t.data_ptr() for t in inputs.values()]
    stream = torch.cuda.current_stream().cuda_stream
    args += pointers + [None] * (4 - len(pointers)) + [out.data_ptr(), stream]

    def run():
        status = lib.ks_launch(*args)
        if status:
            raise RuntimeError(f"{case['case_id']} MACA launch returned {status}")
        return out

    return run, grid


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


def observed_geometry(prediction, launch_grid, samples):
    strategy = prediction["strategy"]
    grids, blocks = [], []
    for events in samples:
        if len(events) != 1:
            raise RuntimeError(f"Expected one strategy kernel, found {len(events)}")
        grids.append(events[0]["details"]["grid"])
        blocks.append(events[0]["details"]["block"])
    expected_blocks = prediction["occupancy"]["grid_blocks"]
    threads = strategy["block_threads"]
    return {
        "predicted_grid": expected_blocks, "launched_grid": math.prod(grids[0]),
        "predicted_block": threads, "launched_block": math.prod(blocks[0]),
        "launched_grid_xyz": grids[0], "launched_block_xyz": blocks[0],
        "vector_width_bytes": strategy["vector_width_bytes"], "tile_sizes": strategy["tile_sizes"],
        "source": "Kineto kernel activity grid/block for every timed invocation",
        "exact_match": all(g == launch_grid and math.prod(g) == expected_blocks for g in grids)
                       and all(b == [threads, 1, 1] for b in blocks),
    }


def capture_case(case, lib, prepare):
    from probe_trace_utils import profile

    cid = case["case_id"]
    op = int(cid[2:4])
    assert inspect.getsource(globals()[cid]).strip() == case["code"]
    inputs = allocate_inputs(case)
    observed = {name: observe_tensor(t, case["inputs"][name]) for name, t in inputs.items()}
    eager = globals()[cid]
    # The reference sees the same values promoted to FP32. Its final .to(input.dtype) stays FP32.
    expected = eager(*(v.float() if v.is_floating_point() else v for v in inputs.values()))
    native = native_fn(op, torch, F)
    compiled = torch.compile(eager, backend="inductor", fullgraph=True)
    maca, grid = maca_callable(op, case, inputs, lib)
    calls = {"pytorch_eager": lambda: eager(**inputs), "pytorch_native_opt": lambda: native(*inputs.values()),
             "torch_compile_inductor": lambda: compiled(**inputs), "strategy_maca": maca}
    precision = {name: compare_output(run(), expected, case) for name, run in calls.items()}
    samples = profile(calls, repeats=15, prepare=prepare)
    timings = {name: measured_implementation(samples[name], p) for name, p in precision.items()}
    dim3 = timings.pop("strategy_maca")
    prediction = case["dim1_predictor"]
    dim3["geometry_lock"] = observed_geometry(prediction, grid, samples["strategy_maca"])
    dim3["ape_vs_pred_pct"] = 100 * abs(prediction["predicted_us"] - dim3["median_us"]) / dim3["median_us"]
    dim3["effective_io_bw_gbs"] = prediction["total_hbm_bytes"] / (1000 * dim3["median_us"])
    ok = all(p["precision_ok"] for p in precision.values())
    print(f"{cid} {dim3['median_us']:.3f} us, precision={ok}, geometry={dim3['geometry_lock']['exact_match']}",
          flush=True)
    return {**case, "observed_inputs": observed, "dim2_existing_pytorch": {"implementations": timings},
            "dim3_strategy_maca": dim3, "precision_ok": ok}


def _capture():
    global torch, F
    import torch
    import torch.nn.functional as F

    pci = visible_pci()
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    plan = json.loads(Path("plan_round1.json").read_bytes())
    lib = compile_maca()
    cache = torch.zeros(64 * 1024 * 1024 // 4, device="cuda", dtype=torch.int32)
    with torch.inference_mode():
        rows = [capture_case(case, lib, lambda: cache.add_(1)) for case in plan["cases"]]
    result = {
        "suite_id": "round1_3d", "profile_id": plan["profile_id"], "captured_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(), "physical_pci": os.environ["ROUND1_PCI"], "logical_gpu_0_pci": pci,
        "device": torch.cuda.get_device_name(0), "torch_version": torch.__version__, "seed": 42,
        "reference": "The operator evaluated on FP32-promoted floating inputs before output rounding",
        "timing_scope": "Median sum of Kineto device activity durations per invocation, 15 rotating rounds, 64 MiB cache sweep before each invocation",
        "rows": rows,
    }
    with gzip.open("results_round1.json.gz", "wt", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


CONTAINER = "c550-probe-qwen-vllm-020"
HOST_STAGE = os.environ.get("C550_STAGE_ROOT", "/tmp") + "/tmp_ks_r1"
CONTAINER_STAGE = "/tmp/tmp_ks_r1"


def run_on_node():
    """Run on the host. Pick from the Process table immediately before the isolated capture."""
    def query(*args):
        return subprocess.check_output(args, text=True)

    table = query("mx-smi")
    process_table = table.split("| Process:", 1)[1]
    busy = {int(g) for g in re.findall(r"^\|\s*(\d+)\s+\d+\s+", process_table, re.M)}
    boards = re.findall(r"^\|\s*\d+\s+MetaX C550\s*\|\s*(\d+)\s+\w+\s*\|\s*(\S+)\s*\|\s*(\d+)%", table, re.M)
    evidence = {"process_table": table, "checked_devices": []}
    for index, pci, utilization in boards:
        if int(index) in busy or int(utilization):
            continue
        selected = query("mx-smi", "-i", index)
        evidence["checked_devices"].append({"gpu": int(index), "mx_smi": selected})
        if "no process found" in selected.split("| Process:", 1)[1].lower():
            break
    else:
        raise RuntimeError("No idle C550 with 'no process found' in the per-device Process table")
    evidence.update(physical_gpu=int(index), physical_pci=pci)
    write_json(Path("gpu_round1.json"), evidence)
    scratch = CONTAINER_STAGE
    env = {
        "MACA_VISIBLE_DEVICES": index, "CUDA_VISIBLE_DEVICES": index, "ROUND1_PCI": pci,
        "HOME": scratch + "/home", "TMPDIR": scratch + "/tmp", "TMP": scratch + "/tmp", "TEMP": scratch + "/tmp",
        "XDG_CACHE_HOME": scratch + "/cache", "TORCH_HOME": scratch + "/cache/torch",
        "TORCH_EXTENSIONS_DIR": scratch + "/cache/extensions", "TORCHINDUCTOR_CACHE_DIR": scratch + "/cache/inductor",
        "TRITON_HOME": scratch + "/cache", "TRITON_CACHE_DIR": scratch + "/cache/triton",
        "CUDA_CACHE_PATH": scratch + "/cache/cuda", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1",
        "TORCHINDUCTOR_COMPILE_THREADS": "1",
    }
    cmd = ["docker", "exec", "-w", scratch]
    for key, value in env.items():
        cmd += ["-e", f"{key}={value}"]
    cmd += [CONTAINER, "sh", "-ec", 'export PATH="/opt/conda/bin:$PATH"; exec /opt/conda/bin/python3 -B "$1" _capture',
            "round1", Path(__file__).name]
    subprocess.run(cmd, check=True)


def visible_pci():
    rt = ctypes.CDLL("/opt/maca/lib/libmcruntime.so")
    count = ctypes.c_int()
    bus = ctypes.create_string_buffer(64)
    assert rt.mcGetDeviceCount(ctypes.byref(count)) == 0 and count.value == 1
    assert rt.mcDeviceGetPCIBusId(bus, len(bus), 0) == 0
    pci = bus.value.decode().lower()
    def bdf(value):
        return [int(part, 16) for part in re.split(r"[:.]", value)]
    assert bdf(pci) == bdf(os.environ["ROUND1_PCI"]), (pci, os.environ["ROUND1_PCI"])
    return pci


def evaluate_remote():
    def fleet(*args):
        return subprocess.check_output(["python3", "work/vllm-c550/fleet.py", "110", *map(str, args)],
                                      cwd=ROOT, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, text=True).strip()

    def host(cmd, timeout=120):
        return fleet("exec", cmd, "--timeout", timeout)

    def container(cmd):
        return shlex.join(["docker", "exec", CONTAINER, "sh", "-ec", cmd])

    h, c = HOST_STAGE, CONTAINER_STAGE
    result = OUT / "results_round1.json"
    # Each run owns only the directories it successfully created.
    host_owned = container_owned = False
    evidence = {"node": "110", "container": CONTAINER, "du_before": host("du -sh /tmp")}
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        local = Path(tmp)
        try:
            host(f"mkdir -m 700 {h}")
            host_owned = True
            host(container(f"mkdir -m 700 {c}"))
            container_owned = True
            fleet("put", h, Path(__file__), Path(__file__).with_suffix(".cu"), ROOT / "scripts/probe_trace_utils.py",
                  ROOT / "perf_modeler/c550_harness/operator_trace.py", OUT / "plan_round1.json")
            host(f"cd {h} && mkdir -p perf_modeler/c550_harness && mv operator_trace.py perf_modeler/c550_harness/ && "
                 "touch perf_modeler/__init__.py perf_modeler/c550_harness/__init__.py && "
                 f"docker cp {h}/. {CONTAINER}:{c}/ && " + container(f"cd {c} && mkdir -p home tmp cache"))
            try:
                log = host(f"cd {h} && python3 -B {Path(__file__).name} _node > capture.log 2>&1 || "
                           "{ code=$?; tail -40 capture.log; exit $code; }; cat capture.log", timeout=7200)
                print(log, flush=True)
            finally:
                if host(f"test ! -f {h}/gpu_round1.json || echo selected") == "selected":
                    fleet("get", f"{h}/gpu_round1.json", local / "gpu.json")
                    evidence.update(json.loads((local / "gpu.json").read_bytes()))
            archive = result.name + ".gz"
            host(f"docker cp {CONTAINER}:{c}/{archive} {h}/{archive}")
            fleet("get", f"{h}/{archive}", local / archive)
            (local / result.name).write_bytes(gzip.decompress((local / archive).read_bytes()))
            (local / result.name).replace(result)
            (local / archive).replace(OUT / archive)
        finally:
            try:
                if container_owned:
                    host(container(f"rm -rf -- {c} && test ! -e {c}"))
                    evidence["container_scratch_removed"] = True
            finally:
                if host_owned:
                    host(f"rm -rf -- {h} && test ! -e {h}")
                    evidence["host_scratch_removed"] = True
                evidence["du_after"] = host("du -sh /tmp")
                write_json(OUT / "transport_round1.json", evidence)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "replan", "eval", "_node", "_capture"),
                        help="plan/replan write local predictions and specs; eval measures the saved plan on .110")
    cmd = parser.parse_args().command
    if cmd in ("plan", "replan"):
        build_plan()
    elif cmd == "_node":
        run_on_node()
    elif cmd == "_capture":
        _capture()
    else:
        result = json.loads(evaluate_remote().read_bytes())
        assert len(result["rows"]) == len(SPECS)
        assert all(r["precision_ok"] and r["dim3_strategy_maca"]["geometry_lock"]["exact_match"]
                   for r in result["rows"]), "See per-implementation precision and measured geometry in results_round1.json"


if __name__ == "__main__":
    main()
