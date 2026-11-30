"""Trace the outlying Eager/Graph sample to the FP64 sum of its actual inputs."""
import inspect
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from perf_modeler.catalog.registry import generate_operator_configs
from perf_modeler.c550_harness.distributed_benchmark_runner import build_reference_closure
from perf_modeler.c550_harness.maca_capture import capture_single_stream, maca_stream
from perf_modeler.c550_harness.single_observations import case_seed, device_identity

spec = next(s for s in generate_operator_configs("rec_c02_tbe_backward_grad_scatter_dedup")
            if s.config_id == "cfg08_B1024_L50_D64_hot80")
device = torch.device("cuda:0")
torch.manual_seed(case_seed(spec))
fn, tag = build_reference_closure(torch, spec, device)
v = inspect.getclosurevars(fn).nonlocals
idx = v["skew_idx"].cpu()
grad = v["grad_out"]
positions = [(0, 0), (16384, 0), (32767, 63)]
# The three original comparisons span one hot bin and two ordinary bins.
oracle = []
for row, col in positions:
    contributions = grad[:, col].cpu()[idx == row].double()
    oracle.append({"position": [row, col], "count": contributions.numel(),
                   "sum_fp64": contributions.sum().item(), "sum_abs": contributions.abs().sum().item()})
def take(output):
    return [output[r, c].item() for r, c in positions]
event = [take(fn()) for _ in range(10)]
with maca_stream(torch, device) as stream:
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with capture_single_stream(torch, stream, graph):
        target = fn()
    replays = []
    for _ in range(10):
        graph.replay()
        replays.append(take(target))
    del target, graph
result = {"device": device_identity(torch, device), "op_id": spec.op_id, "config_id": spec.config_id,
          "source_runtime_dtype": str(grad.dtype), "contract_source_dtype": spec.tensor_map()["GradOut"].dtype.value,
          "seed": case_seed(spec), "oracle": oracle, "eager": event, "graph": replays, "dispatch": tag}
path = Path("build/single_hot_scatter_fp64.json")
path.write_text(json.dumps(result, indent=2))
print(path, flush=True)
os._exit(0)
