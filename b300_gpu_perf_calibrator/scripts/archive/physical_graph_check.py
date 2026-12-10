"""Run the same RMSNorm input and seed on assigned physical devices for comparison."""
import json
import os
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from perf_modeler.catalog.registry import generate_operator_configs
from perf_modeler.c550_harness.distributed_benchmark_runner import _execute_reference_on_c550_gpu
from perf_modeler.c550_harness.single_observations import case_seed, device_identity

device = torch.device("cuda:0")
spec = generate_operator_configs("llm_s01_rmsnorm")[8]
torch.manual_seed(case_seed(spec))
row = {
    "device": device_identity(torch, device), "op_id": spec.op_id, "config_id": spec.config_id,
    "input_seed": case_seed(spec), "check_replay": True, "capture_stream": "mcStreamCreateWithFlags",
}
flush = torch.zeros(16 * 1024 * 1024, dtype=torch.int32, device=device)
event, graph, tag = _execute_reference_on_c550_gpu(torch, spec, device, flush, timing_backend="both", observations=row)
row.update(actual_c550_event_us=event, actual_c550_graph_us=graph, reference_dispatch_tag=tag)
output = Path("build/physical") / socket.gethostname() / (os.environ["MACA_VISIBLE_DEVICES"] + ".json")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(row, indent=2))
print(event, graph, output, flush=True)
# All GPU work and the JSON write have completed; PyTorch teardown may reacquire
# its global stream pool on busy MACA 3.7 hosts.
os._exit(0 if event is not None and graph is not None else 1)
