"""Profile the same installed reference and timing route as a verification row."""
import argparse
from contextlib import ExitStack
import json
import math
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from perf_modeler.catalog.registry import generate_operator_configs
from perf_modeler.c550_harness.distributed_benchmark_runner import build_reference_closure
from perf_modeler.c550_harness.pmu import Events
from perf_modeler.c550_harness.maca_capture import capture_single_stream, maca_stream
from perf_modeler.c550_harness.single_observations import case_seed

METRICS = [
    'dram_read_bytes', 'dram_write_bytes', 'achieved_occupancy', 'global_hit_rate',
    'l2_read_transactions', 'l2_write_transactions', 'single_precision_fu_utilization',
    'special_fu_utilization', 'inst_fp_32', 'flop_count_sp_special',
    'global_atomic_requests', 'stall_memory_dependency', 'stall_pipe_busy', 'ipc',
]

def sample_clocks(physical_device, stop, samples):
    while not stop.is_set():
        exe = subprocess.run(['mx-smi', '-i', str(physical_device), '--show-clock', '--show-usage'],
                             text=True, capture_output=True)
        samples.append({'time_ns':time.time_ns(), 'output':exe.stdout, 'rc':exe.returncode})
        stop.wait(.1)

def collect_profile(report, fn, run, prepare, times, physical_device):
    stop = threading.Event()
    thread = threading.Thread(target=sample_clocks,args=(physical_device,stop,report['clocks']),daemon=True)
    thread.start()
    try:
        events = Events(0, METRICS)
        report['metric_errors'].extend(events.issues)
        totals = {}
        for eid, label in events.labels.items():
            try:
                raw = events.measure(eid,fn,prepare)
                if min(s['total'] for s in raw['samples']) >= 0:
                    totals[eid] = int(raw['median_total'])
                report['raw_events'][eid] = dict(name=label, **raw)
            except RuntimeError as exc:
                report['metric_errors'].append(dict(event=label,error=str(exc)))
        for name, ids in events.metrics.items():
            if not ids or not all(e in totals for e in ids):
                continue
            try:
                value=events.evaluate(name, totals, round(median(times)*1000))
                if math.isfinite(value):
                    report['metrics'][name] = dict(value=value,raw_events=ids)
            except RuntimeError as exc:
                report['metric_errors'].append(dict(metric=name,error=str(exc)))
    finally:
        stop.set()
        thread.join()
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            run()
            torch.cuda.synchronize()
        with tempfile.TemporaryDirectory() as tmpdir:
            trace=Path(tmpdir)/'trace.json'
            prof.export_chrome_trace(str(trace))
            report['kernels']=[{'name':e['name'],'duration_us':e.get('dur'),'args':e.get('args')}
                               for e in json.loads(trace.read_bytes())['traceEvents']
                               if e.get('cat')=='kernel']
    except (ValueError, RuntimeError, KeyError) as exc:
        report['trace_error']=str(exc)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--op', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--backend', choices=('graph','event'), required=True)
    ap.add_argument('--physical-device', required=True, type=int)
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()
    sp = next(s for s in generate_operator_configs(args.op) if s.config_id == args.config)
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.manual_seed(case_seed(sp))
    fn, tag = build_reference_closure(torch, sp, device)
    if fn is None:
        raise ValueError(tag)
    flush = torch.empty(16*1024*1024,device=device,dtype=torch.int)
    def prepare():
        flush.fill_(1)
        torch.cuda.synchronize()
    for _ in range(3):
        out = fn()
    torch.cuda.synchronize()
    run = fn
    resources = ExitStack()
    if args.backend == 'graph':
        stream = resources.enter_context(maca_stream(torch,device))
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fn()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with capture_single_stream(torch, stream, graph):
            out = fn()
        run = graph.replay
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    times = []
    for _ in range(5):
        prepare()
        start.record()
        run()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end)*1000)
    report = dict(op_id=args.op, config_id=args.config, timing_backend=args.backend, dispatch=tag,
                  torch_version=torch.__version__, device=str(torch.cuda.get_device_properties(0)),
                  physical_device=args.physical_device, source='MACA libmcpti.so',
                  captured_at=datetime.now(timezone.utc).isoformat(), isolated_samples_us=times,
                  pmu_dispatch="eager reference closure", trace_dispatch=args.backend,
                  method="Three isolated eager deltas per raw event. 64 MiB flush before reset. SDK output with its native scaling.",
                  metric_errors=[], metrics={}, raw_events={}, clocks=[])
    collect_profile(report, fn, run, prepare, times, args.physical_device)
    resources.close()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False))
    print(args.op,args.config, len(report['raw_events']),len(report['metrics']),
          len(report.get('kernels',[])),flush=True)
if __name__ == '__main__':
    main()
