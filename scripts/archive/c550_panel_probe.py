"""Measure mcBLAS projections and realize selected tiles with the same BF16 inputs on C550."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import socket
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perf_modeler.c550_harness.operator_trace import extract_invocations
from operator_pmu_control import sample_pmu

COUNTERS = ("l2_read_transactions", "l2_write_transactions", "global_load_requests",
            "global_store_requests", "dram_read_transactions", "dram_write_transactions", "inst_executed")


def collect_one(torch, forecast, realize, wave_size, flush):
    (m, k), (n, _) = forecast["shapes"]
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
    y = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    strategy = forecast["estimate"]["selected"]["strategy"]
    calls = {"mcblas": lambda: torch.mm(x, w.T, out=y)}
    if realize:
        from operator_panel_gemm import make_launch
        calls["triton_tile"] = make_launch(x, w, y, strategy, wave_size)
        for name, candidate in forecast.get("alternatives", {}).items():
            calls[name] = make_launch(x, w, y, candidate["strategy"], wave_size)
    calls["mcblas"]()
    reference = y.clone()
    model = {"predicted_body_us": forecast["estimate"]["device_body_us"], "strategy": strategy,
             "resources": forecast["estimate"]["selected"]["stages"][0]}
    result = {"shapes": forecast["shapes"], "model": model,
              "alternatives": forecast.get("alternatives", {}), "implementations": {}}
    for name, fn in calls.items():
        compiled = fn()
        quality = {"differing_elements_vs_mcblas": int((y != reference).sum().item()),
                   "max_abs_vs_mcblas": (y.float()-reference.float()).abs().max().item()}
        idx_m = sorted({0, m//2, m-1})
        idx_n = sorted({0, n//2, n-1})
        oracle = (x[idx_m].cpu().double() @ w[idx_n].cpu().double().T).to(torch.bfloat16).float()
        got = y[idx_m][:, idx_n].cpu().float()
        quality["sample_max_abs_vs_fp64_rounded"] = (got-oracle).abs().max().item()
        quality["sample_rows"], quality["sample_cols"] = idx_m,idx_n
        torch.testing.assert_close(got, oracle, atol=.125, rtol=.02)
        torch.testing.assert_close(y.float(), reference.float(), atol=.125, rtol=.02)
        result["implementations"][name] = {"numerics": quality}
        if name != "mcblas":
            asm = compiled.asm
            result["implementations"][name]["compiler"] = {
                key: {"sha256": hashlib.sha256(str(asm[key]).encode()).hexdigest(),
                      "markers": [line.strip()[:300] for line in str(asm[key]).splitlines()
                                  if any(op in line.lower() for op in ("mma.", "mfma", "mxc.mma", "num-warps", "threads-per-warp", "ldg_128b", "ldg_b128_bsm"))][:22]}
                for key in ("ttgir", "llir") if key in asm}
        for _ in range(5):
            fn()
    torch.cuda.synchronize()
    markers = []
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as prof:
        for index in range(11):
            order = list(calls) if index % 2 == 0 else list(reversed(calls))
            for name in order:
                marker = f"{name}/{index}"
                with torch.profiler.record_function(marker):
                    calls[name]()
                markers.append(marker)
    torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "trace.json"
        prof.export_chrome_trace(str(trace))
        invocations = extract_invocations(json.loads(trace.read_bytes())["traceEvents"], markers)
    def prepare():
        flush.fill_(1)
        torch.cuda.synchronize()
    for name, fn in calls.items():
        group = result["implementations"][name]
        group["invocations"] = [invocations[marker] for marker in markers if marker.startswith(name+"/")]
        group["counters"] = sample_pmu(torch, fn, prepare, repeats=3, metrics=COUNTERS)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior", required=True, type=Path)
    p.add_argument("--controls", type=Path)
    p.add_argument("--wave-size", required=True, type=int)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    import torch
    torch.cuda.set_device(0)
    torch.manual_seed(71129)
    props = torch.cuda.get_device_properties(0)
    flush = torch.empty(32*1024**2,device="cuda",dtype=torch.uint8)
    sources = [a.prior] + ([a.controls] if a.controls else [])
    report = {"host":socket.gethostname(), "device":props.name,"uuid":str(props.uuid),"torch":torch.__version__,
              "captured_utc":datetime.now(timezone.utc).isoformat(), "counter_flush_bytes":flush.numel(),
              "source_plans":[{"file":p.name,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in sources],"cases":[]}
    for source in sources:
        for index,case in enumerate(json.loads(source.read_text())["cases"]):
            # The original two underestimates are implementation comparisons.
            # The prospectively forecast M sweep uses the unmodified library.
            realize = bool(case.get("alternatives")) or (source == a.prior and index in (2,3))
            print(case["shapes"],"realize",realize,flush=True)
            report["cases"].append(collect_one(torch,case,realize,a.wave_size,flush))
            with gzip.open(a.out,"wt") as handle:
                json.dump(report,handle,separators=(",",":"))


if __name__=="__main__":
    main()
