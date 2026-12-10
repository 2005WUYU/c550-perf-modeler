"""Replay each score pipeline on the same dense logits to measure device requests and traffic."""

import gzip
import json
from pathlib import Path
from statistics import median

import torch
from c550_mla_capture import normalize_rows, softcap_table
from c550_source_candidates import trace_pair
from operator_pmu_control import sample_pmu
from perf_modeler.c550_harness.operator_trace import extract_invocations


@torch.inference_mode()
def main():
    manifest = json.loads(Path("build/operator_evidence/mla-user-manifest.json").read_text())
    case = manifest["cases"][0]
    b, q, _ = case["inputs"]["x"]["shape"]
    h = 16
    s = case["inputs"]["attn_mask"]["shape"][-1]
    d = case["inputs"]["w_uq"]["shape"][0] // h
    torch.manual_seed(manifest["seed"])
    x = (torch.randn((b, h, q, s), device="cuda") * d**0.5).bfloat16()
    mask = torch.randn((1, 1, q, s), device="cuda").bfloat16()
    table = softcap_table(d)

    def logits():
        return 50.0 * torch.tanh((x * (d**-0.5)) / 50.0) + mask

    def staged():
        return logits().softmax(-1)

    def strict():
        return normalize_rows(x, mask, table, d, False, True).softmax(-1)

    def row():
        return normalize_rows(x, mask, table, d, False)

    ops = dict(eager=staged, row_math_logits=strict, row_math=row)
    reference = staged()
    logit_ref = logits()
    logit_diff = (logit_ref != normalize_rows(x, mask, table, d, False, True)).sum().item()
    checks = {
        k: dict(
            unequal=int((fn() != reference).sum().item()),
            max_abs=float((fn().float() - reference).abs().max().item()),
        )
        for k, fn in ops.items()
    }
    marks, trace = trace_pair(ops, 7)
    inv = extract_invocations(trace, [m for lst in marks.values() for m in lst])
    metrics = (
        "global_load_requests",
        "global_store_requests",
        "dram_read_bytes",
        "dram_write_bytes",
        "l2_read_transactions",
        "inst_executed",
    )
    flush = torch.empty(32 * 1024**2, dtype=torch.uint8, device="cuda")

    def cold():
        flush.fill_(1)
        torch.cuda.synchronize()

    counts = {name: sample_pmu(torch, fn, cold, 3, metrics) for name, fn in ops.items()}
    result = dict(
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        shape=list(x.shape),
        logit_differences=logit_diff,
        checks=checks,
        counts=counts,
        markers=marks,
        trace_events=trace,
        metric_scope="cold planned replay, all launches per score pipeline",
    )
    with gzip.open("mla-score-traffic.json.gz", "wt") as dest:
        json.dump(result, dest, separators=(",", ":"))
    print("logit_differences", logit_diff, checks)
    print(
        {k: round(median(sum(e["duration_us"] for e in inv[m]) for m in seq), 3) for k, seq in marks.items()}
    )
    for k in counts:
        print(k, counts[k]["sdk_counts"])


if __name__ == "__main__":
    main()
