"""Run 5-stage causal phase ablation for paged SIMT decode on C550."""
import argparse
import ctypes
import gzip
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
import torch

from c550_source_candidates import trace_pair
from operator_pmu_control import sample_pmu
from perf_modeler.c550_harness.operator_trace import extract_invocations

# Stage IDs in c550_paged_phase_ablation.cu:
# 0: S0_empty
# 1: S1a_qk_linear (contiguous, no table load)
# 2: S1b_qk_paged  (table lookup + random page stride)
# 3: S2_qk_max     (+ K shfl + CTA max reduction & barriers)
# 4: S3_exp_v      (+ expf + V loads + p*V FMA, no PV reduce/barrier)
# 5: S4_full       (+ PV wave/CTA reduce + barriers + normalize + packed store)
STAGES = (
    (0, "S0_empty"),
    (1, "S1a_qk_linear"),
    (2, "S1b_qk_paged"),
    (3, "S2_qk_max"),
    (4, "S3_exp_v"),
    (5, "S4_full_packed"),
)

# (ell, heads, kv_heads, depth, page_size, panel, stripe, wave_list)
CASES = (
    (139, 12, 3, 32, 32, 139, 16, (1, 8)),
    (233, 6, 2, 64, 16, 128, 16, (1, 8)),
    (797, 12, 3, 128, 32, 797, 16, (4, 8)),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("ablation.json.gz"))
    args = parser.parse_args()

    configs = []
    for ell, h, hk, d, pg, panel, stripe, wave_list in CASES:
        items_per_lane = min(8, stripe, d)
        for waves in wave_list:
            threads = waves * 64
            for stage_id, stage_name in STAGES:
                cfg = (d, stripe, items_per_lane, threads, panel, pg, ell, h, hk, stage_id)
                configs.append((cfg, stage_name))

    lines = []
    for idx, (cfg, _) in enumerate(configs):
        d, stripe, _, threads, _, _, _, h, _, _ = cfg
        params = ",".join(str(v) for v in cfg)
        lines.append(
            f"case {idx}: paged_phase_ablation<{params}><<<dim3({d // stripe},{h}),{threads},0,stream>>>(q,pool,table,out); break;"
        )
    Path("ablation_launches.inc").write_text("\n".join(lines))
    gcc = subprocess.check_output(["g++", "-dumpversion"], text=True).split(".")[0].strip()
    cu = str(Path(__file__).with_suffix(".cu"))
    base = ["mxcc", f"-gcc-version={gcc}", "-x", "maca", "-std=c++17", "-O3", "-I.", cu]
    subprocess.run(base + ["-fPIC", "-shared", "-lmcruntime", "-o", "ablation.so"], check=True)
    subprocess.run(base + ["-maca-device-only", "-S", "-emit-llvm", "-o", "ablation.ll"], check=True)

    lib = ctypes.CDLL(str(Path("ablation.so").resolve()))
    lib.run_ablation.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 5

    dev = "cuda"
    bf = torch.bfloat16
    torch.manual_seed(98912)
    stream = torch.cuda.current_stream().cuda_stream
    props = torch.cuda.get_device_properties(0)
    results = []
    pmu_metrics = (
        "global_load_requests",
        "global_store_requests",
        "shared_load_transactions",
        "dram_read_transactions",
        "l2_read_transactions",
    )

    idx_map = {cfg: idx for idx, (cfg, _) in enumerate(configs)}
    for ell, h, hk, d, pg, panel, stripe, wave_list in CASES:
        items_per_lane = min(8, stripe, d)
        cap = math.ceil(ell / pg) * 2 + 3
        q = torch.randn((1, h, d), dtype=bf, device=dev)
        pool = torch.randn((cap, pg, hk, 2 * d), dtype=bf, device=dev)
        chosen_pages = torch.randperm(cap)[: math.ceil(ell / pg)]
        tab = torch.zeros((1, math.ceil(ell / pg)), dtype=torch.int32, device=dev)
        tab[0] = chosen_pages.int()
        out = torch.empty_like(q)
        linear_pool = pool.index_select(0, chosen_pages.to(dev)).contiguous()

        for waves in wave_list:
            threads = waves * 64
            methods = {}
            for stage_id, stage_name in STAGES:
                cfg = (d, stripe, items_per_lane, threads, panel, pg, ell, h, hk, stage_id)
                idx = idx_map[cfg]
                src_pool = linear_pool if stage_id == 1 else pool
                def launch(idx=idx, src_pool=src_pool):
                    rc = lib.run_ablation(idx, q.data_ptr(), src_pool.data_ptr(), tab.data_ptr(), out.data_ptr(), stream)
                    if rc:
                        raise RuntimeError(f"MACA ablation status {rc}")
                methods[stage_name] = launch

            # Verify S4 precision against FP32 CPU reference
            k_full, v_full = linear_pool.flatten(0, 1)[:ell].chunk(2, -1)
            q_cpu = q[0].cpu().float()
            k_cpu = k_full.cpu().float().repeat_interleave(h // hk, 1).transpose(0, 1)
            v_cpu = v_full.cpu().float().repeat_interleave(h // hk, 1).transpose(0, 1)
            ref = torch.softmax((q_cpu.unsqueeze(1) @ k_cpu.transpose(-1, -2)) * (d ** -0.5), dim=-1) @ v_cpu
            ref_bf16 = ref.squeeze(1).bfloat16().cuda()
            methods["S4_full_packed"]()
            torch.cuda.synchronize()
            within_bf16 = torch.allclose(out[0], ref_bf16, rtol=0.016, atol=1e-5)

            prime = methods["S4_full_packed"]
            tags, raw = trace_pair(methods, 11, before_each=prime)
            inv = extract_invocations(raw, [m for ls in tags.values() for m in ls])
            stages_out = {}
            for _, stage_name in STAGES:
                calls = [inv[m] for m in tags[stage_name]]
                durs = [sum(e["duration_us"] for e in call) for call in calls]
                first = calls[0][0]["details"] if calls and calls[0] else {}
                pmu = sample_pmu(
                    torch,
                    methods[stage_name],
                    lambda: (prime(), torch.cuda.synchronize()),
                    2,
                    pmu_metrics,
                )
                stages_out[stage_name] = {
                    "median_us": median(durs),
                    "samples_us": durs,
                    "n_regs": first.get("registers per thread"),
                    "shared_bytes": first.get("shared memory"),
                    "grid": first.get("grid"),
                    "block": first.get("block"),
                    "sdk_counts": pmu["sdk_counts"],
                }
            results.append({
                "kv_len": ell, "heads": h, "kv_heads": hk, "depth": d, "page_size": pg,
                "panel": panel, "stripe": stripe, "waves": waves,
                "s4_within_bf16": bool(within_bf16),
                "stages": stages_out,
            })
            print(
                f"KV={ell} W={waves} ok={within_bf16}: " +
                " | ".join(f"{s}={stages_out[s]['median_us']:.3f}(r={stages_out[s]['n_regs']})" for _, s in STAGES),
                flush=True,
            )

    payload = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "device": props.name,
        "uuid": str(props.uuid),
        "cases": results,
    }
    with gzip.open(args.output, "wt") as f:
        json.dump(payload, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
