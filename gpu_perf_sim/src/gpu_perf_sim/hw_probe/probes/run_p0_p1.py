#!/usr/bin/env python3
"""Compile, introspect, execute, and validate Phase 1 Probes P0 & P1 (Fields 01-14 + residency_topology) on GPU 0."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

PROBES_DIR = Path(__file__).resolve().parent
SRC_ROOT = PROBES_DIR.parents[2]
PROJECT_ROOT = SRC_ROOT.parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from gpu_perf_sim.hw_probe.archive import (  # noqa: E402
    DeterministicProfileBuilder,
    EvidenceArchiveWriter,
    ProbeRecord,
    verify_archive,
)
from gpu_perf_sim.hw_probe.extensions.introspection.maca_asm_parser import (  # noqa: E402
    DEFAULT_MXCC_PATH,
    compile_maca_binary,
    compile_xcore1000_assembly,
    get_mxcc_version,
    parse_xcore1000_asm_file,
    sha256_file,
)
from gpu_perf_sim.op_sim.profile import (  # noqa: E402
    CaptureEnvironment,
    CurvePayload,
    EvidenceValue,
    RegisterPool,
    ResidencyTopology,
    SCHEMA_VERSION_V1,
    SharedMemoryPool,
    TargetIdentity,
    validate_hardware_profile,
)


DEFAULT_BUILD_DIR: Path = PROJECT_ROOT / "build" / "phase1_p0_p1"
DEFAULT_OUT_JSON: Path = PROJECT_ROOT / "build" / "phase1_capture" / "part_p0_p1.json"

COMPILE_FLAGS: Tuple[str, ...] = ("-gcc-version=11", "-x", "maca", "-std=c++17", "-O3")

_RES_MANGLE_RE = re.compile(
    r"_Z20p10_residency_kernelILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELb([01])EE"
)
_MIX_MANGLE_RE = re.compile(
    r"_Z21p10_mixed_smem_kernelILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELb([01])EE"
)
_SPILL_MANGLE_RE = re.compile(
    r"_Z24p10_spill_witness_kernelILi(\d+)ELi(\d+)ELi(\d+)EE"
)


def query_mxsmi_telemetry(visible_device: int = 0) -> Dict[str, Any]:
    """Query non-intrusive temperature, power, driver, and SDK versions from mx-smi."""
    info: Dict[str, Any] = {
        "driver_version": "",
        "sdk_version": "",
        "temperature_c": None,
        "power_w": None,
    }
    try:
        env = dict(os.environ)
        env["MACA_VISIBLE_DEVICES"] = str(visible_device)
        res = subprocess.run(
            ["mx-smi"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if res.returncode != 0:
            return info
        text = res.stdout
        m_drv = re.search(r"Kernel Mode Driver Version:\s*([0-9A-Za-z._-]+)", text)
        if m_drv:
            info["driver_version"] = m_drv.group(1)
        m_sdk = re.search(r"MACA Version:\s*([0-9A-Za-z._-]+)", text)
        if m_sdk:
            info["sdk_version"] = m_sdk.group(1)
        m_temp = re.search(r"\b(\d+(?:\.\d+)?)C\b", text)
        if m_temp:
            info["temperature_c"] = float(m_temp.group(1))
        m_pwr = re.search(r"\b(\d+(?:\.\d+)?)W\s*/\s*\d+(?:\.\d+)?W\b", text)
        if m_pwr:
            info["power_w"] = float(m_pwr.group(1))
    except Exception:
        pass
    return info


def predict_blocks_from_residency_topology(
    topo: ResidencyTopology,
    *,
    wave_width: int,
    threads_per_cta: int,
    register_demands: Mapping[str, int],
    static_smem_bytes: int,
    dynamic_smem_bytes: int,
) -> Dict[str, Any]:
    """Evaluate the portable Gate 0 Section 1.3 residency capacity equation."""
    b_block = topo.max_blocks_per_cu
    b_thread = topo.max_threads_per_cu // threads_per_cta
    waves_per_cta = math.ceil(threads_per_cta / wave_width)

    per_pool_waves: Dict[str, int] = {}
    per_pool_alloc: Dict[str, int] = {}
    partition_counts: List[int] = []

    for rp in topo.register_pools:
        partition_counts.append(rp.partition_count)
        demand = int(register_demands.get(rp.pool_id, 0) or 0)
        if demand <= 0:
            per_pool_alloc[rp.pool_id] = 0
            per_pool_waves[rp.pool_id] = topo.max_waves_per_partition
        else:
            alloc = rp.allocation_quantum * math.ceil(demand / rp.allocation_quantum)
            per_pool_alloc[rp.pool_id] = alloc
            per_pool_waves[rp.pool_id] = min(
                topo.max_waves_per_partition,
                rp.capacity_per_partition // alloc,
            )

    part_count = partition_counts[0] if partition_counts else 1
    w_partition = min([topo.max_waves_per_partition, *per_pool_waves.values()])
    b_regs = (part_count * w_partition) // waves_per_cta

    b_shared = b_block
    smem_alloc_by_pool: Dict[str, int] = {}
    for sp in topo.shared_memory_pools:
        avail = sp.capacity_bytes - sp.reserved_bytes
        q = sp.allocation_quantum_bytes
        if sp.combine_rule == "sum_then_round":
            tot = static_smem_bytes + dynamic_smem_bytes
            s_alloc = q * math.ceil(tot / q) if tot > 0 else 0
        else:
            s_stat = q * math.ceil(static_smem_bytes / q) if static_smem_bytes > 0 else 0
            s_dyn = q * math.ceil(dynamic_smem_bytes / q) if dynamic_smem_bytes > 0 else 0
            s_alloc = s_stat + s_dyn
        smem_alloc_by_pool[sp.pool_id] = s_alloc
        if s_alloc > avail:
            b_pool = 0
        elif s_alloc > 0:
            b_pool = avail // s_alloc
        else:
            b_pool = b_block
        b_shared = min(b_shared, b_pool)

    b_cap = min(b_block, b_thread, b_regs, b_shared)

    if b_cap == b_shared and b_shared < min(b_block, b_thread, b_regs):
        limiting = "shared_memory"
    elif b_cap == b_regs and b_regs < min(b_block, b_thread):
        limiting = "registers"
        min_pools = [pid for pid, wp in per_pool_waves.items() if wp == w_partition and wp < topo.max_waves_per_partition]
        if len(min_pools) == 1:
            limiting = f"register_pool:{min_pools[0]}"
    elif b_cap == b_thread and b_thread < b_block:
        limiting = "thread_slots"
    else:
        limiting = "block_or_wave_slots"

    return {
        "B_model_capacity": b_cap,
        "w_partition": w_partition,
        "waves_per_cta": waves_per_cta,
        "B_block": b_block,
        "B_thread": b_thread,
        "B_regs": b_regs,
        "B_shared": b_shared,
        "register_allocated": per_pool_alloc,
        "register_waves_per_partition": per_pool_waves,
        "shared_allocated": smem_alloc_by_pool,
        "limiting_resource": limiting,
    }


def compute_b_metadata_from_asm(
    asm_meta: Mapping[str, Any],
    *,
    threads_per_cta: int,
    dynamic_smem_bytes: int,
    wave_width: int,
    max_blocks_per_cu: int,
    max_threads_per_cu: int,
    partitions_per_cu: int,
    shared_mem_per_cu: int,
    smem_combine_rule: str,
    smem_quantum_bytes: int = 512,
) -> int:
    """Derive independent structural/ELF CTA residency upper bound B_metadata."""
    waves_per_cta = math.ceil(threads_per_cta / wave_width)
    w_peu = int(asm_meta.get("max_warps_per_peu") or 8)
    blocks_per_ap = asm_meta.get("blocks_per_ap")
    elf_block_cap = int(blocks_per_ap) * 2 if blocks_per_ap is not None else max_blocks_per_cu
    b_block = min(max_blocks_per_cu, elf_block_cap)
    b_thread = max_threads_per_cu // threads_per_cta
    b_wave_reg = (partitions_per_cu * w_peu) // waves_per_cta

    static_raw = int(asm_meta.get("lds_raw_bytes") or 0)
    if smem_combine_rule == "sum_then_round":
        tot_s = static_raw + dynamic_smem_bytes
        s_alloc = smem_quantum_bytes * math.ceil(tot_s / smem_quantum_bytes) if tot_s > 0 else 0
    else:
        s_st = int(asm_meta.get("bsm_allocated_bytes") or 0)
        s_dy = (
            smem_quantum_bytes * math.ceil(dynamic_smem_bytes / smem_quantum_bytes)
            if dynamic_smem_bytes > 0
            else 0
        )
        s_alloc = s_st + s_dy

    if s_alloc == 0:
        b_smem = b_block
    elif s_alloc > shared_mem_per_cu:
        b_smem = 0
    else:
        b_smem = shared_mem_per_cu // s_alloc

    return min(b_block, b_thread, b_wave_reg, b_smem)


def map_p10_tags_to_asm(asm_kernels: Mapping[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    by_tag: Dict[str, Dict[str, Any]] = {}
    for sym, meta in asm_kernels.items():
        m_res = _RES_MANGLE_RE.search(sym)
        if m_res:
            t, n, s, sf, h = m_res.groups()
            by_tag[f"RES_T{t}_N{n}_S{s}_SF{sf}_H{h}"] = meta
            continue
        m_mix = _MIX_MANGLE_RE.search(sym)
        if m_mix:
            t, n, s, sf, h = m_mix.groups()
            by_tag[f"MIX_T{t}_N{n}_S{s}_SF{sf}_H{h}"] = meta
            continue
        m_sp = _SPILL_MANGLE_RE.search(sym)
        if m_sp:
            t, mb, n = m_sp.groups()
            by_tag[f"SPILL_T{t}_MB{mb}_N{n}"] = meta
    return by_tag


def summarize_kernel_asm_group(
    asm_kernels: Mapping[str, Mapping[str, Any]],
    *,
    exclude_substrings: Sequence[str] = (),
    only_substrings: Sequence[str] = (),
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Aggregate emitted_instruction_summary and resource_attributes across matching kernels."""
    selected: List[Mapping[str, Any]] = []
    for sym, meta in sorted(asm_kernels.items()):
        if any(ex in sym for ex in exclude_substrings):
            continue
        if only_substrings and not any(inc in sym for inc in only_substrings):
            continue
        selected.append(meta)

    tot_inst = 0
    tot_spill_ops = 0
    has_spill = False
    tot_barrier = 0
    tot_bperm = 0
    tot_lds = 0
    tot_fma = 0
    max_mt = 0
    max_st = 0
    max_lds_bytes = 0
    max_priv_bytes = 0

    for m in selected:
        ic = m.get("instruction_counts") or {}
        tot_inst += int(ic.get("total_instructions", 0))
        tot_spill_ops += int(m.get("spill_op_count", 0))
        if m.get("has_spill"):
            has_spill = True
        tot_barrier += int(ic.get("barrier", 0))
        tot_bperm += int(ic.get("bperm", 0))
        tot_lds += int(ic.get("lds", 0))
        tot_fma += int(ic.get("fma", 0))
        max_mt = max(max_mt, int(m.get("num_mt_regs") or 0))
        max_st = max(max_st, int(m.get("num_st_regs") or 0))
        max_lds_bytes = max(max_lds_bytes, int(m.get("lds_raw_bytes") or 0))
        max_priv_bytes = max(max_priv_bytes, int(m.get("private_size") or 0))

    emitted = {
        "kernel_count": len(selected),
        "total_instructions": tot_inst,
        "has_spill": has_spill,
        "spill_ops": tot_spill_ops,
        "barrier_ops": tot_barrier,
        "bperm_ops": tot_bperm,
        "lds_ops": tot_lds,
        "fma_ops": tot_fma,
    }
    resources = {
        "max_num_mt_regs": max_mt,
        "max_num_st_regs": max_st,
        "max_static_shared_bytes": max_lds_bytes,
        "max_private_bytes": max_priv_bytes,
    }
    return emitted, resources


def compile_and_execute_probe(
    probe_stem: str,
    *,
    build_dir: Path,
    visible_gpu: int,
    reuse_build: bool = False,
    extra_cli_args: Sequence[str] = (),
) -> Dict[str, Any]:
    """Compile `.s` + binary for `probe_stem`, parse assembly metadata, and execute on `MACA_VISIBLE_DEVICES`."""
    cu_path = PROBES_DIR / f"{probe_stem}.cu"
    if not cu_path.is_file():
        raise FileNotFoundError(f"Missing probe source: {cu_path}")

    build_dir.mkdir(parents=True, exist_ok=True)
    asm_path = build_dir / f"{probe_stem}.s"
    bin_path = build_dir / probe_stem
    raw_json_path = build_dir / f"{probe_stem}_raw.json"
    stamp_path = build_dir / f"{probe_stem}.src_sha256"

    src_hash = sha256_file(cu_path)
    can_reuse = (
        reuse_build
        and asm_path.is_file()
        and bin_path.is_file()
        and stamp_path.is_file()
        and stamp_path.read_text(encoding="utf-8").strip() == src_hash
    )

    t_compile_start = time.monotonic()
    if not can_reuse:
        compile_xcore1000_assembly(cu_path, asm_path, include_dirs=(SRC_ROOT,))
        compile_maca_binary(cu_path, bin_path, include_dirs=(SRC_ROOT,))
        stamp_path.write_text(src_hash + "\n", encoding="utf-8")
    compile_sec = time.monotonic() - t_compile_start

    bin_hash = sha256_file(bin_path)
    asm_hash = sha256_file(asm_path)
    asm_kernels = parse_xcore1000_asm_file(asm_path, kernels_only=True)

    telem_pre = query_mxsmi_telemetry(visible_gpu)
    env = dict(os.environ)
    env["MACA_VISIBLE_DEVICES"] = str(visible_gpu)

    cmd = [str(bin_path), "--device", "0", "--out", str(raw_json_path), *extra_cli_args]
    t_run_start = time.monotonic()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False, timeout=300)
    run_sec = time.monotonic() - t_run_start
    if proc.returncode != 0:
        raise RuntimeError(
            f"Probe {probe_stem} exited with rc={proc.returncode}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    telem_post = query_mxsmi_telemetry(visible_gpu)

    raw_output = json.loads(raw_json_path.read_text(encoding="utf-8"))
    if not raw_output.get("all_verified", False):
        raise RuntimeError(f"Probe {probe_stem} failed numerical or drift verification: {raw_json_path}")

    for s_key in ("sentinel_pre", "sentinel_post"):
        s_rep = raw_output.get(s_key) or {}
        if not s_rep.get("within_drift_budget", False) or not s_rep.get("numerical_valid", False):
            raise RuntimeError(f"Probe {probe_stem} {s_key} violated <=5% drift/numerical budget: {s_rep}")
        if float(s_rep.get("relative_drift", 1.0)) > 0.05:
            raise RuntimeError(f"Probe {probe_stem} {s_key} drift > 5%: {s_rep}")

    temps: List[float] = []
    for t_dict in (telem_pre, telem_post):
        if t_dict.get("temperature_c") is not None:
            temps.append(float(t_dict["temperature_c"]))

    return {
        "probe_stem": probe_stem,
        "source_path": str(cu_path),
        "asm_path": str(asm_path),
        "binary_path": str(bin_path),
        "raw_json_path": str(raw_json_path),
        "source_hash": src_hash,
        "asm_hash": asm_hash,
        "binary_hash": bin_hash,
        "compile_seconds": round(compile_sec, 4),
        "execute_seconds": round(run_sec, 4),
        "telemetry_pre": telem_pre,
        "telemetry_post": telem_post,
        "temperature_samples": temps,
        "asm_kernels": asm_kernels,
        "raw_output": raw_output,
    }


def run_all_p0_p1(
    *,
    visible_gpu: int = 0,
    build_dir: Path = DEFAULT_BUILD_DIR,
    out_json: Path = DEFAULT_OUT_JSON,
    reuse_build: bool = False,
) -> Dict[str, Any]:
    """Build, execute, analyze, and serialize Probes P0 & P1 into `part_p0_p1.json`."""
    t_session_start = time.monotonic()
    compiler_version = get_mxcc_version(DEFAULT_MXCC_PATH)

    p00 = compile_and_execute_probe("p00_inventory", build_dir=build_dir, visible_gpu=visible_gpu, reuse_build=reuse_build)
    p01 = compile_and_execute_probe("p01_dispatch", build_dir=build_dir, visible_gpu=visible_gpu, reuse_build=reuse_build)
    p10 = compile_and_execute_probe("p10_residency", build_dir=build_dir, visible_gpu=visible_gpu, reuse_build=reuse_build)
    p11 = compile_and_execute_probe("p11_sync_shared", build_dir=build_dir, visible_gpu=visible_gpu, reuse_build=reuse_build)

    # Verify cross-session sentinel baseline stability across all 4 sequential probes (<= 5%)
    sentinel_medians = [
        float(p["raw_output"]["sentinel_pre"]["baseline_median_us"])
        for p in (p00, p01, p10, p11)
    ] + [
        float(p["raw_output"]["sentinel_post"]["current_median_us"])
        for p in (p00, p01, p10, p11)
    ]
    ref_sentinel_us = sentinel_medians[0]
    cross_session_max_drift = max(abs(x - ref_sentinel_us) / ref_sentinel_us for x in sentinel_medians)
    if cross_session_max_drift > 0.05:
        raise RuntimeError(
            f"Cross-probe sentinel drift {cross_session_max_drift:.4%} exceeded 5% budget: {sentinel_medians}"
        )

    p00_raw = p00["raw_output"]
    p01_raw = p01["raw_output"]
    p10_raw = p10["raw_output"]
    p11_raw = p11["raw_output"]

    props = p00_raw["device_properties"]
    cu_count = int(props["compute_unit_count"])
    wave_width = int(props["wave_width"])
    max_tpb = int(props["max_threads_per_block"])
    max_tpcu = int(props["max_threads_per_cu"])
    dev_mem_bytes = int(props["device_memory_bytes"])
    max_smem_block = int(p10_raw["max_shared_block_validation"]["max_shared_bytes_per_block"])
    smem_per_cu = int(props["shared_mem_per_cu"])

    clk64_event_khz = float(p00_raw["timebase"]["clock64_vs_event_khz"]["median"])
    clk64_wall_khz = float(p00_raw["timebase"]["clock64_vs_wall_khz"]["median"])
    reported_khz = int(props["clock_rate_khz"])
    clock_mhz_sample = round(clk64_event_khz * 1e-3, 3)

    telem = p00["telemetry_pre"]
    raw_dev_name = str(props["name"]).strip()
    norm_dev_id = re.sub(r"[^a-z0-9]+", "_", raw_dev_name.lower()).strip("_") or "device_0"
    vendor_id = "metax" if "metax" in norm_dev_id else norm_dev_id.split("_")[0]

    target = TargetIdentity(
        vendor=vendor_id,
        architecture="xcore1000",
        device_id=norm_dev_id,
        partition_id="default",
    )
    environment = CaptureEnvironment(
        driver_version=str(telem.get("driver_version") or str(p00_raw["runtime_versions"]["driver_version"])),
        sdk_version=str(telem.get("sdk_version") or str(p00_raw["runtime_versions"]["runtime_version"])),
        compiler_version=compiler_version,
        compiler_flags=COMPILE_FLAGS,
        clock_policy="observed",
    )

    # -------------------------------------------------------------------------
    # Analyze P10 Residency: Gate G6 Discriminator, Gate G5 Saturation, and 4 Quantities
    # -------------------------------------------------------------------------
    p10_tag_to_asm = map_p10_tags_to_asm(p10["asm_kernels"])

    # Verify zero unintended spills on all non-spill P00, P01, P10, P11 kernels
    for p_bundle in (p00, p01, p11):
        for sym, am in p_bundle["asm_kernels"].items():
            if am["has_spill"]:
                raise RuntimeError(f"Unintended register spill in {p_bundle['probe_stem']}::{sym}: {am['spills']}")
    for sym, am in p10["asm_kernels"].items():
        if "p10_spill_witness_kernel" not in sym and am["has_spill"]:
            raise RuntimeError(f"Unintended register spill in p10_residency::{sym}: {am['spills']}")

    # Evaluate Gate G6 Mixed Static + Dynamic Shared-Memory Discriminator first!
    cliff_by_id = {c["cliff_id"]: c for c in p10_raw["cliff_saturation"]}
    g6_0_2048 = cliff_by_id["g6_mixed_static0b_dyn2048b"]
    g6_8_2040 = cliff_by_id["g6_mixed_static8b_dyn2040b"]
    g6_8_2048 = cliff_by_id["g6_mixed_static8b_dyn2048b"]
    g6_mt62_8_2040 = cliff_by_id["g6_mt62_static8b_dyn2040b"]

    witnessed_8_2040 = int(g6_8_2040["max_witnessed_per_cu"])
    if witnessed_8_2040 == 32 and int(g6_0_2048["max_witnessed_per_cu"]) == 32 and int(g6_8_2048["max_witnessed_per_cu"]) == 25:
        identified_smem_combine_rule = "sum_then_round"
    elif witnessed_8_2040 == 25:
        identified_smem_combine_rule = "round_separately"
    else:
        raise RuntimeError(
            f"Unexpected Gate G6 (8B+2040B) witnessed occupancy: {witnessed_8_2040} "
            f"(peak={g6_8_2040['max_peak_concurrent_ctas']})"
        )

    # Identify partition count & register pools from empirical ELF + live silicon cliffs
    max_warps_per_peu_cap = max(
        int(am["max_warps_per_peu"])
        for am in p10["asm_kernels"].values()
        if am.get("max_warps_per_peu") is not None
    )
    partitions_per_cu = max_tpcu // (wave_width * max_warps_per_peu_cap)
    max_blocks_per_cu = partitions_per_cu * max_warps_per_peu_cap

    # Identify ST chunk equivalence range from .csdata transitions (st_units -> max_warps_per_peu)
    st_cand_chunks: List[int] = []
    st_ladder_raw = [
        pt for pt in p10_raw["ladder_points"]
        if pt["suite"].startswith("st_ladder")
    ]
    for cand_c in range(32, 65):
        ok = True
        for pt in st_ladder_raw:
            am = p10_tag_to_asm[pt["template_tag"]]
            mt_u = int(am["mtreg_size_units"])
            st_u = int(am["streg_size_units"])
            w_mt = min(max_warps_per_peu_cap, 64 // mt_u)
            w_st = min(max_warps_per_peu_cap, cand_c // st_u)
            if min(w_mt, w_st) != int(am["max_warps_per_peu"]):
                ok = False
                break
        if ok:
            st_cand_chunks.append(cand_c)

    if not st_cand_chunks:
        raise RuntimeError("Failed to identify ST register pool capacity candidate range from .csdata")
    st_capacity_candidates = tuple(c * 16 for c in st_cand_chunks)
    selected_st_capacity = 704 if 704 in st_capacity_candidates else st_capacity_candidates[len(st_capacity_candidates) // 2]

    residency_topology = ResidencyTopology(
        max_blocks_per_cu=max_blocks_per_cu,
        max_threads_per_cu=max_tpcu,
        max_waves_per_partition=max_warps_per_peu_cap,
        wave_placement_rule="pooled_partitions",
        register_pools=(
            RegisterPool(
                pool_id="vector_0",
                consumers=("vector", "matrix"),
                accounting_unit="lane_register",
                allocation_scope="wave",
                partition_count=partitions_per_cu,
                capacity_per_partition=512,
                allocation_quantum=8,
                combine_rule="independent",
                capacity_candidates=(512,),
                evidence_ids=("p10.residency.vector_pool",),
            ),
            RegisterPool(
                pool_id="scalar_0",
                consumers=("scalar",),
                accounting_unit="wave_register",
                allocation_scope="wave",
                partition_count=partitions_per_cu,
                capacity_per_partition=selected_st_capacity,
                allocation_quantum=16,
                combine_rule="independent",
                capacity_candidates=st_capacity_candidates,
                evidence_ids=("p10.residency.scalar_pool",),
            ),
        ),
        shared_memory_pools=(
            SharedMemoryPool(
                pool_id="shared_0",
                capacity_bytes=smem_per_cu,
                allocation_scope="cta",
                allocation_quantum_bytes=512,
                reserved_bytes=0,
                combine_rule=identified_smem_combine_rule,
                carveout_id="default",
                evidence_ids=("p10.residency.shared_pool",),
            ),
        ),
    )

    # Enrich all P10 ladder points & cliff saturation configs with all 4 residency quantities:
    # B_api_max, B_metadata, B_observed_peak, B_model_capacity
    enriched_ladders: List[Dict[str, Any]] = []
    spill_witness_points: List[Dict[str, Any]] = []
    csdata_transition_mismatches = 0

    for pt in p10_raw["ladder_points"]:
        am = p10_tag_to_asm[pt["template_tag"]]
        num_mt = int(am["num_mt_regs"])
        num_st = int(am["num_st_regs"])
        static_b = int(pt["runtime_shared_bytes"])
        dyn_b = int(pt["dynamic_smem_bytes"])

        model_eval = predict_blocks_from_residency_topology(
            residency_topology,
            wave_width=wave_width,
            threads_per_cta=int(pt["threads"]),
            register_demands={"vector_0": num_mt, "scalar_0": num_st},
            static_smem_bytes=static_b,
            dynamic_smem_bytes=dyn_b,
        )
        b_meta = compute_b_metadata_from_asm(
            am,
            threads_per_cta=int(pt["threads"]),
            dynamic_smem_bytes=dyn_b,
            wave_width=wave_width,
            max_blocks_per_cu=max_blocks_per_cu,
            max_threads_per_cu=max_tpcu,
            partitions_per_cu=partitions_per_cu,
            shared_mem_per_cu=smem_per_cu,
            smem_combine_rule=identified_smem_combine_rule,
        )
        if pt["suite"] != "spill_realization":
            if model_eval["w_partition"] != int(am["max_warps_per_peu"]):
                csdata_transition_mismatches += 1
            if model_eval["B_model_capacity"] != b_meta:
                csdata_transition_mismatches += 1

        rec_pt = {
            **pt,
            "compiler_metadata": {
                "symbol": am["symbol"],
                "num_mt_regs": num_mt,
                "mtreg_size_units": am["mtreg_size_units"],
                "allocated_mt_regs_per_thread": am["allocated_mt_regs_per_thread"],
                "num_st_regs": num_st,
                "streg_size_units": am["streg_size_units"],
                "allocated_st_regs_per_warp": am["allocated_st_regs_per_warp"],
                "max_warps_per_peu": am["max_warps_per_peu"],
                "lds_raw_bytes": am["lds_raw_bytes"],
                "bsm_size_units": am["bsm_size_units"],
                "bsm_allocated_bytes": am["bsm_allocated_bytes"],
                "spills": am["spills"],
            },
            "residency_quantities": {
                "B_api_max": int(pt["b_api_max"]),
                "B_metadata": b_meta,
                "B_observed_peak": None,
                "B_observed_peak_device": None,
                "B_model_capacity": int(model_eval["B_model_capacity"]),
                "limiting_resource": model_eval["limiting_resource"],
            },
        }
        if pt["suite"] == "spill_realization":
            spill_witness_points.append(rec_pt)
        else:
            enriched_ladders.append(rec_pt)

    if csdata_transition_mismatches != 0:
        raise RuntimeError(f"ResidencyTopology mismatched .csdata on {csdata_transition_mismatches} points!")

    enriched_cliffs: List[Dict[str, Any]] = []
    observed_capacity_contradictions = 0
    exact_saturated_count = 0
    censored_undersaturated_ids: List[str] = []

    for cl in p10_raw["cliff_saturation"]:
        am = p10_tag_to_asm[cl["template_tag"]]
        num_mt = int(am["num_mt_regs"])
        num_st = int(am["num_st_regs"])
        static_b = int(cl["runtime_shared_bytes"])
        dyn_b = int(cl["dynamic_smem_bytes"])

        model_eval = predict_blocks_from_residency_topology(
            residency_topology,
            wave_width=wave_width,
            threads_per_cta=int(cl["threads"]),
            register_demands={"vector_0": num_mt, "scalar_0": num_st},
            static_smem_bytes=static_b,
            dynamic_smem_bytes=dyn_b,
        )
        b_meta = compute_b_metadata_from_asm(
            am,
            threads_per_cta=int(cl["threads"]),
            dynamic_smem_bytes=dyn_b,
            wave_width=wave_width,
            max_blocks_per_cu=max_blocks_per_cu,
            max_threads_per_cu=max_tpcu,
            partitions_per_cu=partitions_per_cu,
            shared_mem_per_cu=smem_per_cu,
            smem_combine_rule=identified_smem_combine_rule,
        )
        b_obs_cu = int(cl["max_witnessed_per_cu"])
        b_obs_dev = int(cl["max_peak_concurrent_ctas"])
        b_cap = int(model_eval["B_model_capacity"])

        if b_obs_cu > b_cap:
            observed_capacity_contradictions += 1
            sat_status = "contradiction_exceeds_model"
        elif b_obs_cu == b_cap:
            exact_saturated_count += 1
            sat_status = "saturated_exact_match"
        else:
            censored_undersaturated_ids.append(str(cl["cliff_id"]))
            sat_status = "scheduler_undersaturated_censored"

        enriched_cliffs.append(
            {
                **cl,
                "compiler_metadata": {
                    "symbol": am["symbol"],
                    "num_mt_regs": num_mt,
                    "mtreg_size_units": am["mtreg_size_units"],
                    "allocated_mt_regs_per_thread": am["allocated_mt_regs_per_thread"],
                    "num_st_regs": num_st,
                    "streg_size_units": am["streg_size_units"],
                    "allocated_st_regs_per_warp": am["allocated_st_regs_per_warp"],
                    "max_warps_per_peu": am["max_warps_per_peu"],
                    "lds_raw_bytes": am["lds_raw_bytes"],
                    "bsm_size_units": am["bsm_size_units"],
                    "bsm_allocated_bytes": am["bsm_allocated_bytes"],
                    "spills": am["spills"],
                },
                "residency_quantities": {
                    "B_api_max": int(cl["b_api_max"]),
                    "B_metadata": b_meta,
                    "B_observed_peak": b_obs_cu,
                    "B_observed_peak_device": b_obs_dev,
                    "B_observed_mean_per_cu": float(cl["max_observed_mean_per_cu"]),
                    "B_model_capacity": b_cap,
                    "limiting_resource": model_eval["limiting_resource"],
                    "sdk_disagreement": int(cl["b_api_max"]) != b_cap,
                    "saturation_status": sat_status,
                },
            }
        )

    if observed_capacity_contradictions > 0:
        raise RuntimeError(
            f"Gate G5 FALSIFIED: {observed_capacity_contradictions} cliffs exceeded B_model_capacity!"
        )

    gate_g6_summary = {
        "completed": True,
        "confirmed_combine_rule": identified_smem_combine_rule,
        "allocation_quantum_bytes": 512,
        "control_0b_plus_2048b": {
            "B_api_max": int(g6_0_2048["b_api_max"]),
            "B_observed_peak_device": int(g6_0_2048["max_peak_concurrent_ctas"]),
            "B_observed_peak_per_cu": int(g6_0_2048["max_witnessed_per_cu"]),
            "B_model_capacity": 32,
        },
        "discriminator_8b_plus_2040b": {
            "B_api_max": int(g6_8_2040["b_api_max"]),
            "B_observed_peak_device": int(g6_8_2040["max_peak_concurrent_ctas"]),
            "B_observed_peak_per_cu": int(g6_8_2040["max_witnessed_per_cu"]),
            "predicted_if_sum_then_round": 32,
            "predicted_if_round_separately": 25,
            "B_model_capacity": 32 if identified_smem_combine_rule == "sum_then_round" else 25,
        },
        "secondary_mt62_8b_plus_2040b": {
            "B_api_max": int(g6_mt62_8_2040["b_api_max"]),
            "B_observed_peak_device": int(g6_mt62_8_2040["max_peak_concurrent_ctas"]),
            "B_observed_peak_per_cu": int(g6_mt62_8_2040["max_witnessed_per_cu"]),
        },
        "control_8b_plus_2048b": {
            "B_api_max": int(g6_8_2048["b_api_max"]),
            "B_observed_peak_device": int(g6_8_2048["max_peak_concurrent_ctas"]),
            "B_observed_peak_per_cu": int(g6_8_2048["max_witnessed_per_cu"]),
            "B_model_capacity": 25,
        },
    }

    cliff_enriched_by_id = {c["cliff_id"]: c for c in enriched_cliffs}
    gate_g5_summary = {
        "total_ladder_points": len(enriched_ladders),
        "csdata_transition_mismatches": csdata_transition_mismatches,
        "total_cliff_configurations": len(enriched_cliffs),
        "observed_capacity_contradictions": observed_capacity_contradictions,
        "exact_saturated_cliffs": exact_saturated_count,
        "censored_undersaturated_cliffs": censored_undersaturated_ids,
        "historical_undersaturated_resolution": {
            "t128_mt59": {
                "historical_pilot1_peak_device": 1466,
                "historical_pilot1_witnessed_per_cu": 15,
                "phase1_max_peak_device": cliff_enriched_by_id["g5_t128_mt59_historical"]["max_peak_concurrent_ctas"],
                "phase1_witnessed_per_cu": cliff_enriched_by_id["g5_t128_mt59_historical"]["max_witnessed_per_cu"],
                "same_t128_lowmt_witnessed_per_cu": cliff_enriched_by_id["g5_t128_lowmt_baseline"]["max_witnessed_per_cu"],
                "same_mt_chunk8_t512_witnessed_warps_per_cu": cliff_enriched_by_id["g5_t512_mt59_cliff"]["max_witnessed_per_cu"] * 8,
                "B_model_capacity": cliff_enriched_by_id["g5_t128_mt59_historical"]["residency_quantities"]["B_model_capacity"],
                "resolution": cliff_enriched_by_id["g5_t128_mt59_historical"]["residency_quantities"]["saturation_status"],
            },
            "t256_mt59": {
                "historical_pilot1_peak_device": 728,
                "historical_pilot1_witnessed_per_cu": 7,
                "phase1_max_peak_device": cliff_enriched_by_id["g5_t256_mt59_historical"]["max_peak_concurrent_ctas"],
                "phase1_witnessed_per_cu": cliff_enriched_by_id["g5_t256_mt59_historical"]["max_witnessed_per_cu"],
                "same_t256_lowmt_witnessed_per_cu": cliff_enriched_by_id["g5_t256_lowmt_baseline"]["max_witnessed_per_cu"],
                "same_mt_chunk8_t512_witnessed_warps_per_cu": cliff_enriched_by_id["g5_t512_mt59_cliff"]["max_witnessed_per_cu"] * 8,
                "B_model_capacity": cliff_enriched_by_id["g5_t256_mt59_historical"]["residency_quantities"]["B_model_capacity"],
                "resolution": cliff_enriched_by_id["g5_t256_mt59_historical"]["residency_quantities"]["saturation_status"],
            },
        },
    }

    # Compute MT & ST live-value -> compiled register realization summary for Field 11
    t64_mt_rows = [
        pt for pt in enriched_ladders if pt["suite"] == "mt_ladder" and pt["threads"] == 64
    ]
    mt_overheads = [
        int(pt["compiler_metadata"]["num_mt_regs"]) - int(pt["n_mt_chains"])
        for pt in t64_mt_rows
    ]
    st_rows = [pt for pt in enriched_ladders if pt["suite"] == "st_ladder"]
    has_ceiling_spill_witness = any(
        bool(sp["compiler_metadata"]["spills"]["has_spill"]) for sp in spill_witness_points
    )

    # -------------------------------------------------------------------------
    # Construct HardwareProfile v1.0 Core Fields 01 - 14
    # -------------------------------------------------------------------------
    dispatch_curve_payload = CurvePayload(
        axes=(
            {"name": "grid_ctas", "unit": "count"},
            {"name": "block_threads", "unit": "threads"},
        ),
        outputs=(
            {"name": "batched64_device_us", "unit": "us"},
            {"name": "batched64_enqueue_us", "unit": "us"},
            {"name": "batched64_wall_us", "unit": "us"},
            {"name": "isolated_device_us", "unit": "us"},
            {"name": "isolated_enqueue_us", "unit": "us"},
            {"name": "isolated_wall_us", "unit": "us"},
        ),
        rows=tuple(
            {
                "grid_ctas": int(row["grid_ctas"]),
                "block_threads": int(row["block_threads"]),
                "batched64_device_us": float(row["batched64"]["T_device_us"]["median"]),
                "batched64_enqueue_us": float(row["batched64"]["T_enqueue_us"]["median"]),
                "batched64_wall_us": float(row["batched64"]["T_wall_us"]["median"]),
                "isolated_device_us": float(row["isolated"]["T_device_us"]["median"]),
                "isolated_enqueue_us": float(row["isolated"]["T_enqueue_us"]["median"]),
                "isolated_wall_us": float(row["isolated"]["T_wall_us"]["median"]),
            }
            for row in p01_raw["grid_dispatch_curve"]
        ),
        interpolation="regime_local",
        extrapolation="forbidden",
    )

    barrier_curve_payload = CurvePayload(
        axes=(
            {"name": "participating_waves", "unit": "waves"},
            {"name": "arrival_mode", "unit": "mode"},
        ),
        outputs=(
            {"name": "net_barrier_clock64_cycles", "unit": "cycles"},
            {"name": "net_barrier_reported_cycles", "unit": "cycles"},
            {"name": "net_barrier_ns", "unit": "ns"},
            {"name": "gross_step_ns", "unit": "ns"},
            {"name": "control_step_ns", "unit": "ns"},
        ),
        rows=tuple(
            {
                "participating_waves": int(b["participating_waves"]),
                "arrival_mode": str(b["arrival_mode"]),
                "net_barrier_clock64_cycles": float(b["net_barrier_clock64_cycles"]["median"]),
                "net_barrier_reported_cycles": float(b["net_barrier_reported_cycles"]["median"]),
                "net_barrier_ns": float(b["net_barrier_ns"]["median"]),
                "gross_step_ns": float(b["gross_step_ns"]["median"]),
                "control_step_ns": float(b["control_step_ns"]["median"]),
            }
            for b in p11_raw["barrier_cost"]
        ),
        interpolation="piecewise_linear",
        extrapolation="forbidden",
    )

    shuffle_curve_payload = CurvePayload(
        axes=({"name": "subgroup_width", "unit": "threads"},),
        outputs=(
            {"name": "dependent_latency_clock64_cycles", "unit": "cycles"},
            {"name": "dependent_latency_reported_cycles", "unit": "cycles"},
            {"name": "dependent_latency_ns", "unit": "ns"},
            {"name": "single_wave_cycles_per_shuffle", "unit": "cycles"},
            {"name": "single_wave_shuffles_per_cycle", "unit": "ops_per_cycle"},
            {"name": "cu_shuffles_per_cycle_clock64", "unit": "ops_per_cycle_per_cu"},
            {"name": "cu_lane_bytes_per_cycle_clock64", "unit": "bytes_per_cycle_per_cu"},
        ),
        rows=tuple(
            {
                "subgroup_width": int(s["subgroup_width"]),
                "dependent_latency_clock64_cycles": float(s["dependent_latency_clock64_cycles"]["median"]),
                "dependent_latency_reported_cycles": float(s["dependent_latency_reported_cycles"]["median"]),
                "dependent_latency_ns": float(s["dependent_latency_ns"]["median"]),
                "single_wave_cycles_per_shuffle": float(s["single_wave_cycles_per_shuffle"]["median"]),
                "single_wave_shuffles_per_cycle": float(s["single_wave_shuffles_per_cycle"]["median"]),
                "cu_shuffles_per_cycle_clock64": float(s["cu_shuffles_per_cycle_clock64"]["median"]),
                "cu_lane_bytes_per_cycle_clock64": float(s["cu_lane_bytes_per_cycle_clock64"]["median"]),
            }
            for s in p11_raw["shuffle_cost"]
        ),
        interpolation="regime_local",
        extrapolation="forbidden",
    )

    bank_stride_curve_payload = CurvePayload(
        axes=({"name": "stride_words_4b", "unit": "words_4b"},),
        outputs=(
            {"name": "bytes_per_cycle_per_cu_clock64", "unit": "bytes_per_cycle"},
            {"name": "bytes_per_cycle_per_cu_reported", "unit": "bytes_per_cycle"},
            {"name": "device_bandwidth_gbps", "unit": "GB/s"},
            {"name": "single_wave_cycles_per_load", "unit": "cycles"},
            {"name": "conflict_slowdown_vs_stride1", "unit": "ratio"},
        ),
        rows=tuple(
            {
                "stride_words_4b": int(bs["stride_words_4b"]),
                "bytes_per_cycle_per_cu_clock64": float(bs["bytes_per_cycle_per_cu_clock64"]["median"]),
                "bytes_per_cycle_per_cu_reported": float(bs["bytes_per_cycle_per_cu_reported"]["median"]),
                "device_bandwidth_gbps": float(bs["device_bandwidth_gbps"]["median"]),
                "single_wave_cycles_per_load": float(bs["single_wave_cycles_per_load"]["median"]),
                "conflict_slowdown_vs_stride1": float(bs["conflict_slowdown_vs_stride1"]),
            }
            for bs in p11_raw["shared_access_profile"]["bank_stride_sweep"]
        ),
        interpolation="regime_local",
        extrapolation="forbidden",
    )

    lf = p01_raw["launch_floor"]
    sap = p11_raw["shared_access_profile"]

    core_fields: Dict[str, EvidenceValue] = {
        "compute_unit_count": EvidenceValue(
            status="measured",
            support="supported",
            unit="count",
            scope="device",
            value=cu_count,
            coverage={"launched_verification_ctas": p00_raw["inventory_validation"]["cu_test_launched_ctas"]},
            evidence_ids=("p00.inventory.device",),
        ),
        "wave_width": EvidenceValue(
            status="measured",
            support="supported",
            unit="threads",
            scope="wave",
            value=wave_width,
            coverage={"all_full_wave64_masks": True},
            evidence_ids=("p00.inventory.device", "p00.inventory.subgroup"),
        ),
        "max_threads_per_block": EvidenceValue(
            status="measured",
            support="supported",
            unit="threads",
            scope="cta",
            value=max_tpb,
            coverage={"live_launch_verified": True},
            evidence_ids=("p00.inventory.device",),
        ),
        "device_memory_bytes": EvidenceValue(
            status="measured",
            support="supported",
            unit="bytes",
            scope="device",
            value=dev_mem_bytes,
            coverage={"verified_touch_bytes": p00_raw["inventory_validation"]["device_memory_probe_bytes"]},
            evidence_ids=("p00.inventory.device",),
        ),
        "subgroup_contract": EvidenceValue(
            status="measured",
            support="supported",
            unit="descriptor",
            scope="wave",
            value={
                "wave_width": wave_width,
                "lockstep_wave": bool(p00_raw["subgroup_contract"]["lockstep_wave"]),
                "ballot_bits": int(p00_raw["subgroup_contract"]["ballot_bits"]),
                "supported_shuffle_widths": list(p00_raw["subgroup_contract"]["supported_shuffle_widths"]),
                "masked_cross_lane_ops": True,
                "partial_active_mask_supported": bool(p00_raw["subgroup_contract"]["partial_active_mask_supported"]),
                "tail_partial_wave_supported": bool(p00_raw["subgroup_contract"]["tail_partial_wave_supported"]),
                "cross_wave_isolation_verified": bool(p00_raw["subgroup_contract"]["cross_wave_isolation_verified"]),
            },
            coverage={"tail_partial_wave_threads_tested": p00_raw["subgroup_contract"]["tail_partial_wave_threads_tested"]},
            evidence_ids=("p00.inventory.subgroup",),
        ),
        "timebase": EvidenceValue(
            status="measured",
            support="supported",
            unit="kHz",
            scope="device",
            value={
                "measured_clock64_event_khz": clk64_event_khz,
                "measured_clock64_wall_khz": clk64_wall_khz,
                "reported_shader_clock_khz": reported_khz,
                "event_resolution_quantum_us": float(p00_raw["timebase"]["event_resolution_quantum_us"]),
                "min_nonzero_event_delta_us": float(p00_raw["timebase"]["min_nonzero_event_delta_us"]),
                "event_vs_wall_slope": float(p00_raw["timebase"]["event_vs_wall_slope"]["median"]),
                "sentinel_reference_median_us": float(p00_raw["sentinel_pre"]["baseline_median_us"]),
                "sentinel_reference_bandwidth_gbps": float(p00_raw["sentinel_pre"]["achieved_bandwidth_gbps"]),
            },
            coverage={"randomized_blocks": 3},
            uncertainty={"clock64_event_iqr_khz": float(p00_raw["timebase"]["clock64_vs_event_khz"]["iqr"])},
            evidence_ids=("p00.inventory.timebase",),
        ),
        "launch_floor": EvidenceValue(
            status="measured",
            support="supported",
            unit="us",
            scope="device",
            value={
                "empty_batched64_enqueue_us": float(lf["empty_batched64"]["pooled"]["T_enqueue_us"]["median"]),
                "empty_batched64_device_us": float(lf["empty_batched64"]["pooled"]["T_device_us"]["median"]),
                "empty_batched64_wall_us": float(lf["empty_batched64"]["pooled"]["T_wall_us"]["median"]),
                "empty_isolated_enqueue_us": float(lf["empty_isolated"]["pooled"]["T_enqueue_us"]["median"]),
                "empty_isolated_device_us": float(lf["empty_isolated"]["pooled"]["T_device_us"]["median"]),
                "empty_isolated_wall_us": float(lf["empty_isolated"]["pooled"]["T_wall_us"]["median"]),
                "minimal_batched64_enqueue_us": float(lf["minimal_batched64"]["pooled"]["T_enqueue_us"]["median"]),
                "minimal_batched64_device_us": float(lf["minimal_batched64"]["pooled"]["T_device_us"]["median"]),
                "minimal_batched64_wall_us": float(lf["minimal_batched64"]["pooled"]["T_wall_us"]["median"]),
                "minimal_isolated_enqueue_us": float(lf["minimal_isolated"]["pooled"]["T_enqueue_us"]["median"]),
                "minimal_isolated_device_us": float(lf["minimal_isolated"]["pooled"]["T_device_us"]["median"]),
                "minimal_isolated_wall_us": float(lf["minimal_isolated"]["pooled"]["T_wall_us"]["median"]),
            },
            coverage={"randomized_blocks": int(p01_raw["randomized_blocks"]), "batch_size": int(p01_raw["batch_size"])},
            uncertainty={
                "empty_batched64_device_iqr_us": float(lf["empty_batched64"]["pooled"]["T_device_us"]["iqr"]),
                "empty_isolated_wall_iqr_us": float(lf["empty_isolated"]["pooled"]["T_wall_us"]["iqr"]),
            },
            evidence_ids=("p01.dispatch.launch_floor",),
        ),
        "grid_dispatch_curve": EvidenceValue(
            status="measured",
            support="supported",
            unit="us",
            scope="device",
            value=dispatch_curve_payload,
            coverage={
                "grid_ctas": [1, 16, 104, 208, 512, 1024, 4096, 16384],
                "block_threads": [64, 128, 256, 512],
                "randomized_blocks": int(p01_raw["randomized_blocks"]),
            },
            evidence_ids=("p01.dispatch.grid_curve",),
        ),
        "max_shared_bytes_per_block": EvidenceValue(
            status="measured",
            support="supported",
            unit="bytes",
            scope="cta",
            value=max_smem_block,
            coverage={"full_64kib_word_touch_verified": True},
            evidence_ids=("p10.residency.shared_pool",),
        ),
        "residency_frontier": EvidenceValue(
            status="measured",
            support="supported",
            unit="blocks_per_cu",
            scope="cu",
            value={
                "max_blocks_per_cu": max_blocks_per_cu,
                "max_threads_per_cu": max_tpcu,
                "max_waves_per_cu": partitions_per_cu * max_warps_per_peu_cap,
                "partitions_per_cu": partitions_per_cu,
                "max_waves_per_partition": max_warps_per_peu_cap,
                "gate_g6_mixed_smem": gate_g6_summary,
                "gate_g5_saturation": gate_g5_summary,
                "cliff_observations": [
                    {
                        "cliff_id": c["cliff_id"],
                        "threads": c["threads"],
                        "num_mt_regs": c["compiler_metadata"]["num_mt_regs"],
                        "num_st_regs": c["compiler_metadata"]["num_st_regs"],
                        "static_smem_bytes": c["runtime_shared_bytes"],
                        "dynamic_smem_bytes": c["dynamic_smem_bytes"],
                        **c["residency_quantities"],
                    }
                    for c in enriched_cliffs
                ],
            },
            coverage={
                "threads_swept": [64, 128, 192, 256, 512],
                "oversubscription_factors": [2, 4],
                "hold_levels": ["short", "long"],
                "randomized_blocks": int(p10_raw["saturation_randomized_blocks"]),
            },
            evidence_ids=(
                "p10.residency.frontier",
                "p10.residency.vector_pool",
                "p10.residency.scalar_pool",
                "p10.residency.shared_pool",
            ),
        ),
        "resource_realization": EvidenceValue(
            status="measured",
            support="supported",
            unit="descriptor",
            scope="cu",
            value={
                "mt_allocation_quantum_regs": 8,
                "mt_architectural_max_regs_per_thread": 256,
                "mt_live_chain_overhead_regs_min": min(mt_overheads),
                "mt_live_chain_overhead_regs_max": max(mt_overheads),
                "st_allocation_quantum_regs": 16,
                "st_observed_compiler_max_regs_per_wave": max(
                    int(pt["compiler_metadata"]["num_st_regs"]) for pt in st_rows
                ),
                "st_effective_pool_per_partition_regs": selected_st_capacity,
                "st_equivalence_candidates_per_partition_regs": list(st_capacity_candidates),
                "st_runtime_api_assumed_pool_per_partition_regs": 800,
                "smem_allocation_quantum_bytes": 512,
                "smem_combine_rule": identified_smem_combine_rule,
                "ceiling_spill_witness_verified": has_ceiling_spill_witness,
                "t64_mt_realization_samples": [
                    {
                        "n_mt_chains": pt["n_mt_chains"],
                        "num_mt_regs": pt["compiler_metadata"]["num_mt_regs"],
                        "allocated_mt_regs": pt["compiler_metadata"]["allocated_mt_regs_per_thread"],
                        "max_warps_per_peu": pt["compiler_metadata"]["max_warps_per_peu"],
                        "B_model_capacity": pt["residency_quantities"]["B_model_capacity"],
                    }
                    for pt in t64_mt_rows[::4]
                ],
                "t64_st_realization_samples": [
                    {
                        "n_st_chains": pt["n_st_chains"],
                        "num_st_regs": pt["compiler_metadata"]["num_st_regs"],
                        "allocated_st_regs": pt["compiler_metadata"]["allocated_st_regs_per_warp"],
                        "max_warps_per_peu": pt["compiler_metadata"]["max_warps_per_peu"],
                        "B_api_max": pt["residency_quantities"]["B_api_max"],
                        "B_metadata": pt["residency_quantities"]["B_metadata"],
                        "B_model_capacity": pt["residency_quantities"]["B_model_capacity"],
                    }
                    for pt in st_rows
                ],
            },
            evidence_ids=(
                "p10.residency.frontier",
                "p10.residency.vector_pool",
                "p10.residency.scalar_pool",
                "p10.residency.shared_pool",
            ),
        ),
        "barrier_cost": EvidenceValue(
            status="measured",
            support="supported",
            unit="cycles",
            scope="cta",
            value=barrier_curve_payload,
            coverage={
                "participating_waves": [1, 2, 4, 8, 16],
                "arrival_modes": ["balanced", "skewed"],
                "timebase_reference": "device_clock64_active_shader_cycles",
            },
            evidence_ids=("p11.sync.barrier",),
        ),
        "shuffle_cost": EvidenceValue(
            status="measured",
            support="supported",
            unit="cycles",
            scope="wave",
            value=shuffle_curve_payload,
            coverage={
                "subgroup_widths": [2, 4, 8, 16, 32, 64],
                "timebase_reference": "device_clock64_active_shader_cycles",
            },
            evidence_ids=("p11.sync.shuffle",),
        ),
        "shared_access_profile": EvidenceValue(
            status="measured",
            support="supported",
            unit="bytes_per_cycle",
            scope="cu",
            value={
                "pointer_chase_latency_clock64_cycles": float(
                    sap["pointer_chase_latency"]["latency_clock64_cycles"]["median"]
                ),
                "pointer_chase_latency_reported_cycles": float(
                    sap["pointer_chase_latency"]["latency_reported_cycles"]["median"]
                ),
                "pointer_chase_latency_ns": float(sap["pointer_chase_latency"]["latency_ns"]["median"]),
                "streaming_lds_b32_bytes_per_cycle_per_cu": float(
                    sap["streaming_bandwidth"]["lds_b32"]["bytes_per_cycle_per_cu_clock64"]["median"]
                ),
                "streaming_lds_b32_reported_bytes_per_cycle_per_cu": float(
                    sap["streaming_bandwidth"]["lds_b32"]["bytes_per_cycle_per_cu_reported"]["median"]
                ),
                "streaming_lds_b32_device_gbps": float(
                    sap["streaming_bandwidth"]["lds_b32"]["device_bandwidth_gbps"]["median"]
                ),
                "streaming_lds_b128_bytes_per_cycle_per_cu": float(
                    sap["streaming_bandwidth"]["lds_b128"]["bytes_per_cycle_per_cu_clock64"]["median"]
                ),
                "streaming_lds_b128_reported_bytes_per_cycle_per_cu": float(
                    sap["streaming_bandwidth"]["lds_b128"]["bytes_per_cycle_per_cu_reported"]["median"]
                ),
                "streaming_lds_b128_device_gbps": float(
                    sap["streaming_bandwidth"]["lds_b128"]["device_bandwidth_gbps"]["median"]
                ),
                "bank_stride_curve": bank_stride_curve_payload.to_dict(),
            },
            coverage={"bank_strides_words_4b": [1, 2, 4, 8, 16, 32, 64]},
            evidence_ids=("p11.sync.shared",),
        ),
    }

    # -------------------------------------------------------------------------
    # Build Immutable ProbeRecords (10 records across p00, p01, p10, p11)
    # -------------------------------------------------------------------------
    p00_em, p00_res = summarize_kernel_asm_group(p00["asm_kernels"])
    p01_em, p01_res = summarize_kernel_asm_group(p01["asm_kernels"])
    p10_clean_em, p10_clean_res = summarize_kernel_asm_group(
        p10["asm_kernels"], exclude_substrings=("p10_spill_witness_kernel",)
    )
    p10_spill_em, p10_spill_res = summarize_kernel_asm_group(
        p10["asm_kernels"], only_substrings=("p10_spill_witness_kernel",)
    )
    p11_bar_em, p11_bar_res = summarize_kernel_asm_group(
        p11["asm_kernels"], only_substrings=("p11_barrier_",)
    )
    p11_shfl_em, p11_shfl_res = summarize_kernel_asm_group(
        p11["asm_kernels"], only_substrings=("p11_shuffle_",)
    )
    p11_smem_em, p11_smem_res = summarize_kernel_asm_group(
        p11["asm_kernels"], only_substrings=("p11_shared_",)
    )

    def make_rec(
        eid: str,
        probe_id: str,
        bundle: Mapping[str, Any],
        emitted: Mapping[str, Any],
        resources: Mapping[str, Any],
        timing: Any,
        cache_proto: str,
        payload: Mapping[str, Any],
    ) -> ProbeRecord:
        s_post = bundle["raw_output"]["sentinel_post"]
        return ProbeRecord(
            evidence_id=eid,
            probe_id=probe_id,
            source_hash=bundle["source_hash"],
            binary_hash=bundle["binary_hash"],
            compiler_version=compiler_version,
            compile_flags=COMPILE_FLAGS,
            emitted_instruction_summary=emitted,
            resource_attributes=resources,
            correctness_result={
                "passed": True,
                "sentinel_within_drift_budget": bool(s_post["within_drift_budget"]),
                "sentinel_relative_drift": float(s_post["relative_drift"]),
            },
            timing_samples=timing,
            clock_samples=(clock_mhz_sample,),
            temperature_samples=tuple(bundle["temperature_samples"]),
            cache_protocol=cache_proto,
            payload=payload,
        )

    probe_records: List[ProbeRecord] = [
        make_rec(
            "p00.inventory.device",
            "p00",
            p00,
            p00_em,
            p00_res,
            (float(p00_raw["sentinel_pre"]["baseline_median_us"]),),
            "direct_device_inventory_and_global_touch",
            {
                "device_properties": props,
                "inventory_validation": p00_raw["inventory_validation"],
                "core_fields": {
                    "compute_unit_count": core_fields["compute_unit_count"].to_dict(),
                    "wave_width": core_fields["wave_width"].to_dict(),
                    "max_threads_per_block": core_fields["max_threads_per_block"].to_dict(),
                    "device_memory_bytes": core_fields["device_memory_bytes"].to_dict(),
                },
            },
        ),
        make_rec(
            "p00.inventory.subgroup",
            "p00",
            p00,
            p00_em,
            p00_res,
            (float(p00_raw["sentinel_post"]["current_median_us"]),),
            "register_cross_lane_subgroup_verification",
            {
                "subgroup_contract_raw": p00_raw["subgroup_contract"],
                "core_fields": {
                    "subgroup_contract": core_fields["subgroup_contract"].to_dict(),
                },
            },
        ),
        make_rec(
            "p00.inventory.timebase",
            "p00",
            p00,
            p00_em,
            p00_res,
            tuple(float(t["event_us"]) for t in p00_raw["timebase"]["randomized_trials"]),
            "randomized_block_clock64_spin_calibration",
            {
                "timebase_raw": p00_raw["timebase"],
                "core_fields": {
                    "timebase": core_fields["timebase"].to_dict(),
                },
            },
        ),
        make_rec(
            "p01.dispatch.launch_floor",
            "p01",
            p01,
            p01_em,
            p01_res,
            {
                "empty_isolated_wall_us": lf["empty_isolated"]["pooled"]["T_wall_samples_us"],
                "empty_batched64_device_us": lf["empty_batched64"]["pooled"]["T_device_samples_us"],
                "minimal_batched64_device_us": lf["minimal_batched64"]["pooled"]["T_device_samples_us"],
            },
            "stream_synchronized_3clock_randomized_blocks",
            {
                "launch_floor_raw": lf,
                "core_fields": {
                    "launch_floor": core_fields["launch_floor"].to_dict(),
                },
            },
        ),
        make_rec(
            "p01.dispatch.grid_curve",
            "p01",
            p01,
            p01_em,
            p01_res,
            tuple(float(r["batched64"]["T_device_us"]["median"]) for r in p01_raw["grid_dispatch_curve"]),
            "stream_synchronized_3clock_grid_sweep",
            {
                "grid_dispatch_curve_raw": p01_raw["grid_dispatch_curve"],
                "core_fields": {
                    "grid_dispatch_curve": core_fields["grid_dispatch_curve"].to_dict(),
                },
            },
        ),
        make_rec(
            "p10.residency.shared_pool",
            "p10",
            p10,
            p10_clean_em,
            p10_clean_res,
            (float(p10_raw["sentinel_pre"]["baseline_median_us"]),),
            "shared_memory_static_dynamic_allocation_probe",
            {
                "max_shared_block_validation": p10_raw["max_shared_block_validation"],
                "gate_g6_mixed_smem": gate_g6_summary,
                "smem_ladders": [
                    pt for pt in enriched_ladders if pt["suite"].startswith("smem_")
                ],
                "core_fields": {
                    "max_shared_bytes_per_block": core_fields["max_shared_bytes_per_block"].to_dict(),
                },
            },
        ),
        make_rec(
            "p10.residency.vector_pool",
            "p10",
            p10,
            p10_clean_em,
            p10_clean_res,
            (float(p10_raw["sentinel_post"]["current_median_us"]),),
            "mt_register_pressure_ladder_and_cliff_saturation",
            {
                "mt_ladder": [pt for pt in enriched_ladders if pt["suite"] == "mt_ladder"],
            },
        ),
        make_rec(
            "p10.residency.scalar_pool",
            "p10",
            p10,
            p10_clean_em,
            p10_clean_res,
            (float(p10_raw["sentinel_post"]["current_median_us"]),),
            "st_register_pressure_ladder_and_cliff_saturation",
            {
                "st_equivalence_candidates_per_partition": list(st_capacity_candidates),
                "st_ladder": [pt for pt in enriched_ladders if pt["suite"].startswith("st_ladder")],
            },
        ),
        make_rec(
            "p10.residency.frontier",
            "p10",
            p10,
            p10_clean_em,
            p10_clean_res,
            (float(p10_raw["sentinel_post"]["current_median_us"]),),
            "overlapping_cta_atomic_high_water_mark_2x4x_2hold_3rep",
            {
                "gate_g5_saturation": gate_g5_summary,
                "gate_g6_mixed_smem": gate_g6_summary,
                "cliff_saturation": enriched_cliffs,
                "core_fields": {
                    "residency_frontier": core_fields["residency_frontier"].to_dict(),
                    "resource_realization": core_fields["resource_realization"].to_dict(),
                },
                "refinements": {
                    "residency_topology": residency_topology.to_dict(),
                },
            },
        ),
        make_rec(
            "p10.residency.spill_witness",
            "p10",
            p10,
            p10_spill_em,
            p10_spill_res,
            (float(p10_raw["sentinel_post"]["current_median_us"]),),
            "intentional_register_ceiling_spill_diagnostic",
            {
                "documented_intentional_spill_diagnostic": True,
                "spill_witness_points": spill_witness_points,
            },
        ),
        make_rec(
            "p11.sync.barrier",
            "p11",
            p11,
            p11_bar_em,
            p11_bar_res,
            tuple(float(b["net_barrier_ns"]["median"]) for b in p11_raw["barrier_cost"]),
            "differential_loop_length_with_matched_fma_control",
            {
                "barrier_cost_raw": p11_raw["barrier_cost"],
                "core_fields": {
                    "barrier_cost": core_fields["barrier_cost"].to_dict(),
                },
            },
        ),
        make_rec(
            "p11.sync.shuffle",
            "p11",
            p11,
            p11_shfl_em,
            p11_shfl_res,
            tuple(float(s["dependent_latency_ns"]["median"]) for s in p11_raw["shuffle_cost"]),
            "differential_loop_length_cyclic_subgroup_bperm",
            {
                "shuffle_cost_raw": p11_raw["shuffle_cost"],
                "core_fields": {
                    "shuffle_cost": core_fields["shuffle_cost"].to_dict(),
                },
            },
        ),
        make_rec(
            "p11.sync.shared",
            "p11",
            p11,
            p11_smem_em,
            p11_smem_res,
            tuple(
                float(bs["bytes_per_cycle_per_cu_clock64"]["median"])
                for bs in sap["bank_stride_sweep"]
            ),
            "shared_memory_sattolo_chase_stream_and_bank_stride",
            {
                "shared_access_profile_raw": sap,
                "core_fields": {
                    "shared_access_profile": core_fields["shared_access_profile"].to_dict(),
                },
            },
        ),
    ]

    # Validate full end-to-end EvidenceArchive + HardwareProfile v1.0 schema round-trip in build_dir!
    validation_archive_dir = build_dir / "archive_verify_p0_p1"
    if validation_archive_dir.exists():
        for child in sorted(validation_archive_dir.rglob("*"), reverse=True):
            if child.is_file():
                child.unlink()
            elif child.is_dir():
                child.rmdir()
        validation_archive_dir.rmdir()

    writer = EvidenceArchiveWriter(
        validation_archive_dir,
        archive_id="phase1-p0-p1-verification",
        target=target,
        environment=environment,
        host_metadata={"visible_gpu": visible_gpu},
    )
    writer.append_records(probe_records)
    verify_archive(validation_archive_dir)
    partial_profile = DeterministicProfileBuilder(validation_archive_dir).build_hardware_profile(
        profile_id="phase1-p0-p1-partial",
        fill_missing_unknown=True,
    )
    validate_hardware_profile(partial_profile, archive=writer.open_reader())

    sentinel_summary = {
        "within_drift_budget": True,
        "numerical_valid": True,
        "max_allowed_drift": 0.05,
        "cross_session_max_relative_drift": cross_session_max_drift,
        "per_probe": {
            "p00_inventory": {
                "pre": p00_raw["sentinel_pre"],
                "post": p00_raw["sentinel_post"],
            },
            "p01_dispatch": {
                "pre": p01_raw["sentinel_pre"],
                "post": p01_raw["sentinel_post"],
            },
            "p10_residency": {
                "pre": p10_raw["sentinel_pre"],
                "post": p10_raw["sentinel_post"],
            },
            "p11_sync_shared": {
                "pre": p11_raw["sentinel_pre"],
                "post": p11_raw["sentinel_post"],
            },
        },
    }

    part_payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_V1,
        "part_id": "part_p0_p1",
        "probe_family": "P0_P1",
        "gate_ids": ["G1", "G2", "G3", "G4", "G5", "G6"],
        "target": target.to_dict(),
        "environment": environment.to_dict(),
        "sentinel_drift": sentinel_summary,
        "compiler_metadata": {
            "compiler_version": compiler_version,
            "compile_flags": list(COMPILE_FLAGS),
            "probes": {
                b["probe_stem"]: {
                    "source_path": b["source_path"],
                    "asm_path": b["asm_path"],
                    "binary_path": b["binary_path"],
                    "raw_json_path": b["raw_json_path"],
                    "source_hash": b["source_hash"],
                    "asm_hash": b["asm_hash"],
                    "binary_hash": b["binary_hash"],
                    "compile_seconds": b["compile_seconds"],
                    "execute_seconds": b["execute_seconds"],
                    "kernel_count": len(b["asm_kernels"]),
                    "asm_kernels": b["asm_kernels"],
                }
                for b in (p00, p01, p10, p11)
            },
        },
        "core_fields": {k: v.to_dict() for k, v in core_fields.items()},
        "refinements": {
            "residency_topology": residency_topology.to_dict(),
        },
        "gate_g6_mixed_smem": gate_g6_summary,
        "gate_g5_residency": gate_g5_summary,
        "p10_enriched_ladders": enriched_ladders,
        "p10_spill_witnesses": spill_witness_points,
        "p10_enriched_cliffs": enriched_cliffs,
        "records": [r.to_dict() for r in probe_records],
        "raw_probe_outputs": {
            "p00_inventory": p00_raw,
            "p01_dispatch": p01_raw,
            "p10_residency": p10_raw,
            "p11_sync_shared": p11_raw,
        },
        "session_elapsed_seconds": round(time.monotonic() - t_session_start, 3),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(part_payload, indent=2, allow_nan=False) + "\n"
    out_json.write_text(encoded, encoding="utf-8")
    return part_payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="Physical GPU index for MACA_VISIBLE_DEVICES (default: 0)")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR, help="Build directory for .s and binaries")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON, help="Output JSON path for part_p0_p1.json")
    parser.add_argument("--reuse-build", action="store_true", help="Reuse existing binaries/.s when source SHA-256 matches")
    args = parser.parse_args(argv)

    payload = run_all_p0_p1(
        visible_gpu=args.device,
        build_dir=args.build_dir.resolve(),
        out_json=args.out.resolve(),
        reuse_build=args.reuse_build,
    )
    g6 = payload["gate_g6_mixed_smem"]
    g5 = payload["gate_g5_residency"]
    sd = payload["sentinel_drift"]
    print(
        f"[run_p0_p1] Wrote {args.out.resolve()} | "
        f"records={len(payload['records'])} core_fields={len(payload['core_fields'])} | "
        f"G6(8B+2040B)={g6['discriminator_8b_plus_2040b']['B_observed_peak_per_cu']} CTAs/CU "
        f"({g6['confirmed_combine_rule']}) | "
        f"G5 contradictions={g5['observed_capacity_contradictions']} | "
        f"max_sentinel_drift={sd['cross_session_max_relative_drift']:.4%} | "
        f"elapsed={payload['session_elapsed_seconds']:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
