"""Build, execute, parse, and validate Probe P5.0 (Gate G9 Multi-Device Fabric Foundation)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from gpu_perf_sim.hw_probe.archive import ProbeRecord
from gpu_perf_sim.hw_probe.extensions.introspection.maca_asm_parser import (
    DEFAULT_MXCC_PATH,
    compile_maca_binary,
    compile_xcore1000_assembly,
    get_mxcc_version,
    parse_xcore1000_asm_file,
    sha256_file,
)
from gpu_perf_sim.op_sim.profile import (
    ArchiveReference,
    CaptureEnvironment,
    ContentionDomain,
    CurvePayload,
    DirectedLink,
    EvidenceValue,
    FabricProfile,
    SCHEMA_VERSION_V1,
    TargetIdentity,
    TransportMode,
    audit_fabric_certified_capacity_replay,
    validate_fabric_profile,
)


PROBES_DIR: Path = Path(__file__).resolve().parent
SRC_ROOT: Path = PROBES_DIR.parents[2]
PROJECT_ROOT: Path = SRC_ROOT.parent
DEFAULT_BUILD_DIR: Path = PROJECT_ROOT / "build" / "phase1_p5"
DEFAULT_OUT_PATH: Path = PROJECT_ROOT / "build" / "phase1_capture" / "part_p5.json"
P50_CU_PATH: Path = PROBES_DIR / "p50_fabric.cu"


class _InMemoryRecordLookup:
    """Lightweight EvidenceLookupArchive adapter verifying evidence_id resolution before archiving."""

    def __init__(self, records: Sequence[ProbeRecord], manifest_sha256: str) -> None:
        self._eids = frozenset(r.evidence_id for r in records)
        self.manifest_sha256 = manifest_sha256

    def has_evidence(self, evidence_id: str) -> bool:
        return evidence_id in self._eids


def _resolve_isolated_child_env_and_device_arg(
    devices: Optional[str],
    base_env: Optional[Mapping[str, str]] = None,
) -> Tuple[Dict[str, str], Optional[str]]:
    """Resolve child environment and `--devices` CLI flag without escaping MACA_VISIBLE_DEVICES."""
    env = dict(os.environ if base_env is None else base_env)
    if devices is None or not devices.strip():
        return env, None

    req = [tok.strip() for tok in devices.split(",") if tok.strip()]
    if len(req) < 2:
        raise ValueError(f"P5 fabric probe requires at least 2 devices, got {devices!r}")

    existing_vis_raw = env.get("MACA_VISIBLE_DEVICES") or env.get("CUDA_VISIBLE_DEVICES")
    if existing_vis_raw and existing_vis_raw.strip():
        vis = [tok.strip() for tok in existing_vis_raw.split(",") if tok.strip()]
        if all(r in vis for r in req):
            env["MACA_VISIBLE_DEVICES"] = ",".join(req)
            if "CUDA_VISIBLE_DEVICES" in env:
                env["CUDA_VISIBLE_DEVICES"] = ",".join(req)
            return env, None
        if all(r.isdigit() and 0 <= int(r) < len(vis) for r in req):
            return env, ",".join(req)
        raise ValueError(
            f"Requested --devices={devices!r} violates active visible device isolation "
            f"({existing_vis_raw!r})"
        )

    env["MACA_VISIBLE_DEVICES"] = ",".join(req)
    return env, None


def query_mxsmi_telemetry(pci_bdfs: Sequence[str]) -> Dict[str, Any]:
    """Best-effort read-only telemetry query (driver/SDK versions & temperatures) via mx-smi."""
    out: Dict[str, Any] = {
        "driver_version": "",
        "sdk_version": "",
        "temperatures_c": [],
    }
    try:
        res = subprocess.run(
            ["mx-smi"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return out

    if res.returncode != 0 or not res.stdout:
        return out

    m_drv = re.search(r"Kernel Mode Driver Version:\s*([^\s|]+)", res.stdout)
    if m_drv:
        out["driver_version"] = m_drv.group(1).strip()
    m_sdk = re.search(r"MACA Version:\s*([^\s|]+)", res.stdout)
    if m_sdk:
        out["sdk_version"] = m_sdk.group(1).strip()

    wanted_bdfs = {b.lower() for b in pci_bdfs if b}
    lines = res.stdout.splitlines()
    temps: List[float] = []
    for idx, line in enumerate(lines):
        low = line.lower()
        if any(bdf in low for bdf in wanted_bdfs):
            if idx + 1 < len(lines):
                m_temp = re.search(r"\b([0-9]+(?:\.[0-9]+)?)C\b", lines[idx + 1])
                if m_temp:
                    temps.append(float(m_temp.group(1)))
    out["temperatures_c"] = temps
    return out


def compile_p50_fabric(
    build_dir: Union[str, Path] = DEFAULT_BUILD_DIR,
    *,
    mxcc_path: Union[str, Path] = DEFAULT_MXCC_PATH,
) -> Dict[str, Any]:
    """Compile `p50_fabric.cu` executable + xcore1000 `.s` assembly and parse kernel metadata."""
    bdir = Path(build_dir).resolve()
    bdir.mkdir(parents=True, exist_ok=True)
    bin_path = bdir / "p50_fabric"
    asm_path = bdir / "p50_fabric.s"

    compile_xcore1000_assembly(
        P50_CU_PATH,
        asm_path,
        include_dirs=[SRC_ROOT],
        mxcc_path=mxcc_path,
    )
    compile_maca_binary(
        P50_CU_PATH,
        bin_path,
        include_dirs=[SRC_ROOT],
        mxcc_path=mxcc_path,
    )

    asm_kernels = parse_xcore1000_asm_file(asm_path, kernels_only=True)
    for ksym, kmeta in asm_kernels.items():
        if kmeta.get("spills", {}).get("has_spill"):
            raise RuntimeError(f"Forbidden register spill detected in P5 kernel {ksym}: {kmeta['spills']}")

    return {
        "source_path": str(P50_CU_PATH),
        "binary_path": str(bin_path),
        "asm_path": str(asm_path),
        "source_hash": sha256_file(P50_CU_PATH),
        "binary_hash": sha256_file(bin_path),
        "compiler_version": get_mxcc_version(mxcc_path),
        "compile_flags": ["-gcc-version=11", "-x", "maca", "-std=c++17", "-O3"],
        "asm_kernels": asm_kernels,
    }


def _aggregate_instruction_summary(asm_kernels: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    totals: Dict[str, int] = {}
    per_kernel: Dict[str, Any] = {}
    for sym, meta in sorted(asm_kernels.items()):
        ic = dict(meta.get("instruction_counts") or {})
        for k, v in ic.items():
            if isinstance(v, int):
                totals[k] = totals.get(k, 0) + v
        per_kernel[sym] = {
            "num_mt_regs": meta.get("num_mt_regs"),
            "allocated_mt_regs_per_thread": meta.get("allocated_mt_regs_per_thread"),
            "num_st_regs": meta.get("num_st_regs"),
            "allocated_st_regs_per_warp": meta.get("allocated_st_regs_per_warp"),
            "max_warps_per_peu": meta.get("max_warps_per_peu"),
            "lds_raw_bytes": meta.get("lds_raw_bytes", 0),
            "bsm_allocated_bytes": meta.get("bsm_allocated_bytes", 0),
            "has_spill": bool(meta.get("spills", {}).get("has_spill", False)),
            "spill_op_count": int(meta.get("spills", {}).get("spill_op_count", 0)),
            "total_instructions": ic.get("total_instructions", 0),
        }
    return {
        "kernel_count": len(per_kernel),
        "totals": totals,
        "kernels": per_kernel,
    }


def _safe_median(vals: Sequence[float]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return None
    return float(statistics.median(clean))


def parse_p50_raw_to_records_and_fabric(
    raw_output: Mapping[str, Any],
    *,
    source_hash: str,
    binary_hash: str,
    compiler_version: str,
    compile_flags: Sequence[str],
    asm_kernels: Mapping[str, Mapping[str, Any]],
    profile_id: str = "fabric-profile-v1",
    archive_uri: str = "manifest.json",
    archive_sha256: Optional[str] = None,
    telemetry: Optional[Mapping[str, Any]] = None,
) -> Tuple[Tuple[ProbeRecord, ...], FabricProfile, Dict[str, Any]]:
    """Transform raw `p50_fabric` JSON into validated `ProbeRecord`s and `FabricProfile v1.0`."""
    pv = raw_output.get("payload_verification")
    if not isinstance(pv, Mapping) or not pv.get("all_passed", False) or int(pv.get("failed_checks", 1)) != 0:
        raise ValueError(f"p50_fabric payload verification failed or missing: {pv!r}")
    if int(pv.get("mismatch_words", 1)) != 0 or int(pv.get("checks_run", 0)) <= 0:
        raise ValueError(f"p50_fabric reported mismatched words or zero checks: {pv!r}")

    f0 = raw_output["f0_topology"]
    f1 = raw_output["f1_directed_pairs"]
    f2 = raw_output["f2_multi_peer"]

    devices: List[Mapping[str, Any]] = list(f0["devices"])
    ngpu = int(f0["ngpu"])
    if ngpu < 2 or len(devices) != ngpu:
        raise ValueError(f"Expected >= 2 consistent devices in f0_topology, got ngpu={ngpu}")

    endpoints: Tuple[str, ...] = tuple(str(d["endpoint_id"]) for d in devices)
    is_multi_numa = bool(f0.get("is_multi_numa", False))

    clock_samples: Tuple[float, ...] = tuple(
        round(float(d.get("clock_rate_khz", 0)) / 1000.0, 3)
        for d in devices
        if float(d.get("clock_rate_khz", 0)) > 0
    )
    temp_samples: Tuple[float, ...] = tuple(
        float(t) for t in (telemetry or {}).get("temperatures_c", ())
    )

    inst_summary = _aggregate_instruction_summary(asm_kernels)
    runtime_kattrs = dict(raw_output.get("kernel_runtime_attributes") or {})

    # Index F1 entries by (mode, src_ep, dst_ep)
    f1_by_mode_pair: Dict[Tuple[str, str, str], Mapping[str, Any]] = {}
    for mode_key in (
        "unidirectional_dma",
        "unidirectional_cu",
        "bidirectional_dma",
        "bidirectional_cu",
    ):
        for entry in f1.get(mode_key, ()):
            s_ep = str(entry["src_endpoint"])
            d_ep = str(entry["dst_endpoint"])
            f1_by_mode_pair[(mode_key, s_ep, d_ep)] = entry

    # Build DirectedLinks and per-endpoint link memberships
    egress_members: Dict[str, List[str]] = {ep: [] for ep in endpoints}
    ingress_members: Dict[str, List[str]] = {ep: [] for ep in endpoints}
    cross_numa_links: List[str] = []
    all_link_ids: List[str] = []

    directed_links: List[DirectedLink] = []
    f1_timing_samples: List[float] = []

    per_ep_f1_max_egress: Dict[str, float] = {ep: 0.0 for ep in endpoints}
    per_ep_f1_max_ingress: Dict[str, float] = {ep: 0.0 for ep in endpoints}

    for s_ep in endpoints:
        for d_ep in endpoints:
            if s_ep == d_ep:
                continue
            lid = f"{s_ep}->{d_ep}"
            all_link_ids.append(lid)
            egress_members[s_ep].append(lid)
            ingress_members[d_ep].append(lid)

            dma_u = f1_by_mode_pair[("unidirectional_dma", s_ep, d_ep)]
            cu_u = f1_by_mode_pair.get(("unidirectional_cu", s_ep, d_ep), {})
            dma_b = f1_by_mode_pair.get(("bidirectional_dma", s_ep, d_ep), {})
            cu_b = f1_by_mode_pair.get(("bidirectional_cu", s_ep, d_ep), {})

            same_numa = bool(dma_u.get("same_numa", True))
            doms = [f"egress_{s_ep}", f"ingress_{d_ep}", "fabric_all_to_all"]
            if is_multi_numa and not same_numa:
                doms.append("inter_numa_bridge")
                cross_numa_links.append(lid)

            if bool(dma_u.get("supported", False)):
                alpha_us = float(dma_u["alpha_us"])
                sust_gbps = float(dma_u["sustained_gbps"])
                cand_peaks = [
                    float(dma_u.get("peak_gbps") or sust_gbps),
                    sust_gbps,
                ]
                for other in (cu_u, dma_b, cu_b):
                    if other.get("supported"):
                        if other.get("sustained_gbps") is not None:
                            cand_peaks.append(float(other["sustained_gbps"]))
                        if other.get("peak_gbps") is not None:
                            cand_peaks.append(float(other["peak_gbps"]))
                empirical_pair_max = max(cand_peaks)
                per_ep_f1_max_egress[s_ep] = max(per_ep_f1_max_egress[s_ep], empirical_pair_max)
                per_ep_f1_max_ingress[d_ep] = max(per_ep_f1_max_ingress[d_ep], empirical_pair_max)

                for pt in dma_u.get("size_sweep", ()):
                    f1_timing_samples.append(float(pt["median_us"]))

                # Never promote observed maxima into strict certified_max_GBps without independent architectural proof!
                directed_links.append(
                    DirectedLink(
                        link_id=lid,
                        source=s_ep,
                        destination=d_ep,
                        alpha_us=round(alpha_us, 6),
                        sustained_GBps=round(sust_gbps, 6),
                        certified_max_GBps=None,
                        domain_ids=tuple(doms),
                        support="supported",
                        status="measured",
                        evidence_ids=("p50.f1.directed_links",),
                    )
                )
            else:
                directed_links.append(
                    DirectedLink(
                        link_id=lid,
                        source=s_ep,
                        destination=d_ep,
                        alpha_us=None,
                        sustained_GBps=None,
                        certified_max_GBps=None,
                        domain_ids=tuple(doms),
                        support="unsupported",
                        status="measured",
                        evidence_ids=("p50.f1.directed_links",),
                        reason=str(dma_u.get("reason") or "P2P transfer unsupported on directed pair"),
                    )
                )

    # Analyze F2 fan-out, fan-in, and striped TX+RX
    fan_entries: List[Mapping[str, Any]] = list(f2.get("fanout_fanin", ()))
    striped_entries: List[Mapping[str, Any]] = list(f2.get("striped_bidirectional_tx_rx", ()))

    f2_fan_timing_samples: List[float] = [
        float(e["median_us"]) for e in fan_entries if e.get("supported") and e.get("median_us") is not None
    ]
    f2_striped_timing_samples: List[float] = [
        float(e["median_us"])
        for e in striped_entries
        if e.get("supported") and e.get("median_us") is not None
    ]

    max_striped_egress_dma = max(
        (
            float(e["per_gpu_egress_gbps"])
            for e in striped_entries
            if e.get("supported") and e.get("mechanism") == "dma_peer_async"
        ),
        default=0.0,
    )
    max_striped_egress_cu = max(
        (
            float(e["per_gpu_egress_gbps"])
            for e in striped_entries
            if e.get("supported") and e.get("mechanism") == "cu_remote_store"
        ),
        default=0.0,
    )
    max_striped_egress_any = max(max_striped_egress_dma, max_striped_egress_cu)

    max_striped_duplex_any = max(
        (float(e["per_gpu_duplex_tx_rx_gbps"]) for e in striped_entries if e.get("supported")),
        default=0.0,
    )
    max_cluster_tx_any = max(
        (float(e["cluster_aggregate_tx_gbps"]) for e in striped_entries if e.get("supported")),
        default=0.0,
    )

    fanout_max_by_ep: Dict[str, float] = {}
    fanin_max_by_ep: Dict[str, float] = {}
    for e in fan_entries:
        if not e.get("supported"):
            continue
        rep_ep = str(e["root_endpoint"])
        agg = float(e["aggregate_gbps"])
        if e["direction"] == "fanout":
            fanout_max_by_ep[rep_ep] = max(fanout_max_by_ep.get(rep_ep, 0.0), agg)
        else:
            fanin_max_by_ep[rep_ep] = max(fanin_max_by_ep.get(rep_ep, 0.0), agg)

    global_fanout_max = max(fanout_max_by_ep.values(), default=max_striped_egress_any)
    global_fanin_max = max(fanin_max_by_ep.values(), default=max_striped_egress_any)

    # ContentionDomains — never promote empirical bandwidth maxima into certified_capacity_GBps!
    # Clearly distinguish dedicated multi-peer root sweeps (e.g. GPU0/GPU4) from striped-inferred endpoints.
    contention_domains: List[ContentionDomain] = []
    for ep in endpoints:
        has_dedicated_fanout = ep in fanout_max_by_ep
        ep_sust_out = max(
            fanout_max_by_ep.get(ep, 0.0),
            max_striped_egress_any,
            per_ep_f1_max_egress[ep],
        )
        if ep_sust_out > 0:
            out_status = "measured" if has_dedicated_fanout else "inferred"
            out_eids: Tuple[str, ...] = (
                ("p50.f1.directed_links", "p50.f2.fanout_fanin", "p50.f2.striped_tx_rx")
                if has_dedicated_fanout
                else ("p50.f1.directed_links", "p50.f2.striped_tx_rx")
            )
            out_reason = (
                "dedicated_root_fanout_sweep_and_striped_measured"
                if has_dedicated_fanout
                else "inferred_from_pairwise_and_striped_no_dedicated_root_fanout_sweep"
            )
        else:
            out_status = "unknown"
            out_eids = ()
            out_reason = f"No supported egress transfers observed for {ep}"

        contention_domains.append(
            ContentionDomain(
                domain_id=f"egress_{ep}",
                kind="endpoint_egress",
                certified_capacity_GBps=None,
                sustained_capacity_GBps=round(ep_sust_out, 6) if ep_sust_out > 0 else None,
                member_links=tuple(egress_members[ep]),
                incidence_weights={lid: 1.0 for lid in egress_members[ep]},
                status=out_status,
                evidence_ids=out_eids,
                reason=out_reason,
            )
        )

        has_dedicated_fanin = ep in fanin_max_by_ep
        ep_sust_in = max(
            fanin_max_by_ep.get(ep, 0.0),
            max_striped_egress_any,
            per_ep_f1_max_ingress[ep],
        )
        if ep_sust_in > 0:
            in_status = "measured" if has_dedicated_fanin else "inferred"
            in_eids: Tuple[str, ...] = (
                ("p50.f1.directed_links", "p50.f2.fanout_fanin", "p50.f2.striped_tx_rx")
                if has_dedicated_fanin
                else ("p50.f1.directed_links", "p50.f2.striped_tx_rx")
            )
            in_reason = (
                "dedicated_root_fanin_sweep_and_striped_measured"
                if has_dedicated_fanin
                else "inferred_from_pairwise_and_striped_no_dedicated_root_fanin_sweep"
            )
        else:
            in_status = "unknown"
            in_eids = ()
            in_reason = f"No supported ingress transfers observed for {ep}"

        contention_domains.append(
            ContentionDomain(
                domain_id=f"ingress_{ep}",
                kind="endpoint_ingress",
                certified_capacity_GBps=None,
                sustained_capacity_GBps=round(ep_sust_in, 6) if ep_sust_in > 0 else None,
                member_links=tuple(ingress_members[ep]),
                incidence_weights={lid: 1.0 for lid in ingress_members[ep]},
                status=in_status,
                evidence_ids=in_eids,
                reason=in_reason,
            )
        )

    max_cross_numa_striped_gbps = 0.0
    if is_multi_numa and cross_numa_links:
        cross_bws = [
            dl.sustained_GBps
            for dl in directed_links
            if dl.link_id in cross_numa_links and dl.sustained_GBps is not None
        ]
        for e in striped_entries:
            if e.get("supported") and e.get("median_us") and float(e["median_us"]) > 0.0:
                bpp = (
                    float(e["bytes_per_peer"])
                    if e.get("bytes_per_peer") is not None
                    else float(e["per_gpu_tx_bytes"]) / max(1.0, float(ngpu - 1))
                )
                cross_bw = (len(cross_numa_links) * bpp) / (float(e["median_us"]) * 1e3)
                max_cross_numa_striped_gbps = max(max_cross_numa_striped_gbps, cross_bw)
        cross_sust = max(
            max_cross_numa_striped_gbps,
            max(cross_bws, default=0.0),
        )
        contention_domains.append(
            ContentionDomain(
                domain_id="inter_numa_bridge",
                kind="inter_numa_cut_hypothesized",
                certified_capacity_GBps=None,
                sustained_capacity_GBps=round(cross_sust, 6) if cross_sust > 0 else None,
                member_links=tuple(cross_numa_links),
                incidence_weights={lid: 1.0 for lid in cross_numa_links},
                status="inferred" if cross_sust > 0 else "unknown",
                evidence_ids=("p50.f0.topology", "p50.f1.directed_links", "p50.f2.striped_tx_rx")
                if cross_sust > 0
                else (),
                reason=(
                    "routing_provenance=hypothesized_by_numa_group; empirical cross-NUMA cut envelope "
                    "without physical routing proof"
                    if cross_sust > 0
                    else "No supported cross-NUMA links measured"
                ),
            )
        )

    cluster_sust = max_cluster_tx_any if max_cluster_tx_any > 0 else sum(per_ep_f1_max_egress.values())
    contention_domains.append(
        ContentionDomain(
            domain_id="fabric_all_to_all",
            kind="fabric_bisection",
            certified_capacity_GBps=None,
            sustained_capacity_GBps=round(cluster_sust, 6) if cluster_sust > 0 else None,
            member_links=tuple(all_link_ids),
            incidence_weights={lid: 1.0 for lid in all_link_ids},
            status="measured" if cluster_sust > 0 else "unknown",
            evidence_ids=("p50.f2.striped_tx_rx",) if cluster_sust > 0 else (),
            reason=None if cluster_sust > 0 else "No supported cluster all-to-all transfers measured",
        )
    )

    # TransportModes
    def _build_f1_transport_mode(mode_key: str, mode_id: str) -> TransportMode:
        entries = list(f1.get(mode_key, ()))
        sup_entries = [e for e in entries if e.get("supported")]
        if not sup_entries:
            reason = (
                str(entries[0].get("reason"))
                if entries and entries[0].get("reason")
                else f"Mode {mode_id} unsupported across active fabric pairs"
            )
            return TransportMode(
                mode_id=mode_id,
                support="unsupported",
                status="measured",
                alpha_us=None,
                sustained_GBps=None,
                alignment_bytes=16,
                coverage={"supported_pairs": 0, "total_pairs": len(entries)},
                evidence_ids=("p50.f1.directed_links",),
                reason=reason,
            )
        med_alpha = _safe_median([float(e["alpha_us"]) for e in sup_entries])
        med_sust = _safe_median([float(e["sustained_gbps"]) for e in sup_entries])
        cov: Dict[str, Any] = {
            "supported_pairs": len(sup_entries),
            "total_pairs": len(entries),
            "min_sustained_gbps": round(min(float(e["sustained_gbps"]) for e in sup_entries), 4),
            "max_sustained_gbps": round(max(float(e["sustained_gbps"]) for e in sup_entries), 4),
        }
        if "bidirectional" in mode_key:
            cov["median_duplex_gbps"] = round(
                float(_safe_median([float(e["duplex_sustained_gbps"]) for e in sup_entries]) or 0.0),
                4,
            )
        return TransportMode(
            mode_id=mode_id,
            support="supported",
            status="measured",
            alpha_us=round(float(med_alpha or 0.0), 6),
            sustained_GBps=round(float(med_sust or 0.0), 6),
            alignment_bytes=16,
            coverage=cov,
            evidence_ids=("p50.f1.directed_links",),
        )

    transport_modes: List[TransportMode] = [
        _build_f1_transport_mode("unidirectional_dma", "p2p_dma_unidirectional"),
        _build_f1_transport_mode("bidirectional_dma", "p2p_dma_bidirectional"),
        _build_f1_transport_mode("unidirectional_cu", "p2p_cu_remote_store_unidirectional"),
        _build_f1_transport_mode("bidirectional_cu", "p2p_cu_remote_store_bidirectional"),
    ]

    for mech, tm_id in (
        ("dma_peer_async", "striped_all_peers_tx_rx_dma"),
        ("cu_remote_store", "striped_all_peers_tx_rx_cu"),
    ):
        s_rows = [e for e in striped_entries if e.get("mechanism") == mech and e.get("supported")]
        if s_rows:
            best_row = max(s_rows, key=lambda r: float(r["per_gpu_egress_gbps"]))
            min_row = min(s_rows, key=lambda r: int(r["per_gpu_tx_bytes"]))
            transport_modes.append(
                TransportMode(
                    mode_id=tm_id,
                    support="supported",
                    status="measured",
                    alpha_us=round(float(min_row["median_us"]), 6),
                    sustained_GBps=round(float(best_row["per_gpu_egress_gbps"]), 6),
                    alignment_bytes=16,
                    coverage={
                        "ngpu": ngpu,
                        "peers_per_gpu": ngpu - 1,
                        "per_gpu_duplex_tx_rx_gbps": round(float(best_row["per_gpu_duplex_tx_rx_gbps"]), 4),
                        "cluster_aggregate_tx_gbps": round(float(best_row["cluster_aggregate_tx_gbps"]), 4),
                    },
                    evidence_ids=("p50.f2.striped_tx_rx",),
                )
            )
        else:
            unsup_rows = [e for e in striped_entries if e.get("mechanism") == mech]
            reason = (
                str(unsup_rows[0].get("reason"))
                if unsup_rows and unsup_rows[0].get("reason")
                else f"Mode {tm_id} unsupported"
            )
            transport_modes.append(
                TransportMode(
                    mode_id=tm_id,
                    support="unsupported",
                    status="measured",
                    alpha_us=None,
                    sustained_GBps=None,
                    alignment_bytes=16,
                    coverage={"ngpu": ngpu, "peers_per_gpu": ngpu - 1},
                    evidence_ids=("p50.f2.striped_tx_rx",),
                    reason=reason,
                )
            )

    # Measured Service Curves
    f1_curves: Dict[str, EvidenceValue] = {}
    for mode_key, curve_key, bidir in (
        ("unidirectional_dma", "f1_unidirectional_dma", False),
        ("unidirectional_cu", "f1_unidirectional_cu", False),
        ("bidirectional_dma", "f1_bidirectional_dma", True),
        ("bidirectional_cu", "f1_bidirectional_cu", True),
    ):
        rows: List[Dict[str, Any]] = []
        for entry in f1.get(mode_key, ()):
            if not entry.get("supported"):
                continue
            s_ep = str(entry["src_endpoint"])
            d_ep = str(entry["dst_endpoint"])
            for pt in entry.get("size_sweep", ()):
                row: Dict[str, Any] = {
                    "src": s_ep,
                    "dst": d_ep,
                    "message_bytes": int(pt["bytes"]),
                    "median_us": round(float(pt["median_us"]), 6),
                    "iqr_us": round(float(pt["iqr_us"]), 6),
                    "bandwidth_gbps": round(float(pt["gbps"]), 6),
                }
                if bidir:
                    row["duplex_gbps"] = round(float(pt["duplex_gbps"]), 6)
                rows.append(row)
        if rows:
            outputs = [
                {"name": "median_us", "unit": "us"},
                {"name": "iqr_us", "unit": "us"},
                {"name": "bandwidth_gbps", "unit": "GB/s"},
            ]
            if bidir:
                outputs.append({"name": "duplex_gbps", "unit": "GB/s"})
            curve = CurvePayload(
                axes=(
                    {"name": "src", "unit": "endpoint"},
                    {"name": "dst", "unit": "endpoint"},
                    {"name": "message_bytes", "unit": "bytes"},
                ),
                outputs=tuple(outputs),
                rows=tuple(rows),
                interpolation="piecewise_linear",
                extrapolation="forbidden",
            )
            f1_curves[curve_key] = EvidenceValue(
                status="measured",
                support="supported",
                unit="GB/s",
                scope="link",
                value=curve,
                coverage={"ngpu": ngpu, "row_count": len(rows)},
                evidence_ids=("p50.f1.directed_links",),
            )

    f2_fan_curves: Dict[str, EvidenceValue] = {}
    for direction, curve_key, out_col in (
        ("fanout", "f2_multi_peer_fanout", "aggregate_bout_gbps"),
        ("fanin", "f2_multi_peer_fanin", "aggregate_bin_gbps"),
    ):
        rows = []
        for e in fan_entries:
            if e.get("direction") != direction or not e.get("supported"):
                continue
            rows.append(
                {
                    "root": str(e["root_endpoint"]),
                    "mechanism": str(e["mechanism"]),
                    "sizing_mode": str(e["sizing_mode"]),
                    "peer_count_k": int(e["k"]),
                    "median_us": round(float(e["median_us"]), 6),
                    out_col: round(float(e["aggregate_gbps"]), 6),
                    "per_peer_gbps": round(float(e["per_peer_gbps"]), 6),
                }
            )
        if rows:
            curve = CurvePayload(
                axes=(
                    {"name": "root", "unit": "endpoint"},
                    {"name": "mechanism", "unit": "mode"},
                    {"name": "sizing_mode", "unit": "mode"},
                    {"name": "peer_count_k", "unit": "count"},
                ),
                outputs=(
                    {"name": "median_us", "unit": "us"},
                    {"name": out_col, "unit": "GB/s"},
                    {"name": "per_peer_gbps", "unit": "GB/s"},
                ),
                rows=tuple(rows),
                interpolation="regime_local",
                extrapolation="forbidden",
            )
            f2_fan_curves[curve_key] = EvidenceValue(
                status="measured",
                support="supported",
                unit="GB/s",
                scope="endpoint",
                value=curve,
                coverage={"ngpu": ngpu, "max_k": ngpu - 1, "row_count": len(rows)},
                evidence_ids=("p50.f2.fanout_fanin",),
            )

    f2_striped_curves: Dict[str, EvidenceValue] = {}
    striped_rows: List[Dict[str, Any]] = []
    for e in striped_entries:
        if not e.get("supported"):
            continue
        striped_rows.append(
            {
                "mechanism": str(e["mechanism"]),
                "workload_label": str(e["label"]),
                "per_gpu_tx_bytes": int(e["per_gpu_tx_bytes"]),
                "median_us": round(float(e["median_us"]), 6),
                "per_gpu_egress_gbps": round(float(e["per_gpu_egress_gbps"]), 6),
                "per_gpu_duplex_tx_rx_gbps": round(float(e["per_gpu_duplex_tx_rx_gbps"]), 6),
                "cluster_aggregate_tx_gbps": round(float(e["cluster_aggregate_tx_gbps"]), 6),
            }
        )
    if striped_rows:
        f2_striped_curves["f2_striped_bidirectional_tx_rx"] = EvidenceValue(
            status="measured",
            support="supported",
            unit="GB/s",
            scope="fabric",
            value=CurvePayload(
                axes=(
                    {"name": "mechanism", "unit": "mode"},
                    {"name": "workload_label", "unit": "regime"},
                    {"name": "per_gpu_tx_bytes", "unit": "bytes"},
                ),
                outputs=(
                    {"name": "median_us", "unit": "us"},
                    {"name": "per_gpu_egress_gbps", "unit": "GB/s"},
                    {"name": "per_gpu_duplex_tx_rx_gbps", "unit": "GB/s"},
                    {"name": "cluster_aggregate_tx_gbps", "unit": "GB/s"},
                ),
                rows=tuple(striped_rows),
                interpolation="piecewise_linear",
                extrapolation="forbidden",
            ),
            coverage={"ngpu": ngpu, "peers_per_gpu": ngpu - 1, "row_count": len(striped_rows)},
            evidence_ids=("p50.f2.striped_tx_rx",),
        )

    # Strict certified capacity limits remain empty unless backed by independent architectural proof.
    # All observed empirical bandwidth ceilings live in `measured_service_curves["empirical_capacity_envelope"]`.
    uni_link_vals = [dl.sustained_GBps for dl in directed_links if dl.sustained_GBps is not None]
    any_mode_pair_vals = [v for v in per_ep_f1_max_egress.values() if v > 0]
    bi_duplex_vals = [
        float(e["duplex_sustained_gbps"])
        for mode_k in ("bidirectional_dma", "bidirectional_cu")
        for e in f1.get(mode_k, ())
        if e.get("supported") and e.get("duplex_sustained_gbps") is not None
    ]

    cap_limits: Dict[str, EvidenceValue] = {}

    dedicated_fanout_roots = sorted(fanout_max_by_ep.keys())
    dedicated_fanin_roots = sorted(fanin_max_by_ep.keys())
    striped_only_fanout_eps = [ep for ep in endpoints if ep not in fanout_max_by_ep]
    striped_only_fanin_eps = [ep for ep in endpoints if ep not in fanin_max_by_ep]
    routing_prov = "hypothesized_by_numa_group" if is_multi_numa else "single_numa_observed"

    empirical_envelope_payload: Dict[str, Any] = {
        "single_link_unidirectional_max_gbps": round(max(uni_link_vals), 6) if uni_link_vals else None,
        "single_link_any_mode_max_gbps": round(max(any_mode_pair_vals), 6) if any_mode_pair_vals else None,
        "single_pair_duplex_max_gbps": round(max(bi_duplex_vals), 6) if bi_duplex_vals else None,
        "endpoint_dedicated_root_fanout_max_gbps": (
            round(max(fanout_max_by_ep.values()), 6) if fanout_max_by_ep else None
        ),
        "endpoint_dedicated_root_fanin_max_gbps": (
            round(max(fanin_max_by_ep.values()), 6) if fanin_max_by_ep else None
        ),
        "dedicated_root_fanout_by_endpoint_gbps": {
            ep: round(fanout_max_by_ep[ep], 6) for ep in dedicated_fanout_roots
        },
        "dedicated_root_fanin_by_endpoint_gbps": {
            ep: round(fanin_max_by_ep[ep], 6) for ep in dedicated_fanin_roots
        },
        "per_endpoint_egress_envelope": {
            ep: {
                "empirical_sustained_gbps": round(
                    max(fanout_max_by_ep.get(ep, 0.0), max_striped_egress_any, per_ep_f1_max_egress[ep]),
                    6,
                ),
                "measurement_provenance": (
                    "dedicated_root_sweep"
                    if ep in fanout_max_by_ep
                    else "striped_and_pairwise_inferred"
                ),
            }
            for ep in endpoints
        },
        "per_endpoint_ingress_envelope": {
            ep: {
                "empirical_sustained_gbps": round(
                    max(fanin_max_by_ep.get(ep, 0.0), max_striped_egress_any, per_ep_f1_max_ingress[ep]),
                    6,
                ),
                "measurement_provenance": (
                    "dedicated_root_sweep"
                    if ep in fanin_max_by_ep
                    else "striped_and_pairwise_inferred"
                ),
            }
            for ep in endpoints
        },
        "endpoint_striped_egress_under_rx_max_gbps": (
            round(max_striped_egress_any, 6) if max_striped_egress_any > 0 else None
        ),
        "endpoint_striped_duplex_tx_rx_max_gbps": (
            round(max_striped_duplex_any, 6) if max_striped_duplex_any > 0 else None
        ),
        "cluster_striped_aggregate_tx_max_gbps": (
            round(max_cluster_tx_any, 6) if max_cluster_tx_any > 0 else None
        ),
        "cross_numa_striped_empirical_max_gbps": (
            round(max_cross_numa_striped_gbps, 6) if max_cross_numa_striped_gbps > 0 else None
        ),
        "routing_provenance": routing_prov,
    }
    envelope_eids: List[str] = []
    if uni_link_vals or bi_duplex_vals:
        envelope_eids.append("p50.f1.directed_links")
    if fanout_max_by_ep or fanin_max_by_ep:
        envelope_eids.append("p50.f2.fanout_fanin")
    if striped_rows:
        envelope_eids.append("p50.f2.striped_tx_rx")
    if not envelope_eids:
        envelope_eids.append("p50.f0.topology")

    f2_striped_curves["empirical_capacity_envelope"] = EvidenceValue(
        status="measured",
        support="supported",
        unit="GB/s",
        scope="fabric",
        value=empirical_envelope_payload,
        coverage={
            "ngpu": ngpu,
            "certified_architectural_proof_present": False,
            "routing_provenance": routing_prov,
            "dedicated_fanout_sweep_roots": dedicated_fanout_roots,
            "dedicated_fanin_sweep_roots": dedicated_fanin_roots,
            "striped_inferred_only_fanout_endpoints": striped_only_fanout_eps,
            "striped_inferred_only_fanin_endpoints": striped_only_fanin_eps,
            "cross_numa_directed_link_count": len(cross_numa_links),
        },
        evidence_ids=tuple(envelope_eids),
    )

    routing_options: Tuple[Mapping[str, Any], ...] = (
        {
            "route_id": "direct_p2p",
            "hops": 1,
            "full_mesh_p2p": bool(f0["full_mesh_p2p"]),
            "supported_directed_pairs": int(f0["supported_directed_pairs"]),
            "total_directed_pairs": int(f0["total_directed_pairs"]),
            "is_multi_numa": is_multi_numa,
            "routing_provenance": routing_prov,
            "dedicated_fanout_sweep_roots": dedicated_fanout_roots,
            "striped_inferred_only_endpoints": striped_only_fanout_eps,
            "evidence_ids": ["p50.f0.topology"],
        },
    )

    correctness_payload = {
        "passed": True,
        "encoding_scheme": str(pv["encoding_scheme"]),
        "checks_run": int(pv["checks_run"]),
        "passed_checks": int(pv["passed_checks"]),
        "failed_checks": int(pv["failed_checks"]),
        "total_words_verified": int(pv["total_words_verified"]),
        "total_bytes_verified": int(pv["total_bytes_verified"]),
        "mismatch_words": int(pv["mismatch_words"]),
    }

    # Build the 4 canonical P5 ProbeRecords embedding `payload["fabric"]` for DeterministicProfileBuilder
    rec_f0 = ProbeRecord(
        evidence_id="p50.f0.topology",
        probe_id="p50",
        source_hash=source_hash,
        binary_hash=binary_hash,
        compiler_version=compiler_version,
        compile_flags=tuple(compile_flags),
        emitted_instruction_summary=inst_summary,
        resource_attributes=runtime_kattrs,
        correctness_result=correctness_payload,
        timing_samples=(),
        clock_samples=clock_samples,
        temperature_samples=temp_samples,
        cache_protocol="device_topology_discovery",
        payload={
            "gate_id": "G9",
            "section": "F0_topology",
            "f0_topology": dict(f0),
            "fabric": {
                "endpoints": list(endpoints),
                "routing_options": [dict(r) for r in routing_options],
            },
        },
    )

    rec_f1 = ProbeRecord(
        evidence_id="p50.f1.directed_links",
        probe_id="p50",
        source_hash=source_hash,
        binary_hash=binary_hash,
        compiler_version=compiler_version,
        compile_flags=tuple(compile_flags),
        emitted_instruction_summary=inst_summary,
        resource_attributes=runtime_kattrs,
        correctness_result=correctness_payload,
        timing_samples=tuple(f1_timing_samples[:256]),
        clock_samples=clock_samples,
        temperature_samples=temp_samples,
        cache_protocol="persistent_peer_buffers_randomized_3block",
        payload={
            "gate_id": "G9",
            "section": "F1_directed_pairs",
            "message_sizes_bytes": list(f1["message_sizes_bytes"]),
            "fabric": {
                "endpoints": list(endpoints),
                "directed_links": [dl.to_dict() for dl in directed_links],
                "transport_modes": [tm.to_dict() for tm in transport_modes[:4]],
                "measured_service_curves": {k: v.to_dict() for k, v in f1_curves.items()},
                "certified_capacity_limits": {
                    k: v.to_dict()
                    for k, v in cap_limits.items()
                    if k in {"single_link_unidirectional_max_gbps", "single_pair_duplex_max_gbps"}
                },
            },
        },
    )

    rec_f2_fan = ProbeRecord(
        evidence_id="p50.f2.fanout_fanin",
        probe_id="p50",
        source_hash=source_hash,
        binary_hash=binary_hash,
        compiler_version=compiler_version,
        compile_flags=tuple(compile_flags),
        emitted_instruction_summary=inst_summary,
        resource_attributes=runtime_kattrs,
        correctness_result=correctness_payload,
        timing_samples=tuple(f2_fan_timing_samples),
        clock_samples=clock_samples,
        temperature_samples=temp_samples,
        cache_protocol="simultaneous_gated_multi_peer_randomized_3block",
        payload={
            "gate_id": "G9",
            "section": "F2_fanout_fanin",
            "fanout_fanin": fan_entries,
            "fabric": {
                "contention_domains": [
                    cd.to_dict() for cd in contention_domains if cd.domain_id != "fabric_all_to_all"
                ],
                "measured_service_curves": {k: v.to_dict() for k, v in f2_fan_curves.items()},
                "certified_capacity_limits": {
                    k: v.to_dict()
                    for k, v in cap_limits.items()
                    if k in {"endpoint_multi_peer_fanout_max_gbps", "endpoint_multi_peer_fanin_max_gbps"}
                },
            },
        },
    )

    rec_f2_striped = ProbeRecord(
        evidence_id="p50.f2.striped_tx_rx",
        probe_id="p50",
        source_hash=source_hash,
        binary_hash=binary_hash,
        compiler_version=compiler_version,
        compile_flags=tuple(compile_flags),
        emitted_instruction_summary=inst_summary,
        resource_attributes=runtime_kattrs,
        correctness_result=correctness_payload,
        timing_samples=tuple(f2_striped_timing_samples),
        clock_samples=clock_samples,
        temperature_samples=temp_samples,
        cache_protocol="simultaneous_all_to_all_striped_tx_rx_randomized_3block",
        payload={
            "gate_id": "G9",
            "section": "F2_striped_bidirectional_tx_rx",
            "striped_bidirectional_tx_rx": striped_entries,
            "fabric": {
                "contention_domains": [
                    cd.to_dict() for cd in contention_domains if cd.domain_id == "fabric_all_to_all"
                ],
                "transport_modes": [tm.to_dict() for tm in transport_modes[4:]],
                "measured_service_curves": {k: v.to_dict() for k, v in f2_striped_curves.items()},
                "certified_capacity_limits": {
                    k: v.to_dict()
                    for k, v in cap_limits.items()
                    if k
                    in {
                        "endpoint_striped_egress_under_rx_max_gbps",
                        "endpoint_striped_duplex_tx_rx_max_gbps",
                        "cluster_striped_aggregate_tx_max_gbps",
                    }
                },
            },
        },
    )

    records = (rec_f0, rec_f1, rec_f2_fan, rec_f2_striped)

    all_curves: Dict[str, EvidenceValue] = {}
    all_curves.update(f1_curves)
    all_curves.update(f2_fan_curves)
    all_curves.update(f2_striped_curves)

    resolved_sha = archive_sha256 or hashlib.sha256(
        "".join(r.to_canonical_json_line() + "\n" for r in records).encode("utf-8")
    ).hexdigest()

    fabric_profile = FabricProfile(
        schema_version=SCHEMA_VERSION_V1,
        profile_id=profile_id,
        endpoints=endpoints,
        directed_links=tuple(sorted(directed_links, key=lambda x: x.link_id)),
        contention_domains=tuple(sorted(contention_domains, key=lambda x: x.domain_id)),
        routing_options=routing_options,
        transport_modes=tuple(sorted(transport_modes, key=lambda x: x.mode_id)),
        measured_service_curves={k: all_curves[k] for k in sorted(all_curves.keys())},
        certified_capacity_limits={k: cap_limits[k] for k in sorted(cap_limits.keys())},
        evidence_archive=ArchiveReference(uri=archive_uri, sha256=resolved_sha),
    )

    lookup = _InMemoryRecordLookup(records, resolved_sha)
    validate_fabric_profile(fabric_profile, archive=lookup)
    replay_audit = audit_fabric_certified_capacity_replay(fabric_profile)

    # Concise diagnostic summary comparing DMA vs CU, uni vs bi, fanout k=1..N-1, and striped TX+RX
    def _mode_stat(mkey: str, field_name: str) -> Dict[str, Optional[float]]:
        vals = [
            float(e[field_name])
            for e in f1.get(mkey, ())
            if e.get("supported") and e.get(field_name) is not None
        ]
        if not vals:
            return {"min": None, "median": None, "max": None}
        return {
            "min": round(min(vals), 4),
            "median": round(float(statistics.median(vals)), 4),
            "max": round(max(vals), 4),
        }

    fanout_scaling_summary: Dict[str, List[Dict[str, Any]]] = {}
    for e in fan_entries:
        if not e.get("supported"):
            continue
        skey = f"{e['root_endpoint']}_{e['direction']}_{e['mechanism']}_{e['sizing_mode']}"
        fanout_scaling_summary.setdefault(skey, []).append(
            {
                "k": int(e["k"]),
                "bytes_per_peer": int(e["bytes_per_peer"]),
                "median_us": round(float(e["median_us"]), 3),
                "aggregate_gbps": round(float(e["aggregate_gbps"]), 4),
                "per_peer_gbps": round(float(e["per_peer_gbps"]), 4),
            }
        )

    striped_summary = [
        {
            "label": str(e["label"]),
            "mechanism": str(e["mechanism"]),
            "bytes_per_peer": int(e["bytes_per_peer"]),
            "per_gpu_tx_bytes": int(e["per_gpu_tx_bytes"]),
            "median_us": round(float(e["median_us"]), 3),
            "per_gpu_egress_gbps": round(float(e["per_gpu_egress_gbps"]), 4),
            "per_gpu_duplex_tx_rx_gbps": round(float(e["per_gpu_duplex_tx_rx_gbps"]), 4),
            "cluster_aggregate_tx_gbps": round(float(e["cluster_aggregate_tx_gbps"]), 4),
            "per_link_gbps": round(float(e["per_link_gbps"]), 4),
        }
        for e in striped_entries
        if e.get("supported")
    ]

    summary = {
        "ngpu": ngpu,
        "endpoints": list(endpoints),
        "pci_bdfs": [str(d["pci_bdf"]) for d in devices],
        "numa_nodes": [int(d["numa_node"]) for d in devices],
        "full_mesh_p2p": bool(f0["full_mesh_p2p"]),
        "supported_directed_pairs": int(f0["supported_directed_pairs"]),
        "f1_unidirectional_dma_sustained_gbps": _mode_stat("unidirectional_dma", "sustained_gbps"),
        "f1_unidirectional_dma_alpha_us": _mode_stat("unidirectional_dma", "alpha_us"),
        "f1_unidirectional_cu_sustained_gbps": _mode_stat("unidirectional_cu", "sustained_gbps"),
        "f1_unidirectional_cu_alpha_us": _mode_stat("unidirectional_cu", "alpha_us"),
        "f1_bidirectional_dma_per_dir_gbps": _mode_stat("bidirectional_dma", "sustained_gbps"),
        "f1_bidirectional_dma_duplex_gbps": _mode_stat("bidirectional_dma", "duplex_sustained_gbps"),
        "f1_bidirectional_cu_per_dir_gbps": _mode_stat("bidirectional_cu", "sustained_gbps"),
        "f1_bidirectional_cu_duplex_gbps": _mode_stat("bidirectional_cu", "duplex_sustained_gbps"),
        "f2_fan_scaling": fanout_scaling_summary,
        "f2_striped_tx_rx": striped_summary,
        "empirical_capacity_envelope": empirical_envelope_payload,
        "certified_capacity_replay_audit": replay_audit,
        "payload_verification": correctness_payload,
    }
    return records, fabric_profile, summary


def rebuild_p5_bundle_from_existing_part(
    source_part_path: Union[str, Path],
    *,
    out_path: Union[str, Path],
    profile_id: str = "metax-c550-fabric-v1_1",
) -> Dict[str, Any]:
    """Deterministically rebuild a P5 part JSON from an existing captured `raw_probe_output` without touching GPUs."""
    src_path = Path(source_part_path).resolve()
    existing = json.loads(src_path.read_text(encoding="utf-8"))
    raw_output = existing["raw_probe_output"]
    comp = dict(existing.get("compiler_metadata") or {})
    env_dict = dict(existing.get("environment") or {})

    # Preserve original temperatures from archived records if present
    existing_recs = list(existing.get("records") or ())
    temps: Tuple[float, ...] = ()
    if existing_recs:
        temps = tuple(float(t) for t in existing_recs[0].get("temperature_samples", ()))
    telemetry = {
        "driver_version": str(env_dict.get("driver_version", "")),
        "sdk_version": str(env_dict.get("sdk_version", "")),
        "temperatures_c": list(temps),
    }

    records, fabric_profile, summary = parse_p50_raw_to_records_and_fabric(
        raw_output,
        source_hash=str(comp["source_hash"]),
        binary_hash=str(comp["binary_hash"]),
        compiler_version=str(comp.get("compiler_version") or env_dict.get("compiler_version") or ""),
        compile_flags=tuple(comp.get("compile_flags") or env_dict.get("compiler_flags") or ()),
        asm_kernels=dict(comp.get("asm_kernels") or {}),
        profile_id=profile_id,
        telemetry=telemetry,
    )

    part_bundle: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_V1,
        "part_id": "part_p5_v1_1",
        "probe_family": "P5",
        "gate_id": "G9",
        "rebuilt_from_part_sha256": sha256_file(src_path),
        "target": dict(existing["target"]),
        "environment": env_dict,
        "compiler_metadata": comp,
        "records": [r.to_dict() for r in records],
        "fabric_profile": fabric_profile.to_dict(),
        "summary": summary,
        "raw_probe_output": raw_output,
    }
    dest = Path(out_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(part_bundle, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return part_bundle


def run_p5_probe(
    *,
    out_path: Union[str, Path] = DEFAULT_OUT_PATH,
    build_dir: Union[str, Path] = DEFAULT_BUILD_DIR,
    devices: Optional[str] = None,
    blocks: int = 3,
    reps: int = 9,
    warmup: int = 2,
    seed: Optional[int] = None,
    profile_id: str = "metax-c550-fabric-v1",
    mxcc_path: Union[str, Path] = DEFAULT_MXCC_PATH,
) -> Dict[str, Any]:
    """Compile and run `p50_fabric.cu`, validate `FabricProfile v1.0`, and emit part JSON."""
    comp = compile_p50_fabric(build_dir=build_dir, mxcc_path=mxcc_path)
    child_env, cli_devices = _resolve_isolated_child_env_and_device_arg(devices)

    raw_json_path = Path(build_dir).resolve() / "p50_fabric_raw_last.json"
    cmd: List[str] = [
        comp["binary_path"],
        "--blocks",
        str(blocks),
        "--reps",
        str(reps),
        "--warmup",
        str(warmup),
        "--out",
        str(raw_json_path),
    ]
    if cli_devices is not None:
        cmd.extend(["--devices", cli_devices])
    if seed is not None:
        cmd.extend(["--seed", str(seed)])

    proc = subprocess.run(
        cmd,
        env=child_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"p50_fabric failed with exit code {proc.returncode}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    raw_output = json.loads(raw_json_path.read_text(encoding="utf-8"))
    pci_bdfs = [str(d.get("pci_bdf", "")) for d in raw_output["f0_topology"]["devices"]]
    telemetry = query_mxsmi_telemetry(pci_bdfs)

    records, fabric_profile, summary = parse_p50_raw_to_records_and_fabric(
        raw_output,
        source_hash=comp["source_hash"],
        binary_hash=comp["binary_hash"],
        compiler_version=comp["compiler_version"],
        compile_flags=comp["compile_flags"],
        asm_kernels=comp["asm_kernels"],
        profile_id=profile_id,
        telemetry=telemetry,
    )

    dev0 = raw_output["f0_topology"]["devices"][0]
    dev_name = str(dev0.get("name", "gpu")).strip()
    vendor = "metax" if "metax" in dev_name.lower() or "mxc" in dev_name.lower() else "generic"
    target = TargetIdentity(
        vendor=vendor,
        architecture="xcore1000" if vendor == "metax" else dev_name,
        device_id=dev_name.lower().replace(" ", "_"),
        partition_id=f"fabric_{raw_output['f0_topology']['ngpu']}gpu",
    )
    environment = CaptureEnvironment(
        driver_version=str(telemetry.get("driver_version", "")),
        sdk_version=str(telemetry.get("sdk_version", "")),
        compiler_version=str(comp["compiler_version"]),
        compiler_flags=tuple(comp["compile_flags"]),
        clock_policy="observed",
    )

    part_bundle: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_V1,
        "part_id": "part_p5",
        "probe_family": "P5",
        "gate_id": "G9",
        "target": target.to_dict(),
        "environment": environment.to_dict(),
        "compiler_metadata": {
            "source_path": comp["source_path"],
            "binary_path": comp["binary_path"],
            "asm_path": comp["asm_path"],
            "source_hash": comp["source_hash"],
            "binary_hash": comp["binary_hash"],
            "compiler_version": comp["compiler_version"],
            "compile_flags": list(comp["compile_flags"]),
            "asm_kernels": comp["asm_kernels"],
            "kernel_runtime_attributes": raw_output.get("kernel_runtime_attributes", {}),
        },
        "records": [r.to_dict() for r in records],
        "fabric_profile": fabric_profile.to_dict(),
        "summary": summary,
        "raw_probe_output": raw_output,
    }

    dest = Path(out_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(part_bundle, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return part_bundle


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compile, execute, and validate Probe P5.0 (Gate G9 Multi-Device Fabric Foundation)."
    )
    parser.add_argument(
        "--devices",
        type=str,
        default=None,
        help="Comma-separated GPU IDs to probe (default: all visible GPUs).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help=f"Output JSON path for P5 part bundle (default: {DEFAULT_OUT_PATH}).",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=DEFAULT_BUILD_DIR,
        help=f"Build directory for p50_fabric binary and .s assembly (default: {DEFAULT_BUILD_DIR}).",
    )
    parser.add_argument("--blocks", type=int, default=3, help="Number of randomized complete blocks (default: 3).")
    parser.add_argument("--reps", type=int, default=9, help="Total timed repetitions across blocks (default: 9).")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup launches on initial block (default: 2).")
    parser.add_argument("--seed", type=int, default=None, help="Optional deterministic PRNG seed.")
    parser.add_argument(
        "--profile-id",
        type=str,
        default="metax-c550-fabric-v1",
        help="FabricProfile profile_id string.",
    )
    parser.add_argument(
        "--replay-from-part",
        type=Path,
        default=None,
        help="Optional existing part_p5.json to deterministically rebuild from raw_probe_output without touching GPUs.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.replay_from_part is not None:
        bundle = rebuild_p5_bundle_from_existing_part(
            args.replay_from_part,
            out_path=args.out,
            profile_id=args.profile_id,
        )
    else:
        bundle = run_p5_probe(
            out_path=args.out,
            build_dir=args.build_dir,
            devices=args.devices,
            blocks=args.blocks,
            reps=args.reps,
            warmup=args.warmup,
            seed=args.seed,
            profile_id=args.profile_id,
        )
    s = bundle["summary"]
    print(
        f"[P5/G9] Completed on {s['ngpu']} GPUs ({', '.join(s['pci_bdfs'])}): "
        f"payload_checks={s['payload_verification']['passed_checks']}/{s['payload_verification']['checks_run']} passed, "
        f"uni_dma_median={s['f1_unidirectional_dma_sustained_gbps']['median']} GB/s, "
        f"uni_cu_median={s['f1_unidirectional_cu_sustained_gbps']['median']} GB/s -> {Path(args.out).resolve()}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
