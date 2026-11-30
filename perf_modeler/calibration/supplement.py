"""从 C550 真机原生补充微探针与纯显存跨机 RoCE 微探针拟合底层硬件校准参数。

严守防过拟合红线：
1. 本模块仅消费原生硬件微探针产物（c550_supplement_probes*.json 与纯显存 IBVerbs 微探针 c550_roce_24gpu_microprobe.json），
   严禁读取任何第 6 模块或 1800 用例业务算子的实测耗时。
2. 所有写入 HardwareProfile 的补测参数均生成对应的 FittedParameterRecord 白盒溯源条目，记录数学推导方式、微探针出处与节点间/样本间残差。
"""

import hashlib
import json
from math import ceil
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Optional, Union

from ..schemas.profile_schema import FittedParameterRecord, HardwareProfile


def apply_supplement(
    profile: HardwareProfile,
    path: Union[str, Path],
    roce_probe_path: Optional[Union[str, Path]] = None,
) -> HardwareProfile:
    """将单节点或多节点 C550 原生补充微探针数据融合写入 HardwareProfile。"""
    source = Path(path)
    artifact = json.loads(source.read_bytes())
    nodes: List[Dict[str, Any]] = artifact["nodes"] if "nodes" in artifact else [artifact]
    q = profile.quota
    for n in nodes:
        if (
            n["device"] != q.device_name
            or n["compute_units"] != q.cu_count
            or n["warp_size"] != q.wave_size
        ):
            raise ValueError(f"{n.get('hostname', 'node')}: supplemental device and profile differ")
    hosts = [n.get("hostname", f"node{i}") for i, n in enumerate(nodes)]
    if len(set(hosts)) != len(hosts):
        raise ValueError("Supplement contains repeated node measurements")

    adopted: Dict[str, Any] = {}
    if not profile.profile_id.endswith("_supplement"):
        profile.profile_id += "_supplement"

    def record(
        name: str,
        value: float,
        unit: str,
        accessor: Any,
        previous: Any,
        observations: List[float],
        rule: str,
        source_field: str,
        set_attr: bool = True,
    ) -> None:
        if set_attr:
            setattr(accessor, name.rsplit(".", 1)[-1], value)
        residual = (
            100.0 * sum(abs(value / v - 1.0) for v in observations if v != 0.0) / max(1, len(observations))
        )
        profile.fitted_records.append(
            FittedParameterRecord(
                param_name=name,
                value=float(round(value, 6)),
                unit=unit,
                tier="S1",
                formula_desc=rule,
                source_probes=[f"{source.name}#{h}/{source_field}" for h in hosts],
                fit_mape_pct=float(round(residual, 4)),
            )
        )
        adopted[name] = {
            "prior": previous,
            "value": value,
            "per_node_estimates": observations,
            "method": rule,
            "source_field": source_field,
        }

    # 1. 256 线程/块下全 68 档 SDK 驻留阶梯精确拟合寄存器对齐步长
    candidates = (1, 2, 4, 8, 16)
    selected: List[int] = []
    for node in nodes:
        rows = node["register_granularity_ladder_256thr"]
        max_blocks = min(q.max_blocks_per_cu, q.max_threads_per_cu // 256)
        exact = [
            step
            for step in candidates
            if all(
                min(max_blocks, q.registers_per_cu // (256 * step * ceil(r["num_regs"] / step)))
                == r["blocks_per_cu"]
                for r in rows
            )
        ]
        if len(exact) != 1:
            raise ValueError(f"{node.get('hostname', 'node')}: occupancy fits {exact} register quanta")
        selected.append(exact[0])
    if len(set(selected)) != 1:
        raise ValueError(f"Nodes disagree on occupancy rounding: {selected}")
    record(
        "quota.register_alloc_granularity_256thr",
        selected[0],
        "reg/thread",
        q,
        q.register_alloc_granularity,
        [float(x) for x in selected],
        "256 线程/块 68 档实测寄存器阶梯下唯一零误差拟合的 2 幂对齐粒度",
        "register_granularity_ladder_256thr",
    )

    # 2. 原生 mma_16x16x16{i8,f16,bf16} 二进制指令校验与多 CU 扩展曲线/INT8 峰值回填
    mma_scaling: Dict[str, Dict[str, float]] = {}
    for mma_key in ("mma_16x16x16_i8", "mma_16x16x16_f16", "mma_16x16x16_bf16"):
        grid_keys = [str(r["grid"]) for r in nodes[0]["bare_mma_multi_cu_scaling"][mma_key]]
        mma_scaling[mma_key] = {}
        for gk in grid_keys:
            vals = [
                float(r["achieved_tops"])
                for n in nodes
                for r in n["bare_mma_multi_cu_scaling"][mma_key]
                if str(r["grid"]) == gk
            ]
            mma_scaling[mma_key][gk] = round(float(median(vals)), 4)
    profile.compute.bare_mma_cu_scaling_tops = mma_scaling

    key_i8 = "mma_16x16x16_i8"
    observed_i8: List[float] = []
    for n in nodes:
        if "kernel_assembly" in n:
            compiled = [r for r in n["kernel_assembly"].values() if "mma_16x16x16i8" in r["isa_counts"]]
            if (
                len(compiled) != 1
                or not compiled[0]["matching_bytes"]
                or compiled[0]["isa_counts"]["mma_16x16x16i8"] != 4
            ):
                raise ValueError(f"{n.get('hostname', 'node')}: expected four INT8 MMA in the timed kernel")
        observed_i8.append(max(float(r["achieved_tops"]) for r in n["bare_mma_multi_cu_scaling"][key_i8]))

    unit_i8 = profile.compute.units["mma_i8"]
    prior_i8_burst = unit_i8.peak_rate_tops_burst
    new_i8_burst = float(median(observed_i8))
    record(
        "compute.units.mma_i8.peak_rate_tops_burst",
        new_i8_burst,
        "TOP/s",
        unit_i8,
        prior_i8_burst,
        observed_i8,
        "三节点原生 mma_16x16x16i8 四链独立发射跨 6 档网格最大吞吐中位数",
        "bare_mma_multi_cu_scaling/" + key_i8,
    )
    sustained_ratio = q.active_clock_mhz_sustained / max(1.0, q.active_clock_mhz_burst)
    unit_i8.peak_rate_tops_sustained = round(new_i8_burst * sustained_ratio, 2)

    # 3. 机内八卡 P2P 单向、同对双向与全卡环形并发聚合带宽校准
    for parameter, source_field, field_name in (
        ("p2p_uni_bw_gbs", "intra_node_p2p_unidirectional_gbs", "uni_bw_gbs"),
        ("p2p_bidir_bw_gbs", "intra_node_p2p_bidirectional_gbs", "bidir_sum_bw_gbs"),
    ):
        rates = [float(median(r[field_name] for r in n[source_field])) for n in nodes]
        record(
            "interconnect." + parameter,
            float(median(rates)),
            "GB/s",
            profile.interconnect,
            getattr(profile.interconnect, parameter),
            rates,
            "节点内全部直连卡对 4x64MiB 实测带宽中位数的多节点中位值",
            source_field,
        )

    ring_rates = [float(n["all_devices_ring_concurrent_agg_bw_gbs"]) for n in nodes if "all_devices_ring_concurrent_agg_bw_gbs" in n]
    if ring_rates:
        record(
            "interconnect.intra_node_8gpu_ring_agg_bw_gbs",
            float(median(ring_rates)),
            "GB/s",
            profile.interconnect,
            profile.interconnect.intra_node_8gpu_ring_agg_bw_gbs,
            ring_rates,
            "机内 8 卡同时执行 d->(d+1)%8 环形 4x64MiB P2P 搬运实测聚合带宽中位数",
            "all_devices_ring_concurrent_agg_bw_gbs",
        )

    # 4. Global L2 原子操作 12 档冲突桶数净吞吐曲线（扣除零轮空壳控制耗时）
    curves: List[Dict[int, float]] = []
    for n in nodes:
        curves.append(
            {
                int(r["buckets"]): float(r["ops"]) / (1000.0 * max(1e-6, float(r["median_us"]) - float(r.get("setup_control_us", 0.0))))
                for r in n["atomic_bucket_sweep_grid104x256"]["global_u32"]
            }
        )
    lut = {str(k): round(float(median(curve[k] for curve in curves)), 6) for k in curves[0]}
    profile.atomics.global_u32_add_bucket_gops_104x256 = lut
    record(
        "atomics.l2_16bank_resident_gops",
        lut["16"],
        "GOps/s",
        profile.atomics,
        profile.atomics.uncontended_atomic_gops_lut.get("add__u32__global"),
        [curve[16] for curve in curves],
        "扣除 0 轮控制基线后 B=16 桶全片 16 独立 L2 原子 Bank 饱和净吞吐中位数",
        "atomic_bucket_sweep_grid104x256/global_u32#B16",
        set_attr=False,
    )
    adopted["atomics.global_u32_add_bucket_gops_104x256"] = {
        "value": lut,
        "source_field": "atomic_bucket_sweep_grid104x256/global_u32",
        "method": "扣除各节点零轮控制耗时后的 12 档冲突桶净原子吞吐中位曲线",
    }

    # 5. 可选纯显存跨机 24 卡共享网卡 RoCE WRITE 微探针校准（零算子泄漏）
    resolved_roce: Optional[Path] = None
    if roce_probe_path is not None:
        resolved_roce = Path(roce_probe_path)
    else:
        default_roce = source.parent / "c550_roce_24gpu_microprobe.json"
        if default_roce.is_file():
            resolved_roce = default_roce

    if resolved_roce is not None and resolved_roce.is_file():
        roce_data = json.loads(resolved_roce.read_bytes())
        roce_lut: Dict[str, Any] = {}
        bw_8m_samples: List[float] = []
        for m in roce_data.get("measurements", []):
            b_rank = int(m["bytes_per_rank"])
            med_us = float(m["median_us"])
            bw_gbs = (b_rank / (med_us * 1e-6)) / 1e9
            roce_lut[str(b_rank)] = (round(med_us, 3), round(bw_gbs, 6))
            if b_rank == 8388608:
                bw_8m_samples = [
                    (b_rank / (float(s_us) * 1e-6)) / 1e9
                    for s_us in m.get("world_slowest_rank_samples_us", [med_us])
                ]
        if roce_lut:
            profile.interconnect.roce_24gpu_ring_lut = roce_lut
            if bw_8m_samples:
                med_8m = roce_lut["8388608"][1]
                res_8m = 100.0 * sum(abs(med_8m / s - 1.0) for s in bw_8m_samples) / len(bw_8m_samples)
                profile.fitted_records.append(
                    FittedParameterRecord(
                        param_name="interconnect.roce_24gpu_per_rank_8mib_gbs",
                        value=float(med_8m),
                        unit="GB/s",
                        tier="S1",
                        formula_desc="三节点 24 卡单节点 8 卡共享网卡纯 GPU MR RoCE WRITE_WITH_IMM 环写每 rank 实测带宽中位数",
                        source_probes=[f"{resolved_roce.name}#8388608B"],
                        fit_mape_pct=float(round(res_8m, 4)),
                    )
                )
            adopted["interconnect.roce_24gpu_ring_lut"] = {
                "value": roce_lut,
                "source_file": resolved_roce.name,
                "method": "纯显存 IBVerbs IBV_WR_RDMA_WRITE_WITH_IMM 24 卡跨机环最慢 rank 中位耗时与每卡有效带宽",
            }

    # 6. 可选独立单算子布局与 ATen 派发微探针校准 Python/Dispatcher 主机下发耗时（零业务算子耗时泄漏）
    framework_build = None
    default_layout = source.parent / "c550_layout_microprobe.json"
    if default_layout.is_file():
        layout_doc = json.loads(default_layout.read_bytes())
        framework_build = layout_doc.get("torch")
        by_len: Dict[int, List[float]] = {}
        for item in layout_doc.get("cases", []):
            k_len = int(item["length"])
            idle_ev = float(item["first_idle_event_us"])
            queued_ev = float(item["queued_event_median_us"])
            py_est = (idle_ev - queued_ev) + float(q.launch_overhead_graph_us) - float(q.launch_overhead_host_us)
            by_len.setdefault(k_len, []).append(py_est)
        if by_len:
            len_keys = sorted(by_len.keys())
            len_medians = [float(median(by_len[k])) for k in len_keys]
            py_disp_val = round(float(median(len_medians)), 6)
            meta_disp_val = round(py_disp_val / 6.0, 6)
            q.python_dispatch_per_launch_us = py_disp_val
            q.aten_metadata_call_us = meta_disp_val
            res_py = 100.0 * sum(abs(py_disp_val / v - 1.0) for v in len_medians if v > 0.0) / len(len_medians)
            profile.fitted_records.append(
                FittedParameterRecord(
                    param_name="quota.python_dispatch_per_launch_us",
                    value=py_disp_val,
                    unit="us",
                    tier="S2",
                    formula_desc="独立 aten::mul 微探针首轮空闲流 Event 与排队稳态 Event 差值加 CP 包间隙扣除裸驱动下发耗时的跨形状中位数",
                    source_probes=[f"{default_layout.name}#K{k}" for k in len_keys],
                    fit_mape_pct=float(round(res_py, 4)),
                )
            )
            adopted["quota.python_dispatch_per_launch_us"] = {
                "value": py_disp_val,
                "aten_metadata_call_us": meta_disp_val,
                "per_length_medians_us": len_medians,
                "source_file": default_layout.name,
                "method": "(e_idle - e_queued) + launch_overhead_graph_us - launch_overhead_host_us",
            }

    profile.supplement = {
        **({"framework_torch_build": framework_build} if framework_build else {}),
        "artifact": source.name,
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "nodes": hosts,
        "toolchains": [n.get("compiler", "") for n in nodes],
        "adopted": adopted,
    }
    dimension_probe = source.parent / "c550_launch_dimension_probe.json"
    if dimension_probe.is_file():
        profile.supplement["launch_dimension_microprobe"] = json.loads(dimension_probe.read_bytes())
    return profile
