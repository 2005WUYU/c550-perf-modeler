"""Model the PCIe payload and DMA activity separately from a synchronous Python return."""


def pinned_d2h_activity_us(profile, size):
    return profile.transient_activity_us("pinned_d2h", {"payload_bytes": size}, "device_to_pinned_host")


def scalar_transfer(profile, read):
    size = read["payload_bytes"]
    bandwidth = profile.movement.pcie_d2h_numa0_bw_gbs
    measured = pinned_d2h_activity_us(profile, size)
    return {
        **read,
        "source": "device",
        "destination": "pinned_host",
        "payload_bandwidth_gbs": bandwidth,
        "payload_lower_bound_us": size / (bandwidth * 1000) if bandwidth > 0 else None,
        "device_activity_us": measured,
        "requires_host_synchronization": True,
        "host_wait_us": None,
    }


def scalar_report(profile, spec, result):
    transfers = [scalar_transfer(profile, r) for r in spec.tags["host_scalar_reads"]]
    isolated = len(result["primitive_contracts"]) == len(transfers) == 1
    duration = transfers[0]["device_activity_us"] if isolated else None
    return {
        **result,
        "prediction_status": (
            "priced_scalar_transfer" if duration is not None else "conditional_scalar_transfer"
        ),
        "host_scalar_reads": transfers,
        "device_body_us": duration,
        "optimal_us": duration,
        "predicted_us": duration,
        "timing_scope": "设备到锁页主机内存的 DMA 活动，单位 µs。Python 返回耗时还依赖当前流和主机调度。",
        "reference_us": None,
        "body_scope": (
            "单次设备至锁页主存 DMA 活动，Python 返回还取决于前置操作和主机等待"
            if isolated
            else "逐次标量回读的传输边界，含前置或多次操作的整段耗时尚未定价"
        ),
        "candidate_graphs": {},
        "selected": (
            {"dag": "pinned_d2h", "strategy": {"transfer": "device_to_pinned_host"}, "stages": []}
            if isolated
            else None
        ),
    }
