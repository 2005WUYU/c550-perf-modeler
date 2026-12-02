"""Same-stream host/device DMA activity, conditional on allocation and submission path."""

from bisect import bisect_left


def host_activity_us(profile, direction, pageable, payload_bytes, *, graph=False):
    route = "graph_pinned" if graph else "pageable" if pageable else "pinned"
    if graph and pageable:
        return None
    data = (profile.supplement or {}).get("host_dma_activity", {}).get("observations", {})
    points = data.get(direction, {}).get(route, ())
    return interpolate_activity(points, payload_bytes)


def interpolate_activity(points, payload_bytes):
    if payload_bytes == 0:
        return 0.0
    if not points or payload_bytes > points[-1][0]:
        return None
    pos = bisect_left(points, payload_bytes, key=lambda p: p[0])
    size, duration = points[pos]
    if size == payload_bytes or pos == 0:
        return duration
    lo, left = points[pos - 1]
    return left + (duration - left) * (payload_bytes - lo) / (size - lo)


def direct_copy_activity_us(profile, primitive, size):
    """Interpolate measured direct same-stream D2D DMA activity and extrapolate smoothly by bandwidth."""
    if primitive != "d2d":
        return None
    points = (profile.supplement or {}).get("d2d_direct_activity", {}).get("points", ())
    if not points:
        return None
    if size <= 0:
        return 0.0
    measured = interpolate_activity(points, size)
    if measured is not None:
        return measured
    max_b, max_t = points[-1]
    bw_gbs = max(1.0, float(profile.movement.d2d_runtime_bw_gbs))
    return float(max_t) + (2.0 * float(size - max_b)) / (bw_gbs * 1000.0)


def graph_copy_activity_us(profile, primitive, size):
    if primitive == "d2d":
        points = (profile.supplement or {}).get("d2d_graph_activity", {}).get("points", ())
        return interpolate_activity(points, size)
    if primitive in ("h2d", "d2h"):
        return host_activity_us(profile, primitive, False, size, graph=True)
    return None
