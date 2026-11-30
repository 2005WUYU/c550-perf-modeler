"""Complete activity of a predicated indexed vector copy, measured on primitive wave programs."""
from bisect import bisect_left


def bracket(points, x):
    i = bisect_left(points, x)
    if i == 0:
        return 0, 0, 0.
    if i == len(points):
        return i-1, i-1, 0.
    if points[i] == x:
        return i, i, 0.
    return i-1, i, (x-points[i-1]) / (points[i]-points[i-1])


def primitive_activity(table, threads, lane_bytes, streams, blocks, groups_per_cta):
    rows = table.get("us", {}).get(f"{threads}/{lane_bytes}/{streams}")
    if rows is None:
        return None
    a, b, x = bracket(table["blocks"], blocks)
    c, d, y = bracket(table["groups_per_cta"], groups_per_cta)
    lo = (1-y)*rows[a][c] + y*rows[a][d]
    hi = (1-y)*rows[b][c] + y*rows[b][d]
    return (1-x)*lo + x*hi
