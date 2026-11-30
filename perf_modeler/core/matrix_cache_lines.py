"""Address-derived cache-line footprints of affine matrix operand panels."""
import math
from collections import Counter
from functools import lru_cache


def _periodic_offsets(count, step, line):
    """Histogram of (index * step) modulo a line; cost is independent of the extent."""
    period = line // math.gcd(step, line)
    rounds, tail = divmod(count, period)
    return {i * step % line: rounds + (i < tail) for i in range(min(count, period))}


def _tiles(span, tile, stride, line, base=0):
    full, tail = divmod(span, tile)
    result = Counter({(tile, (base + off) % line): n
                      for off, n in _periodic_offsets(full, tile * stride, line).items()})
    if tail:
        result[tail, (base + full * tile * stride) % line] += 1
    return result


@lru_cache(maxsize=4096)
def _rectangle(rows, width_bytes, row_stride, offset, line):
    """Union of line addresses touched by parallel byte intervals at a regular stride."""
    if row_stride < width_bytes:
        return (offset + (rows - 1) * row_stride + width_bytes - 1) // line + 1
    phases = _periodic_offsets(rows, row_stride, line)
    touched = sum(count * (((offset + phase) % line + width_bytes + line - 1) // line)
                  for phase, count in phases.items())
    # Adjacent disjoint intervals can still occupy the same boundary cache line.
    shared = 0
    for phase, count in _periodic_offsets(rows - 1, row_stride, line).items():
        start = (offset + phase) % line
        if (start + width_bytes - 1) // line == (start + row_stride) // line:
            shared += count
    return touched - shared


@lru_cache(maxsize=4096)
def _two_dimensional(outer_extent, k_extent, outer_tile, k_tile, split, outer_stride, k_stride,
                     elem, line, base):
    outer = _tiles(outer_extent, outer_tile, outer_stride, line)
    retained, independent = Counter(), Counter()
    short, extra = divmod(k_extent, split)
    # Balanced contiguous split-K partitions. Neighboring CTA splits own separate buffers.
    begin = 0
    for span, copies in ((short + 1, extra), (short, split - extra)):
        if span:
            for rel, count in _periodic_offsets(copies, span * k_stride, line).items():
                pos = (begin * k_stride + rel) % line
                retained[span,pos] += count
                for group, repeat in _tiles(span, k_tile, k_stride, line, pos).items():
                    independent[group] += count * repeat
        begin += span * copies
    def scenario(k_groups):
        total = 0
        for (height, off_m), ctas in outer.items():
            for (depth, off_k), panels in k_groups.items():
                off = (base + off_m + off_k) % line
                if k_stride == elem:
                    size = _rectangle(height, depth * elem, outer_stride, off, line)
                else:
                    size = _rectangle(depth, height * elem, k_stride, off, line)
                total += ctas * panels * size
        return total
    return scenario(retained), scenario(independent)


def matrix_cache_lines(spec, stage, par_axes, red, strategy, profile):
    """Merge K panels within a CTA or refill them separately, always separating CTAs and operands."""
    line = profile.quota.cache_line_bytes
    m, n = par_axes[-2:]
    tiles = strategy.tile_dict()
    tmap = spec.tensor_map()
    known, unresolved = {}, []
    for access in stage.accesses:
        idx = access.indexed_axes
        if "read" not in access.access_mode or red.name not in idx or (m.name in idx) == (n.name in idx):
            continue
        tensor = tmap.get(access.tensor_name)
        if not tensor or not tensor.physical_strides:
            unresolved.append(access.tensor_name)
            continue
        elem = tensor.dtype.bytes_exact
        dims = idx[-len(tensor.shape):]
        strides = dict(zip(dims, tensor.physical_strides))
        shape = dict(zip(dims, tensor.shape))
        axis, other = (m, n) if m.name in idx else (n, m)
        so, sk = strides.get(axis.name, 0), strides.get(red.name, 0)
        if elem != int(elem) or min(so, sk) < 0 or 1 not in (so, sk):
            unresolved.append(access.tensor_name)
            continue
        elem = int(elem)
        batches = Counter({0: 1})
        for batch_axis in par_axes[:-2]:
            bs = strides.get(batch_axis.name, 0) if shape.get(batch_axis.name, 1) > 1 else 0
            count = batch_axis.extent if bs else math.ceil(batch_axis.extent / tiles.get(batch_axis.name, batch_axis.extent))
            phases = _periodic_offsets(count, bs * elem, line)
            new = Counter()
            for a, na in batches.items():
                for b, nb in phases.items():
                    new[(a + b) % line] += na * nb
            batches = new
        repeat_outer = math.ceil(other.extent / tiles.get(other.name, other.extent))
        alternatives = []
        alignment = math.gcd(line, tensor.alignment_bytes)
        for base in range(0, line, alignment):
            retained = independent = 0
            for batch_base, count in batches.items():
                a,b = _two_dimensional(axis.extent, red.extent, tiles.get(axis.name,axis.extent),
                                       tiles.get(red.name,red.extent), strategy.split_k,
                                       so * elem, sk * elem, elem, line, (base + batch_base) % line)
                retained += a * count * repeat_outer
                independent += b * count * repeat_outer
            alternatives.append((retained, independent))
        known[tensor.name] = dict(outer_stride_bytes=so * elem, k_stride_bytes=sk * elem,
                                  base_alignment_bytes=tensor.alignment_bytes,
                                  adjacent_k_retained_lines=[min(a for a,b in alternatives),max(a for a,b in alternatives)],
                                  independent_k_panel_lines=[min(b for a,b in alternatives),max(b for a,b in alternatives)])
        if sk == 1 and so >= red.extent:
            # Keep tile shapes, K tails and the number of issued panels fixed.
            # Only remove the row-start phase that makes a vector span two lines.
            aligned_pitch = math.ceil(so * elem / line) * line
            _, aligned = _two_dimensional(axis.extent, red.extent, tiles.get(axis.name, axis.extent),
                                          tiles.get(red.name, red.extent), strategy.split_k,
                                          aligned_pitch, elem, elem, line, 0)
            reference = aligned * sum(batches.values()) * repeat_outer
            known[tensor.name]["row_aligned_panel_lines"] = reference
            known[tensor.name]["extra_row_phase_lines"] = [
                max(0, n - reference) for n in known[tensor.name]["independent_k_panel_lines"]]
    bandwidth = profile.memory.l2_hot_read_bw_gbs
    result = dict(line_bytes=line, operands=known, unresolved_operands=unresolved, l2_hot_read_bw_gbs=bandwidth,
                  scope="Per operand, matrix and CTA. Aligned-row intervals; no cross-CTA cache ownership. "
                        "Conditional full-line L2 services; sector transfers and cache-hit levels are unresolved.")
    for scenario in ("adjacent_k_retained", "independent_k_panel"):
        counts = [sum(op[scenario + "_lines"][i] for op in known.values()) for i in range(2)]
        result[scenario] = dict(line_touches_range=counts, whole_chip_l2_full_line_service_us=[
            value * line / (bandwidth * 1000) for value in counts])
    return result
