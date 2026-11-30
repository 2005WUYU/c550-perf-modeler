"""Pre-search numerical evidence for a BF16 dot, using the declared reference and domain."""

from dataclasses import replace
from fractions import Fraction
from math import prod

from ..schemas.types import DType, MovementEngine, ReductionPolicy, StageKind
from ..schemas.kernel_schema import StageOpCounts


class NoCertifiedStrategy(ValueError):
    def __init__(self, reasons, candidates):
        self.reasons = reasons
        self.candidates = candidates
        super().__init__("No precision-certified candidate: " + ", ".join(reasons))


FMA_DAG = "sequential_fma32_bf16"


def plain_bf16_dot(spec, dag):
    if len(dag.stages) != 1:
        return None
    stage = dag.stages[0]
    tensors = spec.tensor_map()
    reads = [
        tensors[a.tensor_name]
        for a in stage.accesses
        if a.access_mode == "read" and a.tensor_name in tensors
    ]
    writes = [
        tensors[a.tensor_name]
        for a in stage.accesses
        if a.access_mode == "write" and a.tensor_name in tensors
    ]
    if len(reads) != 2 or len(writes) != 1 or any(t.dtype != DType.BF16 for t in reads + writes):
        return None
    if stage.op_counts.per_iter_ops != {"mma_auto": 2.0} and dag.dag_id != FMA_DAG:
        return None
    if len(stage.reduction_axes or ()) != 1 or dag.edges:
        return None
    return dag.axis_map()[stage.reduction_axes[0]].extent


def fma_dag(spec, profile=None):
    """Expose shared-panel FMA32 for row-major [M,K] and [N,K] operands."""
    if len(spec.candidate_dags) != 1:
        return None
    dag = spec.candidate_dags[0]
    if dag.dag_id == FMA_DAG or not plain_bf16_dot(spec, dag):
        return None
    stage = dag.stages[0]
    operands = [a for a in stage.accesses if a.access_mode == "read"]
    dst = next(a for a in stage.accesses if a.access_mode == "write")
    if len(dst.indexed_axes) != 2 or len(dag.axes) != 3:
        return None
    m, n = dst.indexed_axes
    (k,) = stage.reduction_axes
    tmap = spec.tensor_map()

    def dense_order(access):
        t = tmap[access.tensor_name]
        strides = t.physical_strides or tuple(prod(t.shape[i + 1 :]) for i in range(len(t.shape)))
        return {axis: stride for axis, stride in zip(access.indexed_axes, strides)}

    order = [dense_order(a) for a in operands]
    depth = dag.axis_map()[k].extent
    if order != [{m: depth, k: 1}, {k: 1, n: depth}] or dense_order(dst) != {
        m: dag.axis_map()[n].extent,
        n: 1,
    }:
        return None
    table = (profile.supplement or {}).get("shared_dot_panels", {}) if profile else {}
    shapes = [tuple(row["tile"]) for row in table.get("layouts", ())] or [(16,16,32)]
    tiles = {axis: tuple(sorted({shape[i] for shape in shapes})) for i, axis in enumerate((m,n,k))}
    axes = [replace(a, tile_candidates=tiles[a.name]) for a in dag.axes]
    stage = replace(
        stage,
        kind=StageKind.SIMT_LOOP,
        op_counts=StageOpCounts(
            per_iter_ops={"vfma_f32": 2.0},
            serial_dep_unit="vfma_f32",
            serial_dep_steps_per_iter=1,
            logical_flops_per_iter=2.0,
        ),
    )
    return replace(
        dag,
        dag_id=FMA_DAG,
        name="BF16 点积逐项 FP32 FMA",
        axes=axes,
        stages=[stage],
        block_threads_candidates=tuple(sorted({rows*cols for rows,cols,_ in shapes})),
        pipeline_stages_candidates=(1,),
        vector_width_bytes_candidates=(2,),
        movement_candidates=(MovementEngine.LSU_SCALAR_VEC,),
        split_k_candidates=(1,),
        reduction_candidates=((ReductionPolicy.LANE_SERIAL_FMA, ReductionPolicy.LANE_PAIRED_FMA)
                              if table.get("paired_layouts") else (ReductionPolicy.LANE_SERIAL_FMA,)),
        mul_dtype_candidates=(DType.BF16,),
        acc_dtype_candidates=(DType.FP32,),
        is_framework_baseline=False,
    )


def scalar_error_envelope(k, domain, chains=1):
    """Return an absolute and a mixed absolute/relative bound against the rounded reference."""
    maxima = domain.get("operand_abs_max")
    if maxima is None:
        return None
    a, b = (Fraction(str(x)) for x in maxima)
    total = k * a * b
    if not total:
        return 0, 0, 0
    exponents = domain.get("operand_quantum_log2")
    largest_bf16 = (2 - Fraction(1, 128)) * 2**127
    if total >= largest_bf16:
        return None
    tiny = Fraction(2) ** -126
    if exponents is not None:
        ea, eb = exponents
        grid = Fraction(2) ** (ea + eb)
        if min(ea, eb) < -126 or grid < tiny:
            return None
        if total / grid <= 2**24:
            return 0, 0, 0  # Every subset sum is exactly representable.
    depth = k if chains == 1 else (k+1)//2 + 1
    if depth >= 2**24 or k >= 2**53:
        return None
    fma_error = Fraction(depth, 2**24 - depth) * total
    # With no declared lattice, a BF16 input or an FP32 intermediate can be
    # flushed. Per FMA the absolute disturbance is at most tau*(a+b+2):
    # lose either input product, the prior carry, or a tiny rounded result.
    if exponents is None:
        flushes = k * (a + b + 2) + (3 if chains == 2 else 0)
        fma_error += Fraction(2**24, 2**24 - depth) * flushes * tiny
    ref_error = Fraction(k, 2**53 - k) * total
    if total + max(fma_error, ref_error) >= largest_bf16:
        return None
    # Before BF16 conversion, |s-r| <= E. Both conversions have normal relative error <= u.
    # |RN(s)-RN(r)| <= (1+u) E + [2u/(1-u)] |RN(r)|.
    u = Fraction(1, 256)
    error = fma_error + ref_error
    final_underflow = 2 * tiny / (1-u) if exponents is None else 0
    absolute = error + u * (2 * total + error) + final_underflow
    return absolute, (1 + u) * error + final_underflow, 2 * u / (1 - u)


def scalar_fma_bound(k, domain):
    bounds = scalar_error_envelope(k, domain)
    return bounds[0] if bounds is not None else None


def admission(spec, dag, strategy, profile):
    request = spec.tags.get("dot_roundoff", {})
    tolerances = spec.tags.get("validation_tolerances", {})
    if (
        dag.dag_id == "routed_fma32_wave_tree"
        and spec.tags.get("routed_experts", {}).get("kind") == "projection"
    ):
        from .routed_fma import exact_lattice

        proof = exact_lattice(spec.tags["routed_experts"], request)
        if proof is not None:
            return {
                "status": "certified",
                **proof,
                "reason": "Every wave partial sum and the optional routed scale are representable exactly.",
            }
    k = plain_bf16_dot(spec, dag)
    if k is None:
        return {
            "status": "unknown",
            "reason": "no instruction error propagation for this computation graph",
        }
    if not request:
        return {
            "status": "unknown",
            "reason": "captured tolerances omit the reference or input value domain",
        }
    atol, rtol = (Fraction(str(tolerances.get(name, 0))) for name in ("atol", "rtol"))
    unrestricted = "operand_abs_max" not in request and "operand_quantum_log2" not in request
    if dag.dag_id == FMA_DAG:
        paired = strategy.reduction_policy == ReductionPolicy.LANE_PAIRED_FMA
        positions = [0,2,4] if paired else [0,1,2]
        if unrestricted and k > positions[-1] and atol + rtol < 1:
            return {
                "status": "counterexample",
                "reference": 1,
                "observed": 0,
                "k_positions": positions,
                "reason": "RN FP32 additions of 2^30, 1 and -2^30 in one carry return zero",
            }
        bounds = scalar_error_envelope(k, request, 2 if paired else 1)
        if bounds is not None and (bounds[0] <= atol or (bounds[1] <= atol and bounds[2] <= rtol)):
            return {
                "status": "certified",
                "upper_abs_error": float(bounds[0]),
                "upper_abs_component": float(bounds[1]),
                "upper_relative_component": float(bounds[2]),
                "implementation": "paired_fma32" if paired else "simt_normal",
                "reason": "RN FP32 error along the longest carry path, bounded BF16 operands and final BF16 rounding",
            }
    # Only a witnessed physical instruction recurrence can disprove a universal contract.
    # Placement inside one partition is essential. Different partitioning/compensation needs its own witness.
    record = (profile.supplement or {}).get("matrix_roundoff", {})
    unit = profile.compute.units.get("mma_bf16")
    method = strategy.matrix_accumulation
    observed = record.get("methods", {}).get(method)
    if method == "cta_split_k":
        (k_axis,) = dag.stages[0].reduction_axes
        geometry = {
            "panel_k": strategy.tile_dict().get(k_axis),
            "groups": strategy.cta_k_groups,
            "segment_panels": strategy.cta_k_segment_panels,
        }
        if geometry != record.get("split_geometry"):
            observed = None
    if (
        observed is not None
        and unrestricted
        and dag.dag_id != FMA_DAG
        and strategy.split_k == 1
        and strategy.acc_dtype == DType.FP32
        and strategy.mul_dtype == DType.BF16
        and unit
        and unit.mma_tile_mnk
        and unit.mma_tile_mnk[-1] == record["atom_k"]
        and k >= record["min_k"]
        and abs(record["reference"] - observed) > atol + rtol * abs(record["reference"])
    ):
        return {
            "status": "counterexample",
            "source": record["source"],
            "reference": record["reference"],
            "observed": observed,
            "arithmetic": method,
            "k_positions": record["positions"],
            "reason": "the declared domain includes a measured cancellation witness for this instruction order",
        }
    return {"status": "unknown", "reason": "available bounds do not establish this tolerance"}


def search_evidence(spec, dags, candidates, profile):
    """Summarize arithmetic schedules once. Geometries sharing one proof retain separate timing scores."""
    evidence = {}
    for point in candidates:
        dag = dags[point.dag_id]
        k_tile = None
        if point.matrix_accumulation == "cta_split_k" and len(dag.stages) == 1:
            axes = dag.stages[0].reduction_axes or ()
            if len(axes) == 1:
                k_tile = point.tile_dict().get(axes[0])
        arithmetic = {FMA_DAG: "sequential_fma32", "routed_fma32_wave_tree": "fma32_wave_tree"}.get(
            point.dag_id, point.matrix_accumulation
        )
        if point.dag_id == FMA_DAG and point.reduction_policy == ReductionPolicy.LANE_PAIRED_FMA:
            arithmetic = "paired_fma32"
        key = (
            point.dag_id,
            arithmetic,
            point.mul_dtype,
            point.acc_dtype,
            point.split_k,
            point.cta_k_groups,
            point.cta_k_segment_panels,
            k_tile,
        )
        if key not in evidence:
            evidence[key] = dict(
                admission(spec, dag, point, profile),
                dag=point.dag_id,
                accumulation=arithmetic,
                mul_dtype=point.mul_dtype,
                acc_dtype=point.acc_dtype,
                grid_split_k=point.split_k,
                cta_k_groups=point.cta_k_groups,
                segment_panels=point.cta_k_segment_panels,
                k_tile=k_tile,
                geometry_candidates=0,
            )
        evidence[key]["geometry_candidates"] += 1
    return list(evidence.values())


def default_dot_request(spec, tolerances):
    if (
        tolerances
        and spec.candidate_dags
        and all(plain_bf16_dot(spec, dag) is not None for dag in spec.candidate_dags)
    ):
        # The mathematical dot rounded to the output dtype is the reference of a bare contraction.
        # With shapes only, no restriction on the finite input values may be presumed.
        return {
            "reference": "exact_dot_to_bf16",
            "mode": "guaranteed",
            "reference_source": "bare BF16 contraction",
        }
    return None


def bind_precision(spec, precision, tolerances, profile=None):
    if tolerances:
        spec.tags["validation_tolerances"] = tolerances
    r = (precision or {}).get("dot_roundoff") or default_dot_request(spec, tolerances)
    if r is None:
        return
    if r.get("reference") not in {"exact_dot_to_bf16", "fp64_dot_to_bf16"}:
        raise ValueError(
            "dot_roundoff.reference must identify the mathematical or FP64 dot rounded to BF16"
        )
    if not tolerances:
        raise ValueError("dot_roundoff requires atol or rtol")
    if r.get("mode", "guaranteed") not in {"guaranteed", "diagnostic"}:
        raise ValueError("unknown dot_roundoff.mode")
    for key in ("operand_abs_max", "operand_quantum_log2"):
        if key in r:
            a = r[key]
            if (
                len(a) != 2
                or (key == "operand_abs_max" and any(Fraction(str(x)) < 0 for x in a))
                or (key == "operand_quantum_log2" and any(type(x) is not int for x in a))
            ):
                raise ValueError(f"invalid {key} for a two-operand dot")
    spec.tags["dot_roundoff"] = dict(r)
    extra = fma_dag(spec, profile)
    if extra is not None:
        spec.candidate_dags.append(extra)
