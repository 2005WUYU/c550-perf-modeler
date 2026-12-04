"""Detect small-M K-contiguous matrix contractions eligible for register-SIMT wave execution."""

from ..schemas.kernel_schema import AlgorithmicDAG, AxisSpec, StageNode, StageOpCounts, TensorAccessSpec
from ..schemas.types import AxisRole, MovementEngine, ReductionPolicy, StageKind, SwizzleMode, WaitPolicy, WaveRoleMode


def build_simt_contraction_candidate(ops, outputs, contracts, eager_dag):
    """Build a single-stage register-SIMT contraction DAG when geometry and layout permit coalesced K vectors."""
    if (eager_dag is None or len(ops) != 1 or ops[0].op_type != "matmul"
            or len(ops[0].inputs) != 2 or len(outputs) != 1):
        return None, None

    op = ops[0]
    a_val, b_val = op.inputs
    out_val = op.outputs[0]
    if len(a_val.shape) != 2 or len(b_val.shape) != 2 or len(out_val.shape) != 2:
        return None, None

    m_dim, k_dim = int(a_val.shape[0]), int(a_val.shape[1])
    k2_dim, n_dim = int(b_val.shape[0]), int(b_val.shape[1])
    if k_dim != k2_dim or not (1 <= m_dim <= 8) or n_dim < 16 or k_dim < 64:
        return None, None

    if not (a_val.dtype.is_floating and b_val.dtype == a_val.dtype and a_val.dtype.bytes_exact <= 2.0):
        return None, None
    vec_elems = 16 // max(1, int(round(a_val.dtype.bytes_exact)))
    if k_dim % vec_elems != 0:
        return None, None

    # Require unit stride along the reduction axis K in both operands and contiguous N in output.
    if a_val.strides[-1] != 1 or b_val.strides[-2] != 1 or out_val.strides[-1] != 1:
        return None, None

    a_name = a_val.root_name
    b_name = b_val.root_name
    out_name = outputs[0].root_name
    if a_name not in contracts or b_name not in contracts or out_name not in contracts:
        return None, None
    if out_val.root_name != out_name:
        return None, None

    par_axes = [ax for ax in eager_dag.axes if ax.role != AxisRole.REDUCTION]
    red_axes = [ax for ax in eager_dag.axes if ax.role == AxisRole.REDUCTION]
    if len(par_axes) != 2 or len(red_axes) != 1:
        return None, None
    m_ax, n_ax = par_axes
    k_ax = red_axes[0]
    if m_ax.extent != m_dim or n_ax.extent != n_dim or k_ax.extent != k_dim:
        return None, None

    n_tiles = tuple(t for t in (4, 8, 16) if t <= n_dim)
    if not n_tiles:
        return None, None

    accesses = [
        TensorAccessSpec(a_name, "read", (m_ax.name, k_ax.name), elements_per_point=1),
        TensorAccessSpec(b_name, "read", (n_ax.name, k_ax.name), elements_per_point=1),
        TensorAccessSpec(out_name, "write", (m_ax.name, n_ax.name), elements_per_point=1),
    ]
    stage = StageNode(
        stage_id="simt_contraction_stage",
        name="寄存器直算 SIMT 归约收缩",
        kind=StageKind.REDUCTION_LOOP,
        active_axes=(m_ax.name, n_ax.name, k_ax.name),
        op_counts=StageOpCounts(
            per_iter_ops={"vfma_f32": 2.0, "ialu_u32": 1.0},
        ),
        accesses=accesses,
        reduction_axes=(k_ax.name,),
        primitive_ids=(op.op_id,),
    )
    axes = [
        AxisSpec(m_ax.name, m_dim, AxisRole.PARALLEL, (m_dim,)),
        AxisSpec(n_ax.name, n_dim, AxisRole.PARALLEL, n_tiles),
        AxisSpec(k_ax.name, k_dim, AxisRole.REDUCTION, (k_dim,), grid_parallel=False),
    ]
    dag = AlgorithmicDAG(
        dag_id="register_simt_contraction",
        name="寄存器常驻向量化 SIMT 收缩核",
        description="绕过共享内存分块搬运，直接将 A 提升至寄存器并按子波束向量归约 B 列",
        axes=axes,
        stages=[stage],
        edges=[],
        block_threads_candidates=(128, 256, 512),
        group_m_candidates=(1,),
        pipeline_stages_candidates=(1,),
        wave_role_candidates=(WaveRoleMode.SAME_WAVE,),
        wait_policy_candidates=(WaitPolicy.IMMEDIATE,),
        movement_candidates=(MovementEngine.LSU_SCALAR_VEC,),
        vector_width_bytes_candidates=(16,),
        swizzle_candidates=(SwizzleMode.NONE,),
        reduction_candidates=(ReductionPolicy.WAVE_SHUFFLE,),
        split_k_candidates=(1,),
        is_framework_baseline=False,
    )
    meta = {
        "m": m_dim,
        "n": n_dim,
        "k": k_dim,
        "elem_bytes": float(a_val.dtype.bytes_exact),
        "out_elem_bytes": float(out_val.dtype.bytes_exact),
        "n_axis": n_ax.name,
    }
    return meta, dag
