"""Triton realization of a grouped, single-split BF16 projection tile."""
import triton
import triton.language as tl


@triton.jit
def panel_gemm(x, weight, out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
               TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr, GROUP: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
               bias=None, BIAS_RELU: tl.constexpr=False, RELU: tl.constexpr=False):
    pid = tl.program_id(0)
    nm, nn = tl.cdiv(M, TM), tl.cdiv(N, TN)
    group_id = pid // (GROUP * nn)
    first = GROUP * group_id
    group_rows = tl.minimum(nm - first, GROUP)
    within = pid % (GROUP * nn)
    pm, pn = first + within % group_rows, within // group_rows
    i, j, h = tl.arange(0, BM), tl.arange(0, BN), tl.arange(0, BK)
    rows, cols = pm * TM + i, pn * TN + j
    acc = tl.full((BM, BN), 0, tl.float32)
    for kt in range(tl.cdiv(K, TK)):
        k = kt * TK + h
        a = tl.load(x + rows[:, None] * K + k[None, :],
                    (rows[:, None] < M) & (i[:, None] < TM) & (k[None, :] < K) & (h[None, :] < TK), 0.)
        b = tl.load(weight + cols[:, None] * K + k[None, :],
                    (cols[:, None] < N) & (j[:, None] < TN) & (k[None, :] < K) & (h[None, :] < TK), 0.)
        acc += tl.dot(a, tl.trans(b))
    if BIAS_RELU:
        bias_values = tl.load(bias + cols, (cols < N) & (j < TN), 0.).to(tl.float32)
        linear_result = (acc + bias_values[None, :]).to(tl.bfloat16)
        acc = tl.maximum(linear_result.to(tl.float32), 0.0)
    elif RELU:
        acc = tl.maximum(acc.to(tl.bfloat16).to(tl.float32), 0.0)
    tl.store(out + rows[:, None] * N + cols[None, :], acc,
             (rows[:, None] < M) & (i[:, None] < TM) & (cols[None, :] < N) & (j[None, :] < TN))


def make_launch(x, weight, out, strategy, wave_size, bias_relu=None, relu=False):
    m, k = x.shape
    n = weight.shape[0]
    tm, tn, tk = (size for axis, size in strategy["tile_sizes"] if axis.startswith(("M", "N", "K")))
    grid = (triton.cdiv(m, tm) * triton.cdiv(n, tn),)
    if strategy["split_k"] != 1:
        raise ValueError("panel_gemm implements one accumulator over K")
    widths = [max(16, triton.next_power_of_2(t)) for t in (tm, tn, tk)]
    def launch():
        return panel_gemm[grid](
            x, weight, out, m, n, k, tm, tn, tk, strategy["group_m"], *widths,
            bias=bias_relu, BIAS_RELU=bias_relu is not None, RELU=relu,
            num_warps=strategy["block_threads"] // wave_size, num_stages=strategy["pipeline_stages"])
    return launch
