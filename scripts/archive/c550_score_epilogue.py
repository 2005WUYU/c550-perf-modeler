"""Keep the QK algorithm fixed and move its strict BF16 score epilogue across one launch boundary."""
import argparse
import gzip
import json
from pathlib import Path
import tarfile

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from c550_mla_capture import head_dimensions
from c550_source_candidates import trace_pair
from c550_score_stages import archive_compiler
from operator_mla_kernels import normalize_score_rows
from operator_pmu_control import sample_pmu


@triton.jit
def qk_score(q, k, mask, out, M: tl.constexpr, N: tl.constexpr, D: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, G: tl.constexpr,
             SCALE: tl.constexpr, EPILOGUE: tl.constexpr):
    pid, bh = tl.program_id(0), tl.program_id(1)
    grid_m, grid_n = tl.cdiv(M, BM), tl.cdiv(N, BN)
    first = (pid // (G * grid_n)) * G
    group = tl.minimum(grid_m - first, G)
    within = pid % (G * grid_n)
    m = (first + within % group) * BM + tl.arange(0, BM)
    n = (within // group) * BN + tl.arange(0, BN)
    depth = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for i in range(tl.cdiv(D, BK)):
        d = i * BK + depth
        a = tl.load(q + bh*M*D + m[:, None]*D + d[None,:], (m[:,None]<M) & (d[None,:]<D), 0.)
        b = tl.load(k + bh*N*D + n[:, None]*D + d[None,:], (n[:,None]<N) & (d[None,:]<D), 0.)
        acc += tl.dot(a, tl.trans(b))
    valid = (m[:, None] < M) & (n[None,:] < N)
    offset = m[:, None]*N + n[None,:]
    value = acc.to(tl.bfloat16)
    if EPILOGUE:
        scaled = (value.to(tl.float32) * SCALE).to(tl.bfloat16).to(tl.float32)
        capped = (scaled / 50.0).to(tl.bfloat16).to(tl.float32)
        activated = libdevice.tanh(capped).to(tl.bfloat16).to(tl.float32)
        bias = tl.load(mask + offset, valid, 0.).to(tl.float32)
        value = ((activated * 50.0).to(tl.bfloat16).to(tl.float32) + bias).to(tl.bfloat16)
    tl.store(out + bh*M*N + offset, value, valid)


@torch.inference_mode()
def capture(manifest, plan_path, out, compiler_path):
    case = json.loads(manifest.read_text())['cases'][0]
    estimate = json.loads(plan_path.read_text())['cases'][0]['report']['selected']
    plan = estimate['strategy']
    source = case['code']
    heads, nope, rope, _ = head_dimensions(source)
    b, m = case['inputs']['x']['shape'][:2]
    n = case['inputs']['attn_mask']['shape'][-1]
    d = nope + rope
    tiles = dict(plan['tile_sizes'])
    bm, bn, bk = tiles[f'M0_{m}'], tiles[f'N1_{n}'], tiles[f'K2_{d}']
    torch.manual_seed(98622)
    def tensor(shape):
        return torch.randn(shape, device='cuda').bfloat16()
    q, k, bias = tensor((b, heads, m, d)), tensor((b, heads, n, d)), tensor((1, 1, m, n))
    reference_dot = q @ k.transpose(-1, -2)
    raw, logits = torch.empty_like(reference_dot), torch.empty_like(reference_dot)
    scale = d**-0.5
    def eager(x):
        return 50.0 * torch.tanh((x * scale) / 50.0) + bias
    def gemm(dst, fuse):
        return qk_score[(triton.cdiv(m,bm)*triton.cdiv(n,bn), b*heads)](
            q, k, bias, dst, m, n, d, bm, bn, bk, plan['group_m'], scale, fuse,
            num_warps=plan['block_threads']//64, num_stages=plan['pipeline_stages'],
            enable_fp_fusion=False)
    def score():
        return normalize_score_rows[(b*heads*m,)](raw, bias, raw, logits, n, m, scale,
            False, True, triton.next_power_of_2(n), enable_fp_fusion=False)
    def split():
        gemm(raw, False)
        score()
    operations = {'qk': lambda: gemm(raw, False), 'score': score, 'fused': lambda: gemm(logits, True),
                  'split': split}
    compiler = {}
    with tarfile.open(compiler_path, 'w:gz') as archive:
        for mode in ('qk', 'fused', 'score'):
            compiler[mode] = archive_compiler(operations[mode](), archive, mode)
    split()
    separate = logits.clone()
    gemm(logits, True)
    def check(a, target):
        return {'unequal':int((a != target).sum().item()), 'max_abs':float((a.float()-target.float()).abs().max())}
    checks = {'qk_vs_library':check(raw,reference_dot), 'split_vs_fused':check(logits,separate),
              'fused_vs_eager_own_qk':check(logits,eager(raw)),
              'split_vs_eager_own_qk':check(separate,eager(raw)), 'fused_vs_full_eager':check(logits,eager(reference_dot))}
    marks, events = trace_pair(operations, 7)
    flush = torch.empty(32*1024**2,device='cuda',dtype=torch.uint8)
    def cold():
        flush.fill_(1)
        torch.cuda.synchronize()
    metrics = ('global_load_requests','global_store_requests','inst_executed','dram_read_transactions','l2_read_transactions')
    counts = {mode:sample_pmu(torch,operations[mode],cold,3,metrics) for mode in ('qk','fused','score')}
    data = {'uuid':str(torch.cuda.get_device_properties(0).uuid),'shapes':[list(x.shape) for x in (q,k,bias)],
            'config':{'tiles':[bm,bn,bk], 'group_m':plan['group_m'], 'block_threads':plan['block_threads'],
                      'stages':plan['pipeline_stages'], 'scope':'Triton backend selects instruction-level movement/scheduling'},
            'checks':checks, 'compiler':compiler,'counts':counts,'markers':marks,'trace_events':events}
    with gzip.open(out,'wt') as stream:
        json.dump(data,stream,separators=(',',':'))
    print(checks,flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','plan','out','compiler'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    capture(a.manifest,a.plan,a.out,a.compiler)
