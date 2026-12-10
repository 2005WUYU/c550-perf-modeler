"""Profile separately launched QK, strict score transforms, and softmax on aligned BF16 tensors."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from c550_mla_capture import head_dimensions
from c550_source_candidates import trace_pair
from operator_mla_kernels import normalize_score_rows
from operator_pmu_control import sample_pmu


@triton.jit
def score_blocks(x, mask, y, total: tl.constexpr, mask_size: tl.constexpr,
                 scale: tl.constexpr, block: tl.constexpr, use_tanh: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    value = tl.load(x + i, i < total, 0).to(tl.float32)
    bias = tl.load(mask + i % mask_size, i < total, 0).to(tl.float32)
    scaled = (value * scale).to(tl.bfloat16).to(tl.float32)
    capped = (scaled / 50.0).to(tl.bfloat16).to(tl.float32)
    if use_tanh:
        capped = libdevice.tanh(capped).to(tl.bfloat16).to(tl.float32)
    restored = (50.0 * capped).to(tl.bfloat16).to(tl.float32)
    tl.store(y + i, (restored + bias).to(tl.bfloat16), i < total)


def archive_compiler(compiled, archive, key):
    summary = {}
    for ext in compiled.asm.keys():
        if ext.lower() == 'sass':
            continue
        value = compiled.asm[ext]
        if not isinstance(value, (str, bytes, bytearray)):
            continue
        data = value.encode() if isinstance(value, str) else bytes(value)
        name = f'{key}/{compiled.name}.{ext}'
        header = tarfile.TarInfo(name)
        header.size = len(data)
        archive.addfile(header, io.BytesIO(data))
        summary[ext] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
    return summary


@torch.inference_mode()
def capture(manifest, output, artifacts):
    case = json.loads(manifest.read_text())['cases'][0]
    heads, nope, rope, _ = head_dimensions(case['code'])
    batch, queries = case['inputs']['x']['shape'][:2]
    keys = case['inputs']['attn_mask']['shape'][-1]
    width = nope + rope
    torch.manual_seed(98622)

    def tensor(shape):
        return torch.randn(shape, device='cuda').bfloat16()

    q = tensor((batch, heads, queries, width))
    k = tensor((batch, heads, keys, width))
    kt = k.transpose(-1, -2)
    mask = tensor((1, 1, queries, keys))
    scale = width**-0.5
    def qk():
        return q @ kt

    dots = qk()
    def eager_logits(x):
        return (50.0 * torch.tanh((x * scale) / 50.0)) + mask

    reference = eager_logits(dots)
    scratch = torch.empty_like(dots)
    def row(x, dst):
        return normalize_score_rows[(x.numel() // keys,)](
            x, mask, x, dst, keys, queries, scale, False, True,
            triton.next_power_of_2(keys), enable_fp_fusion=False)

    def flat(x, dst, block, use_tanh):
        return score_blocks[(triton.cdiv(x.numel(), block),)](
            x, mask, dst, x.numel(), mask.numel(), scale, block, use_tanh,
            num_warps=4, enable_fp_fusion=False)

    def pipeline():
        raw = qk()
        row(raw, scratch)
        return scratch.softmax(-1)

    launches = {'strict_row': lambda: row(dots, scratch),
                'strict_256': lambda: flat(dots, scratch, 256, True),
                'strict_1024': lambda: flat(dots, scratch, 1024, True),
                'without_tanh_1024': lambda: flat(dots, scratch, 1024, False)}
    checks = {}
    compiler = {}
    with tarfile.open(artifacts, 'w:gz') as archive:
        for name, launch in launches.items():
            compiled = launch()
            compiler[name] = archive_compiler(compiled, archive, name)
            target = reference if name != 'without_tanh_1024' else 50.0 * ((dots * scale) / 50.0) + mask
            checks[name] = {'logit_mismatches': int((scratch != target).sum().item()),
                            'max_abs': float((scratch.float() - target.float()).abs().max())}
    checks['pipeline'] = {'probability_mismatches': int((pipeline() != reference.softmax(-1)).sum().item())}
    singles = {'qk': qk, **launches, 'softmax': lambda: reference.softmax(-1)}
    marks, events = trace_pair({**singles, 'three_kernels': pipeline}, 7)
    flush = torch.empty(32 * 1024**2, device='cuda', dtype=torch.uint8)
    def prepare():
        flush.fill_(1)
        torch.cuda.synchronize()

    metrics = ('global_load_requests', 'global_store_requests', 'dram_read_transactions',
               'dram_write_transactions', 'l2_read_transactions', 'inst_executed')
    counts = {key: sample_pmu(torch, op, prepare, 3, metrics) for key, op in singles.items()}
    result = {'time': datetime.now(timezone.utc).isoformat(),
              'uuid': str(torch.cuda.get_device_properties(0).uuid), 'torch': torch.__version__,
              'shapes': {n: list(t.shape) for n, t in [('q', q), ('k_transposed', kt), ('mask', mask), ('logits', dots)]},
              'strides': {n: list(t.stride()) for n, t in [('q', q), ('k_transposed', kt), ('mask', mask), ('logits', dots)]},
              'input_mask': 'one dense BF16 QxK mask broadcast across batch and heads',
              'scale': scale, 'checks': checks, 'compiler': compiler, 'counts': counts,
              'markers': marks, 'trace_events': events,
              'scope': 'alternating post-warmup Kineto; each PMU counter independently replayed three times after a 32 MiB flush'}
    with gzip.open(output, 'wt') as stream:
        json.dump(result, stream, separators=(',', ':'))
    print(result['uuid'], result['shapes'], checks, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('compiler', type=Path)
    args = parser.parse_args()
    capture(args.manifest, args.output, args.compiler)
