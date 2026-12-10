"""Replay archived MACA binaries and test summation order on the original BF16 operands."""
import ctypes
import gzip
import hashlib
import json
from pathlib import Path

import torch

from c550_gemm_accumulation_replay import diagnose
from c550_native_panel import launcher
from probe_trace_utils import profile, representative


def summary(output, target, precision):
    difference = (output.float() - target.float()).abs()
    limit = precision['atol'] + precision['rtol'] * target.float().abs()
    bad = (~(difference <= limit)).nonzero().tolist()
    return {'outside': len(bad), 'positions': bad, 'elements': target.numel(),
            'max_abs': difference.max().item(), 'max_error_over_tolerance': (difference / limit).max().item()}


def get_library(name):
    binary = Path(name)
    return ctypes.CDLL(str(binary.resolve())), hashlib.sha256(binary.read_bytes()).hexdigest()


def run_case(case, probe, libraries):
    m, n, k = case['dims']
    generator = torch.Generator().manual_seed(case['seed'])
    a, b = (torch.randn(shape, generator=generator).bfloat16() for shape in ((m, k), (n, k)))
    stream = torch.cuda.current_stream().cuda_stream
    x, w = a.cuda(), b.cuda()
    out = torch.empty((m, n), device='cuda', dtype=torch.bfloat16)
    probe.launch_single = probe.simt_normal
    probe.launch_corrected = probe.simt_compensated
    functions = {'native': lambda: torch.mm(x, w.T, out=out),
                 'selected': launcher(libraries[case['binary']], case['symbol_index'], x, w, out, stream),
                 'fp32_fma': launcher(probe, 'single', x, w, out, stream),
                 'fp32_compensated': launcher(probe, 'corrected', x, w, out, stream)}
    reference = (a.double() @ b.double().T).bfloat16()
    precision = case['precision']
    conditions = {}
    for order in ('original', 'reverse_k', 'nonnegative'):
        if order == 'reverse_k':
            left, right, target = a.flip([1]), b.flip([1]), reference
        elif order == 'nonnegative':
            left, right = a.abs(), b.abs()
            target = (left.double() @ right.double().T).bfloat16()
        else:
            left, right, target = a, b, reference
        x.copy_(left)
        w.copy_(right)
        outputs, checks = {}, {}
        for name, execute in functions.items():
            out.fill_(float('nan'))
            execute()
            outputs[name] = out.cpu()
            checks[name] = summary(outputs[name], target, precision)
        points = sorted({tuple(p) for info in checks.values() for p in info['positions']})
        row = {'checks': checks}
        if points:
            row['dot_probes'] = diagnose(probe, left, right, outputs, target, precision, stream, points)
        if order == 'original':
            timing = profile(functions, 13)
            row['timings'] = {}
            for name, records in timing.items():
                median, samples, example = representative(records)
                row['timings'][name] = {'median_us': median, 'samples_us': samples, 'events': example,
                                        'invocations': records}
        conditions[order] = row
    print(case['dims'], {k: [(name, r['outside']) for name, r in v['checks'].items()]
                         for k, v in conditions.items()}, flush=True)
    return {**case, 'conditions': conditions}


def main():
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    inputs = json.loads(Path('manifest.json').read_text())
    probe, probe_digest = get_library(inputs['probe'])
    loaded = {c['binary']: get_library(c['binary']) for c in inputs['cases']}
    binaries = {key: lib for key, (lib, _) in loaded.items()}
    data = {'probe_sha256': probe_digest, 'binary_sha256': {key: h for key, (_, h) in loaded.items()},
            'torch': torch.__version__, 'device': str(torch.cuda.get_device_properties(0)),
            'cases': [run_case(c, probe, binaries) for c in inputs['cases']]}
    with gzip.open('roundoff.json.gz', 'wt') as dest:
        json.dump(data, dest, separators=(',', ':'), allow_nan=False)


if __name__ == '__main__':
    main()
