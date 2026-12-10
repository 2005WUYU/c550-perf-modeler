"""Interleave preselected kernel plans, eager execution, and isolated hardware-counter replays."""
import argparse
import base64
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import tempfile

import torch
import triton
import triton.language as tl
from c550_source_candidates import quality, trace_pair
from operator_panel_gemm import make_launch
from operator_pmu_control import sample_pmu
from verify_isa import parse_metax_objdump


@triton.jit
def pointwise_tile(x, a, b, out, M: tl.constexpr, N: tl.constexpr, TM: tl.constexpr, TN: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, MODE: tl.constexpr, ROW_WIDTH: tl.constexpr,
                   THREADS: tl.constexpr):
    if ROW_WIDTH:
        indices = tl.program_id(0) * THREADS * ROW_WIDTH + tl.arange(0, THREADS * ROW_WIDTH)
        row_stride = tl.cdiv(N, ROW_WIDTH) * ROW_WIDTH
        rows, cols = indices // row_stride, indices % row_stride
        valid = (rows < M) & (cols < N)
    else:
        r, c = tl.arange(0, BM), tl.arange(0, BN)
        rows, cols = tl.program_id(1) * TM + r[:, None], tl.program_id(0) * TN + c[None, :]
        valid = (rows < M) & (cols < N) & (r[:, None] < TM) & (c[None, :] < TN)
    offset = rows * N + cols
    value = tl.load(x + offset, valid, 0).to(tl.float32)
    if MODE == 0:
        gate = tl.load(a + cols, cols < N, 0.).to(tl.float32)
        value *= tl.sigmoid(gate)
    else:
        shift = tl.load(a + rows, rows < M, 0.).to(tl.float32)
        scale = tl.load(b + cols, cols < N, 0.).to(tl.float32)
        value = (value - shift) * scale
    tl.store(out + offset, value, valid)


@triton.jit
def relu_flat(x, out, SIZE: tl.constexpr, WIDTH: tl.constexpr):
    ix = tl.program_id(0) * WIDTH + tl.arange(0, WIDTH)
    vals = tl.load(x + ix, ix < SIZE, 0.)
    tl.store(out + ix, tl.maximum(vals, 0.), ix < SIZE)


def bind(case, args, output, plan, wave):
    name = case['op']
    s = plan['strategy']
    threads = s['block_threads']
    opts = dict(num_warps=threads // wave, num_stages=s['pipeline_stages'])
    x = args['x']
    if name in {'projection', 'rectified_projection'}:
        split = name == 'rectified_projection' and all(plan['standalone'])
        tmp = torch.empty_like(output) if split else output
        gemm = make_launch(x, args['weight'], tmp, s, wave, relu=name == 'rectified_projection' and not split)
        fns = [gemm]
        if split:
            elems = max(1, min(4, s['vector_width_bytes'] // output.element_size()))
            width = max(64, threads * elems)
            def activation():
                return relu_flat[(triton.cdiv(output.numel(), width),)](tmp, output, output.numel(), width, **opts)
            fns.append(activation)
        return fns
    tm, tn = [size for _,size in s['tile_sizes']][-2:]
    m,n = x.shape
    width = s['row_vector_elements']
    if width:
        grid = (triton.cdiv(m * triton.cdiv(n,width), threads),)
    else:
        grid = (triton.cdiv(n,tn), triton.cdiv(m,tm))
    mode = int(name == 'center_scale')
    a = args['row'] if mode else args['gate']
    b = args['scale'] if mode else a
    def launch():
        return pointwise_tile[grid](x, a, b, output, m, n, tm, tn, triton.next_power_of_2(tm),
                                    triton.next_power_of_2(tn), mode, width, threads, enable_fp_fusion=False, **opts)
    return [launch]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def code_objects(blob):
    if blob.startswith(b'\x7fELF'):
        return {'ELF': blob}
    if not blob.startswith(b'__CLANG_OFFLOAD_BUNDLE__'):
        return {}
    n, = struct.unpack_from('<Q', blob, 24)
    offset = 32
    objects = {}
    for _ in range(n):
        data, size, name_bytes = struct.unpack_from('<QQQ', blob, offset)
        offset += 24
        target = blob[offset:offset + name_bytes].decode()
        offset += name_bytes
        image = blob[data:data + size]
        if image.startswith(b'\x7fELF') and 'maca' in target:
            objects[target] = image
    return objects


def compiler_evidence(compiled, artifacts):
    # Only a binary disassembly can establish which memory instructions were emitted.
    result = {'text': {}, 'binaries': {}, 'available': list(compiled.asm.keys())}
    disassembler = next((str(p) for p in (Path('/opt/maca/mxgpu_llvm/bin/llvm-objdump'),
                                         Path('/opt/maca/bin/llvm-objdump')) if p.is_file()), None)
    disassembler = disassembler or shutil.which('llvm-objdump')
    for key in compiled.asm.keys():
        if key.lower() in {'sass'}:
            continue
        value = compiled.asm[key]
        if isinstance(value, str):
            lines = value.splitlines()
            patterns = ('sizePerThread', 'num-warps', 'threads-per-warp', 'tt.dot', 'maca_mma', 'llvm.mxc.mma',
                        'ldg_b128_bsm', 'ldg_128b', 'async_copy', 'local_load', 'truncf')
            result['text'][key] = {'sha256': digest(value.encode()), 'markers': {term:
                next((line.strip()[:380] for line in lines if term.lower() in line.lower()), None) for term in patterns}}
        elif isinstance(value, (bytes, bytearray)):
            info = {'sha256': digest(value), 'bytes': len(value), 'format': bytes(value[:4]).hex()}
            result['binaries'][key] = info
            if bytes(value).startswith((b'\x7fELF', b'__CLANG_OFFLOAD_BUNDLE__')):
                artifacts[info['sha256']] = base64.b64encode(value).decode('ascii')
            for target, blob in code_objects(bytes(value)).items():
                objinfo = {'sha256': digest(blob)}
                info.setdefault('code_objects', {})[target] = objinfo
                if not disassembler:
                    objinfo['diagnostic'] = 'vendor llvm-objdump unavailable'
                    continue
                with tempfile.TemporaryDirectory() as directory:
                    obj = Path(directory) / 'image.o'
                    obj.write_bytes(blob)
                    dump = subprocess.run([disassembler, '-d', str(obj)], text=True, capture_output=True)
                objinfo['objdump'] = {'tool': disassembler, 'returncode': dump.returncode, 'diagnostic': dump.stderr[:450]}
                if dump.returncode == 0:
                    objinfo['opcodes_by_symbol'] = {
                        name: {op: count for op,count in opcodes.items() if not op.endswith('*')}
                        for name,opcodes in parse_metax_objdump(dump.stdout).items()
                    }
    return result


def measure(case, selected, seed, wave, repeats, flush, artifacts):
    types = {'bf16': torch.bfloat16, 'fp32': torch.float32}
    random = torch.Generator().manual_seed(seed)
    cpu = {name: torch.randn(sig['shape'], generator=random).to(types[sig['dtype']])
           for name,sig in case['inputs'].items()}
    tensors = {name: tensor.cuda() for name,tensor in cpu.items()}
    namespace = {'torch': torch}
    exec(compile(case['code'], case['case_id'], 'exec'),namespace)
    source = namespace[case['op']]
    def eager():
        return source(**tensors)
    reference = eager()
    oracle = source(**cpu).cuda()
    data = {'eager': {'vs_cpu': quality(reference,oracle,case['precision'])}}
    calls = {'eager': eager}
    for label, plan in selected.items():
        out = torch.empty_like(reference)
        fns = bind(case,tensors,out,plan,wave)
        compiled = [compiler_evidence(fn(), artifacts) for fn in fns]
        def execute(funcs=fns):
            for fn in funcs:
                fn()
        data[label] = {'vs_eager': quality(out,reference,case['precision']),
                       'vs_cpu': quality(out,oracle,case['precision']), 'compiler': compiled}
        calls[label] = execute
    markers, events = trace_pair(calls, repeats)
    def clear_l2():
        flush.fill_(1)
        torch.cuda.synchronize()
    for name, fn in calls.items():
        data[name]['isolated_counters'] = sample_pmu(torch,fn,clear_l2,3,
            metrics=('l2_read_transactions','l2_write_transactions','global_load_requests','inst_executed'))
    return {'case_id': case['case_id'], 'markers': markers, 'trace_events': events, 'implementations': data}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--plans', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--repeats', type=int, default=11)
    p.add_argument('--wave-size', type=int, default=64)
    ar = p.parse_args()
    manifest = json.loads(ar.manifest.read_bytes())
    plans = json.loads(ar.plans.read_bytes())
    if digest(ar.manifest.read_bytes()) != plans['manifest_sha256']:
        raise ValueError('inputs and candidate plans have different manifest hashes')
    torch.set_num_threads(1)
    props = torch.cuda.get_device_properties(0)
    flush = torch.empty(32*1024**2,device='cuda',dtype=torch.uint8)
    output = dict(captured_at=datetime.now(timezone.utc).isoformat(),host=socket.gethostname(),device=props.name,
                  torch=torch.__version__,uuid=str(props.uuid),cases=[],compiler_binaries_base64={},manifest_sha256=plans['manifest_sha256'],
                  plans_sha256=digest(ar.plans.read_bytes()),counter_flush_bytes=flush.numel())
    by_id = {c['case_id']:c for c in plans['cases']}
    with torch.inference_mode():
        for i,case in enumerate(manifest['cases']):
            print(case['case_id'],flush=True)
            record = measure(case,by_id[case['case_id']]['implementations'],manifest['seed']+i,ar.wave_size,
                             ar.repeats,flush,output['compiler_binaries_base64'])
            output['cases'].append(record)
            with gzip.open(ar.out,'wt') as out:
                json.dump(output,out,separators=(',',':'))
