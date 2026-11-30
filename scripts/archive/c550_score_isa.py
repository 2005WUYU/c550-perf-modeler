"""Try re-emitting MACA target bitcode; attest mnemonics only on an exact executable symbol match."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import tarfile
import tempfile

from c550_match_device_asm import text_symbols


def images(bundle):
    n, = struct.unpack_from('<Q', bundle, 24)
    offset = 32
    entries = {}
    for _ in range(n):
        start, size, label_size = struct.unpack_from('<QQQ', bundle, offset)
        offset += 24
        label = bundle[offset:offset+label_size].decode()
        offset += label_size
        entries[label] = bundle[start:start+size]
    target = next(k for k in entries if k.startswith('maca-') and not k.endswith('-bc'))
    wrapper = entries[target+'-bc']
    start, size = struct.unpack_from('<II', wrapper, 8)
    return target.rsplit('--',1)[1], entries[target], wrapper[start:start+size]


def capture(bundle, tmp):
    mxcc = '/opt/maca/mxgpu_llvm/bin/mxcc'
    cpu, device, bc = images(bundle)
    expected = text_symbols(device, prefix='')
    result = {'cpu':cpu,'executable_sha256':hashlib.sha256(device).hexdigest(),
              'expected_symbols':{k:len(v) for k,v in expected.items()},
              'diagnostics':[], 'functions':{}}
    ir, asm, obj = (tmp/key for key in ('data.bc','out.s','out.o'))
    ir.write_bytes(bc)
    for flags in (['-O3'], ['-O2'], ['-O0']):
        command = [mxcc,'-cc1','-triple','mxc-metax-macahca','-target-cpu',cpu,
                   '-mrelocation-model','pic','-S','-x','ir',*flags,str(ir),'-o',str(asm)]
        a = subprocess.run(command,capture_output=True,text=True)
        if a.returncode:
            result['diagnostics'].append([flags,a.stderr[-900:]])
            continue
        a = subprocess.run([mxcc,'-cc1as','-triple','mxc-metax-macahca','-target-cpu',cpu,
                           '-filetype','obj','-o',str(obj),str(asm)],capture_output=True,text=True)
        if a.returncode:
            result['diagnostics'].append([flags,a.stderr[-900:]])
            continue
        rebuilt = text_symbols(obj.read_bytes(),prefix='')
        assembly = asm.read_text()
        for name, body in expected.items():
            # The ELF emitted by cc1as rounds exported kernel symbol sizes up to
            # 256 B. Always require equality across the entire runtime symbol.
            if name not in rebuilt or rebuilt[name][:len(body)] != body or name in result['functions']:
                continue
            label = re.search('^'+re.escape(name)+r':[^\n]*\n(.*?)^\s*\.Lfunc_end',assembly,re.M|re.S)
            if not label:
                continue
            source=label[1]
            ops = re.findall(r'^\s*([a-z][a-z0-9_]+)\b[^\n;]*',source,re.M)
            result['functions'][name]={'matched_bytes':len(body),'sha256':hashlib.sha256(body).hexdigest(),
                                       'flags':flags,'reassembled_extra_bytes':len(rebuilt[name])-len(body),
                                       'instructions':dict(Counter(ops)), 'assembly':source}
        result['diagnostics'].append([flags,{s:{'size':len(v),'prefix_equal_bytes':
                    next((i for i,(a,b) in enumerate(zip(expected.get(s,b''),v)) if a!=b),
                         min(len(v),len(expected.get(s,b''))))} for s,v in rebuilt.items()}])
        if set(result['functions']) == set(expected):
            break
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archives',nargs='+',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    result={}
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        for source in args.archives:
            with tarfile.open(source) as tar:
                for name in tar.getnames():
                    if name.endswith('.mcfatbin'):
                        result[f'{source.name}/{name}']=capture(tar.extractfile(name).read(),Path(tmp))
    with gzip.open(args.out,'wt') as f:
        json.dump(result,f,separators=(',',':'))
    print({k:list(v['functions']) for k,v in result.items()},flush=True)
