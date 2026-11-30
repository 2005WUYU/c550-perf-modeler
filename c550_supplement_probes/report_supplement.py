"""Check the measured MACA intervals, associate compiler evidence and publish a node calibration."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median


def check_measurements(data):
    n = data['detected_devices']
    assert data['device'] == 'MetaX C550' and data['warp_size'] == 64
    assert len(set(data['pci_bus_ids'])) == n
    residency = data['smem_occupancy_ladder_1kib_256thr']
    assert [r['smem_kib'] for r in residency] == list(range(65))
    assert all(0 < r['observed_device_peak_ctas'] <= data['compute_units']*r['blocks_per_cu']
               for r in residency)
    assert len(data['bare_mma_multi_cu_scaling']) == 3
    counts = 0

    def check(row, units, conversion, field):
        nonlocal counts
        elapsed = row['samples_us']
        assert len(elapsed) == 9 and min(elapsed) > 0
        assert math.isclose(median(elapsed), row['median_us'], abs_tol=1e-7)
        if field:
            assert math.isclose(row[field], units/(median(elapsed)*conversion), rel_tol=1e-7, abs_tol=1e-8)
        counts += len(elapsed)

    for rows in data['bare_mma_multi_cu_scaling'].values():
        assert [r['grid'] for r in rows] == [1, 26, 52, 104, 208, 416]
        for row in rows:
            ops = row['grid']*(row['threads']//row['wave_size'])*row['rounds']*row['independent_mma_per_round']*2*16**3
            assert row['checked_lanes'] == row['grid']*row['threads'] and row['ops'] == ops
            check(row, ops, 1e6, 'achieved_tops')
    for rows in data['atomic_bucket_sweep_grid104x256'].values():
        assert [r['buckets'] for r in rows] == [1,2,4,8,16,32,64,128,256,1024,4096,16384]
        for row in rows:
            assert row['checksum'] == row['ops'] == data['compute_units']*256*64
            check(row, row['ops'], 1000, 'gops')
    for name in ('fixed_occupancy_local_spill_curve', 'compiler_spill_pressure_curve'):
        for row in data[name]:
            assert row['blocks_per_cu'] == 1
            check(row, 0, 0, None)
    for category, field, expected in (
        ('intra_node_p2p_unidirectional_gbs','uni_bw_gbs',n*(n-1)),
        ('intra_node_p2p_bidirectional_gbs','bidir_sum_bw_gbs',n*(n-1)//2),
        ('ring','all_devices_ring_concurrent_agg_bw_gbs',1),
    ):
        rows = data[category]
        if category == 'ring':
            rows = [dict(rows, **{field:data[field]})]
        assert len(rows) == expected
        edges = set()
        for row in rows:
            edge_counts = len(row['edges'])
            total = row['bytes_per_copy']*row['copies_per_edge']*edge_counts
            assert row['bytes'] == total
            edges.update(tuple(e) for e in row['edges'])
            check(row, total, 1000, field)
        if category == 'ring':
            assert edges == {(d,(d+1)%n) for d in range(n)}
        else:
            assert edges == {(a,b) for a in range(n) for b in range(n) if a != b}
    return counts


def compiler_evidence(work):
    text = (work/'c550_gap_probes.s').read_text()
    kernels = {}
    binary = json.loads((work/'binary-isa.json').read_text())['symbols']
    for m in re.finditer(r'^(_Z\w+):[^\n]*\n(.*?)^; MaxWarpsPerPEU:\s*(\d+)', text, re.M|re.S):
        name, body, waves = m.groups()
        if name not in binary:
            continue
        st = re.search(r'; NumSTRegsForWarps/PEU:\s*(\d+)',body)
        mt = re.search(r'; NumMTRegsForWarps/PEU:\s*(\d+)',body)
        code = Counter(re.findall(r'^\t([a-z][a-z_.0-9]+)\s[^\n]*',body,re.M))
        kernels[name] = dict(st_regs=int(st.group(1)),mt_regs=int(mt.group(1)),max_warps_per_peu=int(waves),
                             isa_counts={k:v for k,v in code.items() if k.startswith(('mma_', 'ldp','stp','atom','red','sm_add'))},
                             **binary[name])
    mma_names={k for row in kernels.values() for k in row['isa_counts'] if k.startswith('mma_')}
    assert mma_names == {'mma_16x16x16i8','mma_16x16x16f16','mma_16x16x16bf16'}, mma_names
    return kernels


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_node(node,work,root):
    if (work/'raw.json').exists():
        data=json.loads((work/'raw.json').read_bytes())
    else:
        data=json.loads((work/'peer.json').read_bytes())
        data.update(json.loads((work/'compute.json').read_bytes()))
    samples_checked=check_measurements(data)
    registers=data['register_granularity_ladder_256thr']
    # 131072 x 32-bit registers/CU, 256 threads/CTA; use only the measured
    # 256-thread SDK occupancy curve to test candidate rounding rules.
    errors={}
    for quantum in (1,2,4,8,16):
        errors[quantum]=sum(min(8,512//(math.ceil(row['num_regs']/quantum)*quantum)) != row['blocks_per_cu']
                            for row in registers)
    data['register_rounding_fit']={
        'method':'131072 registers per CU, cap 8 CTAs at 256 threads, round observed num_regs per thread up before division',
        'source':'runtime occupancy observations; candidate model comparison',
        'mismatched_rows_by_candidate_register_quantum': errors,
        'observations':len(registers),
    }
    data['hostname']=node
    data['compiler']=(work/'compiler.txt').read_text().strip()
    data['kernel_assembly']=compiler_evidence(work)
    data['provenance']={
        'runtime_sdk':'mcFuncGetAttributes and mcOccupancyMaxActiveBlocksPerMultiprocessor',
        'observed_device_peak_ctas':'Maximum live CTA counters across three 300000-tick holds per launch condition',
        'matrix':'All output lanes compared against four 16x16x16 matrix accumulators using packed ones as both operands',
        'private_frame':'Explicit dynamic-index private arrays with initialization-only baseline; checked first block against CPU',
        'compiler_spill':'Compile-time-indexed independent accumulators, 33 KiB shared reservation, 12 rounds. Compare compiler private space and allocation changes; compute work also increases with chain count',
        'atomic':'Whole kernel; includes histogram setup and block barriers for shared and reports zero-round median. GPU bins sum checked before calculating Gop/s',
        'p2p':'mcMemcpyPeerAsync, four interleaved copies of 64 MiB per edge and nine complete host-clock samples. Three byte offsets checked per destination after each sweep',
        'software':'Host MACA 3.7.1; see exact compiler version and source hash',
        'source_sha256':sha(root/'c550_supplement_probes/c550_gap_probes.cu'),
        'executable_sha256':sha(root/'build/c550_gap_probes'),
        'assembly_sha256':sha(work/'c550_gap_probes.s'),
        'raw_timing_samples_checked':samples_checked,
    }
    outdir=root/'profiles'/'nodes'/node
    outdir.mkdir(parents=True,exist_ok=True)
    result=json.dumps(data,indent=2)+'\n'
    (outdir/'c550_supplement_probes.json').write_text(result)
    (root/'profiles/c550_supplement_probes.json').write_text(result)
    print(node,samples_checked,len(data['kernel_assembly']),errors)


def merge_nodes(files, destination):
    nodes=[json.loads(path.read_text()) for path in files]
    checked=sum(check_measurements(node) for node in nodes)
    maxima={key: [max(r['achieved_tops'] for r in n['bare_mma_multi_cu_scaling'][key]) for n in nodes]
            for key in nodes[0]['bare_mma_multi_cu_scaling']}
    result={'format':'c550-supplement-collection-v1','hostnames':[n['hostname'] for n in nodes],
            'checked_timing_samples':checked, 'mma_max_observed_by_node':maxima,
            'ring_aggregate_gbs_by_node':[n['all_devices_ring_concurrent_agg_bw_gbs'] for n in nodes],
            'nodes':nodes}
    destination.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--merge',nargs='+',type=Path)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--node')
    cli.add_argument('--work',type=Path)
    cli.add_argument('--root',type=Path,default=Path('.'))
    args=cli.parse_args()
    if args.merge:
        merge_nodes(args.merge,args.out)
    else:
        build_node(args.node,args.work,args.root)
