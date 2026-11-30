"""Materialize the selected register-owned QK/PV schedule at the contract's static geometry."""
import ctypes
from pathlib import Path
import subprocess
from c550_paged_fragment import shape_of


def request_counts(plan, waves, *, packed_output, wave_size=64):
    """Count the token-owner kernel's active wave memory instructions at its static geometry."""
    policy = plan["routes"]["paged_online_simt"]
    panel, stripe, _ = shape_of(policy)
    _, heads, depth = plan["contract"]["inputs"]["query"]["shape"]
    (length,) = plan["seq_lens"]
    items_per_lane = min(policy["vector_width_bytes"] // 2, stripe, depth)
    lanes_per_token = min(wave_size, depth // items_per_lane)
    tokens_per_wave = wave_size // lanes_per_token
    key_vectors = depth // (lanes_per_token * items_per_lane)
    value_vectors = max(1, stripe // (lanes_per_token * items_per_lane))
    grid = heads * (depth // stripe)
    visits = sum(
        (min(panel, length - start) + tokens_per_wave - 1) // tokens_per_wave
        for start in range(0, length, panel)
    )
    reads = {
        "query": waves * key_vectors, "table": visits,
        "key": visits * key_vectors, "value": visits * value_vectors,
    }
    # Only the first token subgroup emits. Each lane writes its BF16 components
    # separately unless the lowering explicitly packs the output vector.
    stores_per_vector = 1 if packed_output else items_per_lane
    return dict(
        lanes_per_token=lanes_per_token, tokens_per_wave=tokens_per_wave, grid=grid,
        wave_reads={name: count * grid for name, count in reads.items()},
        wave_stores=grid * value_vectors * stores_per_vector,
    )


def build(plans, *, store_control=False, packed_output=False):
    configs=set()
    for record in plans:
        sched=record['routes']['paged_online_simt']
        panel,stripe,threads=shape_of(sched)
        c=record['contract']['inputs']
        _,heads,depth=c['query']['shape']
        _,cache_heads,page,_=c['pool']['shape']
        length,=record['seq_lens']
        elements=min(sched['vector_width_bytes']//2,stripe,depth)
        variants = ((threads, False, False), (threads, False, True)) if store_control else (
            (waves * 64, preload, packed_output) for waves in (1, 2, 4, 8) for preload in (False, True))
        for block, preload, packed in variants:
            configs.add((depth,stripe,elements,block,panel,page,length,heads,cache_heads,preload,packed))
    configs=sorted(configs)
    lines=[]
    for i,config in enumerate(configs):
        depth,stripe,_,threads,_,_,_,heads,_,_,_=config
        parameters=",".join(str(v).lower() for v in config)
        lines.append(f"case {i}: paged_token_owner<{parameters}><<<dim3({depth//stripe},{heads}),{threads},0,stream>>>(q,pool,table,out); break;")
    Path("paged_owners.inc").write_text("\n".join(lines))
    gcc=subprocess.check_output(["g++","-dumpversion"],text=True).split(".")[0].strip()
    base=["mxcc",f"-gcc-version={gcc}","-x","maca","-std=c++17","-O3","-I.",str(Path(__file__).with_suffix('.cu'))]
    subprocess.run(base+["-fPIC","-shared","-lmcruntime","-o","owners.so"],check=True)
    subprocess.run(base+["-maca-device-only","-S","-emit-llvm","-o","owners.ll"],check=True)
    lib=ctypes.CDLL(str(Path('owners.so').resolve()))
    lib.run_owned.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*5
    def launch(config,q,pool,table,out,stream):
        status=lib.run_owned(configs.index(config),q.data_ptr(),pool.data_ptr(),table.data_ptr(),out.data_ptr(),stream)
        if status: raise RuntimeError(f"MACA run_owned {status}")
    return launch
