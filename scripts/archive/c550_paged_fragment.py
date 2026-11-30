"""Compile the direct-register C550 mapping for the preregistered attention schedules."""

import ctypes
import json
from pathlib import Path
import subprocess


def shape_of(policy):
    tiles = policy["tile_sizes"]
    key = next(v for name,v in tiles if name.startswith("AK2_"))
    value = next(v for name,v in tiles if name.startswith("AV1_"))
    return key, value, policy["block_threads"]


def build(plans, *, compare_online_panels=False, compare_owners=False):
    configs = set()
    for case in plans:
        key, value, threads = shape_of(case["routes"]["packed_paged_online"])
        configs.update(((key, value, threads, False), (key, value, threads, True),
                        (max(16, key//2), value, threads, False)))
        if compare_online_panels:
            (length,) = case["seq_lens"]
            configs.update(((length,value,threads,False), ((length+1)//2,value,threads,False)))
        if compare_owners:
            query = case["contract"]["inputs"]["query"]["shape"]
            page = case["contract"]["inputs"]["pool"]["shape"][2]
            pages = (case["seq_lens"][0] + page - 1) // page
            old = case.get("old_mma_policy", case["routes"]["packed_paged_online"])
            for panel, stripe, block in {(key,value,threads), shape_of(old)}:
                configs.add((panel,stripe,block,False))
                for leader in (False, True):
                    configs.add((panel,stripe,block,False,query[-1],pages,leader))
    configs = sorted(configs)
    lines = []
    for index, config in enumerate(configs):
        args = ",".join(str(field).lower() for field in config)
        lines.append(f"case {index}: return enqueue<{args}>(q,pool,pages,out,length,heads,hk,d,pg,stream);")
    Path("paged_configs.inc").write_text("\n".join(lines)+"\n")
    gcc = subprocess.check_output(["g++", "-dumpversion"],text=True).split(".")[0].strip()
    subprocess.run(["mxcc",f"-gcc-version={gcc}","-x","maca","-O3","-std=c++17","-I.",
                    str(Path(__file__).with_suffix(".cu")),"-fPIC","-shared","-lmcruntime","-o","paged.so"],
                   check=True)
    lib = ctypes.CDLL(str(Path("paged.so").resolve()))
    lib.launch.argtypes = [ctypes.c_int] + [ctypes.c_void_p]*4 + [ctypes.c_int]*5 + [ctypes.c_void_p]
    lib.launch.restype = ctypes.c_int
    def run(config,q,pool,pages,out,length,heads,hk,d,pg,stream):
        status = lib.launch(configs.index(config),q.data_ptr(),pool.data_ptr(),pages.data_ptr(),out.data_ptr(),
                            length,heads,hk,d,pg,stream.cuda_stream)
        if status:
            raise RuntimeError(f"mcLaunchKernel returned {status}")
    return run
