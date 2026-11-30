"""Bind the MACA PV probes to the stripe and CTA geometry of a saved SIMT schedule."""
import ctypes
from pathlib import Path
import subprocess


def build(plans):
    geometries = {}
    for plan in plans:
        simt=plan["routes"]["paged_online_simt"]
        stripe=next(v for k,v in simt["tile_sizes"] if k.startswith("AV1_"))
        threads=simt["block_threads"]
        # The C++ implementation vectorizes across a channel stripe.
        width=min(8,stripe)
        for name,config in {
            "wide":(width,False,False,0), "scalar_same":(width,True,False,0),
            "lane_scalar":(1,False,False,0), "merge_parallel":(width,False,True,0),
            "linear":(width,False,False,1), "compact":(width,False,False,2),
        }.items():
            geometries[stripe,threads,name]=(stripe,threads,*config,False,False)
        for scalar,name in ((False,"complete_wide"),(True,"complete_scalar")):
            geometries[stripe,threads,name]=(stripe,threads,width,scalar,False,0,True,False)
        geometries[stripe,threads,"volatile_wide"]=(stripe,threads,width,False,False,0,False,True)
        geometries[stripe,threads,"complete_volatile_wide"]=(stripe,threads,width,False,False,0,True,True)
    cases=[]
    paths={}
    for index,(key,config) in enumerate(geometries.items()):
        paths[key]=index
        args=",".join(str(v).lower() for v in config)
        cases.append(f"case {index}: return enqueue<{args}>(pool,ids,p,out,n,h,hk,d,pg,stream);")
    Path("pv_cases.inc").write_text("\n".join(cases)+"\n")
    gcc=subprocess.check_output(["g++","-dumpversion"],text=True).split(".")[0].strip()
    src=str(Path(__file__).with_suffix(".cu"))
    base=["mxcc",f"-gcc-version={gcc}","-x","maca","-O3","-std=c++17","-I."]
    subprocess.run([*base,src,"-fPIC","-shared","-lmcruntime","-o","pv.so"],check=True)
    subprocess.run([*base,"-maca-device-only","-S","-emit-llvm",src,"-o","pv.ll"],check=True)
    lib=ctypes.CDLL(str(Path("pv.so").resolve()))
    lib.run.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*4+[ctypes.c_int]*5+[ctypes.c_void_p]
    lib.run.restype=ctypes.c_int
    def run(mode,stripe,threads,pool,ids,p,out,n,h,hk,d,pg,stream):
        status=lib.run(paths[stripe,threads,mode],pool.data_ptr(),ids.data_ptr(),p.data_ptr(),out.data_ptr(),
                       n,h,hk,d,pg,stream.cuda_stream)
        if status:
            raise RuntimeError(f"PV launch returned {status}")
    return run
