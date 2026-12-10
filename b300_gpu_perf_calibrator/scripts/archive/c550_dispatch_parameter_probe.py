"""Calibrate device access to launch dimensions on a synthetic integer store, independent of inference."""
import ctypes
import gzip
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

from c550_broadcast_layers import capture_trace


def collect(path):
    import torch
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    stream = torch.cuda.current_stream().cuda_stream
    lib = ctypes.CDLL(str(Path("dispatch_probe.so").resolve()))
    entry = lib.run_probe
    entry.restype = ctypes.c_int
    entry.argtypes = [ctypes.c_void_p,ctypes.c_int,ctypes.c_uint,ctypes.c_uint,ctypes.c_uint,ctypes.c_void_p]
    cases=[]
    for threads in (64, 256):
        for blocks in (1, 8, 32, 128, 512, 2048, 8192):
            gx = min(8,blocks)
            gy = blocks//gx
            out=torch.empty(blocks*threads,device="cuda",dtype=torch.int32)
            def execute(builtins):
                def launch():
                    if entry(out.data_ptr(), int(builtins),threads,gx,gy,stream):
                        raise RuntimeError("dimension microprobe launch failed")
                return launch
            native = execute(True)
            explicit = execute(False)
            out.fill_(-1)
            native()
            reference=out.clone()
            out.fill_(-1)
            explicit()
            torch.testing.assert_close(out,reference,rtol=0,atol=0)
            names=[("builtin",native),("explicit",explicit)]
            actions=[]
            for i in range(16):
                for name,op in names if i%2==0 else reversed(names):
                    # Mirror the hot, isolated driver used for device-function attribution.
                    def warm(fn=op):
                        fn()
                        torch.cuda.synchronize()
                    actions.append((f"{name}/{i}",warm,op))
            spans=capture_trace(torch,actions)
            cases.append(dict(grid=[gx,gy,1],block=[threads,1,1],output_elements=out.numel(),invocations=spans))
    with gzip.open(path,"wt") as f:
        json.dump(dict(device=props.name,uuid=str(props.uuid),torch=torch.__version__,protocol="interleaved hot single launch",
                       captured_at=datetime.now(timezone.utc).isoformat(),cases=cases),f,separators=(",",":"))


if __name__ == "__main__":
    collect(sys.argv[1])
