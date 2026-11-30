"""List the C550 PMU metrics and units exported by the installed MACA driver."""
import ctypes as ct
import json
from pathlib import Path
import sys

def check(fn, *args):
    rc = fn(*args)
    if rc:
        raise RuntimeError(f"{fn.__name__} status {rc}")

def inventory(device=0):
    lib = ct.CDLL("/opt/maca/lib/libmcpti.so")
    count = ct.c_uint()
    check(lib.mcptiDeviceGetNumMetrics, device, ct.byref(count))
    ids = (ct.c_uint * count.value)()
    size = ct.c_size_t(ct.sizeof(ids))
    check(lib.mcptiDeviceEnumMetrics, device, ct.byref(size), ids)
    metrics = {}
    for mid in ids[:size.value // 4]:
        def attr(key):
            v = ct.create_string_buffer(4096)
            n = ct.c_size_t(ct.sizeof(v))
            check(lib.mcptiMetricGetAttribute, mid, key, ct.byref(n), v)
            return v.value.decode()
        metrics[attr(0)] = dict(id=mid, description=attr(1))
    return metrics

if __name__ == '__main__':
    import torch
    torch.cuda.set_device(0)
    torch.empty(1, device='cuda')
    Path(sys.argv[1]).write_text(json.dumps(inventory(), indent=2))
