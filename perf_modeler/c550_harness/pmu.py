"""MACA MCPTI raw event sampling, one hardware event per replay."""
import ctypes as ct
from statistics import median
import torch

U32, U64, SIZE, PTR, ref = ct.c_uint32, ct.c_uint64, ct.c_size_t, ct.c_void_p, ct.byref


def check(f, *args):
    status = f(*args)
    if status != 0:
        raise RuntimeError(f'{f.__name__} status={status}')


class Events:
    """One raw PMU event per replay, with all available hardware instances."""
    def __init__(self, device, metrics, mode=1):
        self.lib = ct.CDLL('/opt/maca/lib/libmcpti.so')
        self.ctx = PTR()
        check(ct.CDLL('/opt/maca/lib/libmcruntime.so').mcCtxGetCurrent, ref(self.ctx))
        check(self.lib.mcptiSetEventCollectionMode, self.ctx, mode)
        self.labels, self.metrics, self.issues, self.metric_ids = {}, {}, [], {}
        self.device = device
        for metric in metrics:
            try:
                mid, count = U32(), U32()
                check(self.lib.mcptiMetricGetIdFromName, device, metric.encode(), ref(mid))
                check(self.lib.mcptiMetricGetNumEvents, mid, ref(count))
                ids = (U32 * count.value)()
                nbytes = SIZE(ct.sizeof(ids))
                check(self.lib.mcptiMetricEnumEvents, mid, ref(nbytes), ids)
                ids = list(ids)[:nbytes.value // ct.sizeof(U32)]
                self.metrics[metric] = ids
                self.metric_ids[metric] = mid.value
                for eid in ids:
                    name = ct.create_string_buffer(512)
                    sz = SIZE(ct.sizeof(name))
                    check(self.lib.mcptiEventGetAttribute, eid, 0, ref(sz), name)
                    self.labels[eid] = name.value.decode()
            except RuntimeError as exc:
                self.issues.append(dict(metric=metric,error=str(exc)))

    def measure(self, eid, apply, prepare=None, repeats=3):
        group = PTR()
        lib = self.lib
        check(lib.mcptiEventGroupCreate, self.ctx, ref(group), 0)
        try:
            check(lib.mcptiEventGroupAddEvent, group, eid)
            flag = U32(1)
            check(lib.mcptiEventGroupSetAttribute, group, 1, SIZE(ct.sizeof(flag)), ref(flag))
            size = SIZE(ct.sizeof(U32))
            count = U32()
            check(lib.mcptiEventGroupGetAttribute, group, 5, ref(size), ref(count))
            raw = (U64 * count.value)()
            def read():
                n = SIZE(ct.sizeof(raw))
                check(lib.mcptiEventGroupReadEvent, group, 0, eid, ref(n), raw)
                return list(raw)[:n.value // ct.sizeof(U64)]
            check(lib.mcptiEventGroupEnable, group)
            try:
                samples = []
                for _ in range(repeats):
                    if prepare is not None:
                        prepare()
                    check(lib.mcptiEventGroupResetAllEvents, group)
                    before = read()
                    out = apply()
                    torch.cuda.synchronize()
                    after = read()
                    samples.append(dict(before=before,after=after,total=sum(after)-sum(before)))
                return dict(instances=count.value,samples=samples,median_total=median(s['total'] for s in samples))
            finally:
                check(lib.mcptiEventGroupDisable, group)
        finally:
            check(lib.mcptiEventGroupDestroy, group)

    def evaluate(self, name, counts, duration_ns):
        mid = self.metric_ids[name]
        ids = self.metrics[name]
        values = [counts[e] for e in ids]
        kind = U32()
        size = SIZE(ct.sizeof(kind))
        check(self.lib.mcptiMetricGetAttribute, mid, 4, ref(size), ref(kind))
        result = U64()
        check(self.lib.mcptiMetricGetValue, self.device, mid, SIZE(4 * len(ids)),
              (U32 * len(ids))(*ids), SIZE(8 * len(ids)), (U64 * len(ids))(*values),
              U64(duration_ns), ref(result))
        if kind.value in (0, 2):
            return ct.cast(ref(result), ct.POINTER(ct.c_double))[0]
        if kind.value == 4:
            return ct.cast(ref(result), ct.POINTER(ct.c_int64))[0]
        return result.value
