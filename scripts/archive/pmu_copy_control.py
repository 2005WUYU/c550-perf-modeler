"""Compare counters with two known FP32 copy sizes, using one ATen copy per replay."""
import json,sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from perf_modeler.c550_harness.pmu import Events

def main():
    torch.cuda.set_device(0)
    flush=torch.empty(64*1024**2//4,device='cuda')
    def prepare():
        flush.fill_(1)
        torch.cuda.synchronize()
    rows=[]
    for nbytes in (16*1024**2,64*1024**2):
        src=torch.randn(nbytes//4,device='cuda')
        dst=torch.empty_like(src)
        # Scalar addition forces the compute unit to read and write all values.
        def fn():
            torch.add(src, 1.25, out=dst)
        fn()
        torch.cuda.synchronize()
        events=Events(0,['dram_read_bytes','dram_write_bytes','l2_read_transactions','inst_fp_32'])
        vals={eid:events.measure(eid,fn,prepare) for eid in events.labels}
        totals={eid:int(v['median_total']) for eid,v in vals.items()}
        rows.append(dict(logical_read_bytes=nbytes, logical_write_bytes=nbytes,
                         raw_events={events.labels[e]:r for e,r in vals.items()},
                         sdk_metrics={n:events.evaluate(n,totals,1) for n in events.metrics}))
    Path(sys.argv[1]).write_text(json.dumps(rows))
if __name__=='__main__':
    main()
