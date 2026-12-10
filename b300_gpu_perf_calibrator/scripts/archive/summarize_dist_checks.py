"""Collect numerical controls from all output lines, including concurrent rank writes."""
import json
import re
from pathlib import Path
root=Path("build/distributed")
decoder=json.JSONDecoder()
worlds={}
for w in (2,4,8):
    path=root/f"checked-world{w}.log"
    if not path.exists(): continue
    text=path.read_text(errors="replace")
    items={"primitives":[],"operators":[],"log":str(path)}
    for tag,dst in (("DIST_CHECK","primitives"),("OP_CHECK","operators")):
        for marker in re.finditer(r'\{(?="(host|op_id)")',text):
            try:record,_=decoder.raw_decode(text[marker.start():])
            except json.JSONDecodeError:continue
            key="results" if dst=="primitives" else "op_id"
            if key in record and record.get("world")==w and record not in items[dst]:items[dst].append(record)
    worlds[str(w)]=items
out={"source":"C550 per-rank GPU comparisons outside timing regions","worlds":worlds}
if (root/"24gpu-roce-memory.json").exists():
    memory=json.loads((root/"24gpu-roce-memory.json").read_text())
    out["24_gpu_rdma"]={"distinct_devices":len({(r["host"],r["pci"]) for r in memory["routes"]}),
                         "messages":[{"bytes":x["bytes_per_rank"],"mismatches":sum(z["mismatches"] for z in x["ranks"])}
                                     for x in memory["measurements"]]}
p=Path("build/shards/c550_shard_dist_w16.json")
if p.exists():
    routes=json.loads(p.read_text())["distributed"]["transport_by_rank"]
    out["16_gpu_rdma"]={"ranks":len(routes),"verified_bytes_per_rank":[r["verified_bytes"] for r in routes]}
for diagnostic in ("mccl-world16", "mccl-world16-rail1"):
    folder=root/diagnostic
    if not folder.exists():
        continue
    ranks=[]
    for path in sorted(folder.glob("rank*.log"),key=lambda p:int(p.stem[4:])):
        log=path.read_text(errors="replace")
        exit_file=path.with_suffix(".exit")
        ranks.append({"rank":int(path.stem[4:]),"log":str(path),
                      "exchanged_unique_id":"exchanged_uid" in log,"communicator_ready":"communicator_ready" in log,
                      "verified_allreduce_payload":"VERIFY {" in log,
                      "ib_selected":"Using network IB" in log,"queue_type21":"type:21" in log,
                      "exit_status":int(exit_file.read_text()) if exit_file.exists() else None})
    out[diagnostic]=ranks
(root/"numeric-checks.json").write_text(json.dumps(out,indent=2))
for w,x in worlds.items():
    print(w,len(x["primitives"]),len(x["operators"]),
          all(all(r["results"].values()) for r in x["primitives"]),all(r["correct"] for r in x["operators"]))
