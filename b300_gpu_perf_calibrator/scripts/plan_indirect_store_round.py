"""Predict new and archived packed-cache contracts, including same-geometry controls."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import gzip
import json
import random

from source_operator_round import DEFAULT_PROFILE, ROOT, predictor_fingerprint, timestamp
from perf_modeler.core.engine import PerfModelingPlatform
from perf_modeler.operator_entry import _kernel_body, evaluate_source
from perf_modeler.schemas.kernel_schema import KernelSpec
from perf_modeler.schemas.profile_schema import HardwareProfile
from vllm_kv_contract import CODE


EVIDENCE = ROOT / "build/operator_evidence"
ROUND = "kv-slot-service-98973"


def write(path, data):
    with gzip.open(path, "wt") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",",":"))


def fresh(rows, heads, width, stride_factor, padding):
    pages, size = 181,16
    def tensor(shape,strides,offset=0):
        return dict(shape=shape,strides=strides,offset_elements=offset,dtype="bf16")
    packed=2*width
    inputs = dict(cache=tensor([pages,heads,size,packed], [size*heads*packed,packed,heads*packed,1]),
                  key=tensor([rows,heads,width],[heads*width,width,1]),
                  value=tensor([rows,heads,width],[stride_factor*heads*width,width,1]),
                  slots=dict(shape=[rows],strides=[1],offset_elements=0,dtype="int64"))
    slots=random.Random(98973+rows).sample(range(pages*size),rows)
    if padding:
        slots[::padding]=[-1]*len(slots[::padding])
    inputs["slots"]["sample_indices"]=slots
    return f"new-{rows}x{heads}x{width}",dict(code=CODE,inputs=inputs,outputs=inputs["cache"],precision=dict(atol=0,rtol=0)),slots,True


def physical_schedule(point):
    tiles=dict(point["tile_sizes"])
    return (tiles["rows"],tiles["heads"],tiles["columns"],point["block_threads"],point["vector_width_bytes"])


def constrained_price(spec,dag,geometry,profile):
    rows,heads,cols,threads,vec=geometry
    axes=[replace(axis,tile_candidates=(size,)) for axis,size in zip(dag.axes,(rows,heads,cols))]
    fixed=replace(dag,axes=axes,block_threads_candidates=(threads,),vector_width_bytes_candidates=(vec,))
    result=PerfModelingPlatform(profile).evaluate_kernel(replace(spec,candidate_dags=[fixed]))
    return float(_kernel_body(fixed,result.optimal_strategy,profile)[0])


def forecast(item,profile,legacy=None):
    cid,contract,slots,new=item
    p=evaluate_source(**contract,profile=profile,include_kernel_spec=True)
    selected=p["selected"]["strategy"]
    tile=physical_schedule(selected)
    spec=KernelSpec.from_dict(p["kernel_spec"])
    dag=next(d for d in spec.candidate_dags if d.dag_id==selected["dag_id"])
    candidates={"chosen":{"geometry":tile,"predicted_us":p["device_body_us"]}}
    for name,geometry in (("wide_rows",(max(dag.axes[0].tile_candidates),*tile[1:])),
                          ("one_row",(1,*tile[1:])),
                          ("narrow_vectors",(*tile[:4],4)),
                          ("old",legacy)):
        if geometry is None or tuple(geometry) in [tuple(x["geometry"]) for x in candidates.values()]:
            continue
        candidates[name]=dict(geometry=geometry,predicted_us=constrained_price(spec,dag,geometry,profile))
    return dict(case_id=cid,new_shape=new,contract=contract,slots=slots,model=p,configs=candidates)


if __name__ == "__main__":
    profile=HardwareProfile.load_json(str(DEFAULT_PROFILE))
    old=json.load(gzip.open(EVIDENCE/"vllm-kv-write-98907-plans.json.gz"))
    items=[fresh(*shape) for shape in [(5,3,96,1,0),(43,1,80,7,0),(167,4,72,3,5),(223,3,64,5,0)]]
    history={}
    for case in old["cases"]:
        if not case["handles"]: continue
        cid=case["case_id"]
        request=deepcopy(old["layouts"][case["layout"]]["contract"])
        # Service contracts with no slot values select a schedule for a full-capacity write.
        items.append((cid,request,case["slots"],False))
        history[cid]=physical_schedule(case["strategy"])
    rows=[forecast(it,profile,history.get(it[0])) for it in items]
    data=dict(created=timestamp(),model_sha256=predictor_fingerprint(),cases=rows)
    write(EVIDENCE/(ROUND+"-plans.json.gz"),data)
    print(len(rows),[(r["case_id"][:13],r["configs"]["chosen"]) for r in rows[:4]])
