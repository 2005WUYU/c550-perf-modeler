"""Prospective C550 checks for physically padded rows in several PyTorch expressions."""
import argparse
import ctypes as ct
import gzip
import json
from pathlib import Path

CASES = (
    ("residual_relu", "(x + y).relu()", "const float s=a+b; return s<0?0:s;", 17,528,575,576),
    ("squared_distance", "(x - y).pow(2)", "const float d=a-b; return d*d;", 97,997,1025,1028),
    ("sigmoid_product", "torch.sigmoid(x) * y", "return (1.f/(1.f+expf(-a)))*b;", 31,3072,3136,3120),
    ("bounded_product", "(x * y).tanh()", "return tanhf(a*b);", 173,1533,1555,1559),
)


def native_binding(name, symbol, dims, point, grid):
    rows, cols, sx, sy = dims
    tr, tc = [tile for _,tile in point["tile_sizes"]]
    th = point["block_threads"]
    v = point["row_vector_elements"] or point["axis_vector_elements"]
    row = bool(point["row_vector_elements"])
    launch = f"dim3({grid})" if row else f"dim3({(cols+tc-1)//tc},{(rows+tr-1)//tr})"
    return (f'extern "C" int {symbol}(const float* a,const float* b,float* c,mcStream_t stream) {{\n'
            f'    pitched_map<{name},{rows},{cols},{sx},{sy},{tr},{tc},{th},{v},{str(row).lower()}>'
            f'<<<{launch},{th},0,stream>>>(a,b,c); return mcPeekAtLastError(); }}')


def forecast(directory, pair_previous=False):
    from unittest.mock import patch
    from perf_modeler.operator_entry import evaluate_source
    from perf_modeler.core import linear_pointwise
    from source_operator_round import timestamp
    cases, cpp = [], []
    linear = linear_pointwise.linear_operands
    for name, expression, operation, rows, cols, sx, sy in CASES:
        contract = {"code":"def op(x,y):\n    return "+expression,
                    "inputs":{key:{"shape":[rows,cols],"strides":[stride,1],"dtype":"fp32"}
                              for key,stride in (("x",sx),("y",sy))},
                    "outputs":{"shape":[rows,cols],"dtype":"fp32"},"precision":{"rtol":1e-4,"atol":1e-6}}
        # Removing the row-pitch mapping restores the earlier contiguous-only service.
        with patch.object(linear_pointwise,"linear_operands",
                          side_effect=lambda spec,dag,**kw: None if kw else linear(spec,dag)):
            previous = evaluate_source(**contract)
        model = evaluate_source(**contract)
        selected = model["selected"]
        point = selected["strategy"]
        stage, = selected["stages"]
        cpp.append(f"struct {name} {{ static __device__ float evaluate(float a,float b) {{ {operation} }} }};")
        dims = (rows,cols,sx,sy)
        cpp.append(native_binding(name,"run_"+name,dims,point,stage["grid_blocks"]))
        old = previous["selected"]
        if pair_previous:
            cpp.append(native_binding(name,"previous_"+name,dims,old["strategy"],old["stages"][0]["grid_blocks"]))
        cases.append({"case_id":name,"expression":expression,"contract":contract,"previous_body_us":previous["device_body_us"],
                      **({"previous_strategy":old["strategy"]} if pair_previous else {}),
                      "body_us":model["device_body_us"],"stream_us":model["optimal_us"],
                      "strategy":point,"issue":stage["pointwise_memory_issue"]})
    directory.mkdir(parents=True,exist_ok=True)
    (directory/"pitched_bindings.inc").write_text("\n".join(cpp)+"\n")
    (directory/"before.json").write_text(json.dumps({"created_at":timestamp(),"cases":cases},indent=2)+"\n")


def capture(directory, library, destination):
    import torch
    from operator_pmu_control import sample_pmu
    from probe_trace_utils import profile
    torch.cuda.set_device(0)
    torch.manual_seed(98816)
    rows = json.loads((directory/"before.json").read_text())["cases"]
    lib = ct.CDLL(str(library.resolve()))
    results = []
    for case in rows:
        args = {k:torch.empty_strided(t["shape"],t["strides"],dtype=torch.float32,device="cuda").normal_()
                for k,t in case["contract"]["inputs"].items()}
        expected = eval(case["expression"],{"torch":torch},args)
        out = torch.empty_like(expected)
        params = (*[a.data_ptr() for a in args.values()],out.data_ptr(),torch.cuda.current_stream().cuda_stream)
        def bind(symbol):
            fn=getattr(lib,symbol)
            fn.argtypes = [ct.c_void_p]*4
            def launch():
                if status := fn(*params):
                    raise RuntimeError(f"MACA launch returned {status}")
                return out
            return launch
        selected = bind("run_"+case["case_id"])
        def native():
            return eval(case["expression"],{"torch":torch},args)
        selected()
        diff = (expected-out).abs()
        tolerance = case["contract"]["precision"]
        numerical = {"max_abs":float(diff.max()),"outside_tolerance":int((~torch.isclose(expected,out,**tolerance)).sum())}
        funcs = {"native":native,"selected":selected}
        if "previous_strategy" in case:
            funcs["previous"] = bind("previous_"+case["case_id"])
            numerical["previous_outside_tolerance"] = int((~torch.isclose(expected,funcs["previous"](),**tolerance)).sum())
        result = {"case_id":case["case_id"],"numeric":numerical,
                  "traces":profile(funcs,9),
                  "pmu":sample_pmu(torch,selected,torch.cuda.synchronize,2)}
        if "previous" in funcs:
            flush = torch.empty(64*1024**2//4,dtype=torch.float32,device="cuda")
            def evict():
                flush.fill_(1.0)
                torch.cuda.synchronize()
            result.update(flush_bytes=flush.numel()*flush.element_size(),cold_traces=profile(funcs,7,prepare=evict))
        results.append(result)
    with gzip.open(destination,"wt") as f:
        json.dump({"device":torch.cuda.get_device_name(0),"cases":results},f,separators=(",",":"))


def publish(before, archive):
    import tarfile
    from source_operator_round import ROOT, read_json, write_json
    from probe_trace_utils import representative
    with tarfile.open(archive) as t:
        raw = json.loads(gzip.decompress(t.extractfile("result.json.gz").read()))
    model = read_json(before)
    records, comparisons = [], []
    for case, sample in zip(model["cases"],raw["cases"],strict=True):
        assert case["case_id"] == sample["case_id"]
        n,_,native = representative(sample["traces"]["native"])
        c,times,chosen = representative(sample["traces"]["selected"])
        p = case["body_us"]
        comparisons.append({"case_id":case["case_id"],"native_us":n,"prototype_us":c,"predicted_us":p,
                            "realized_gain_us":n-c,"within_tolerance":sample["numeric"]["outside_tolerance"]==0})
        controls = [dict(e,lane_name="PyTorch") for e in native]
        previous = {}
        if "previous" in sample["traces"]:
            old_c, old_samples, old_events = representative(sample["traces"]["previous"])
            controls.extend(dict(e,lane_name="原先所选策略") for e in old_events)
            previous = {"previous_strategy_body_us":old_c,"previous_samples_us":old_samples}
            cold = {}
            for mapping, launches in sample["cold_traces"].items():
                center, samples, trace = representative(launches)
                cold[mapping] = {"median_us":center,"samples_us":samples}
                controls.extend(dict(e,lane_name="缓存驱逐 · "+mapping) for e in trace)
            previous.update(cache_flush_bytes=sample["flush_bytes"],cold=cold)
        records.append({"case_id":case["case_id"],"op":case["expression"],"dtype":"fp32",
                        "shapes":{k:t["shape"] for k,t in case["contract"]["inputs"].items()},
                        "contract":case["contract"],
                        "prediction":{"predicted_us":p,"amortized_us":case["stream_us"],"policy":case["strategy"],
                                      "events":[{"name":"行分块预测","start_us":0,"duration_us":p}]},
                        "actual":{"events":chosen,"samples_us":times,"comparison_events":controls,
                                  "details":{"previous_body_us":case["previous_body_us"],**previous,"numeric":sample["numeric"],
                                             "wave_requests":case["issue"],"pmu":sample["pmu"]["sdk_counts"]}},
                        "analysis":f"逐行变节距预测 {p:.3f} µs，旧预测 {case['previous_body_us']:.3f} µs，选中实现 {c:.3f} µs。"})
    name = before.parent.name
    desc = "四种未测过的逐元素表达式与行距组合，逐输入映射向量读请求和尾部标量访问。"
    write_json(ROOT/"build/operator_rounds"/(name+".json"), {"round_id":name,"device":raw["device"],
               "description":desc,"forecast_at":model["created_at"],"forecast":str(before),"trace_archive":str(archive),
               "cases":records,"contract_comparison":comparisons})
    journal=ROOT/"build/operator_evidence/iteration-journal.json"
    write_json(journal,{name:desc,**{k:v for k,v in read_json(journal).items() if k!=name}})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    commands=ap.add_subparsers(dest="command",required=True)
    forecast_parser=commands.add_parser("forecast")
    forecast_parser.add_argument("directory",type=Path)
    forecast_parser.add_argument("--pair-previous",action="store_true")
    capture_parser=commands.add_parser("capture")
    for k in ("directory","library","destination"): capture_parser.add_argument(k,type=Path)
    pub=commands.add_parser("publish")
    for k in ("before","archive"): pub.add_argument(k,type=Path)
    args=vars(ap.parse_args())
    {"forecast":forecast,"capture":capture,"publish":publish}[args.pop("command")](**args)
