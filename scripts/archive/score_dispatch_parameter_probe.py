"""Reduce paired duration samples from the independent launch-dimension store microprobe."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median, quantiles


def summarize(path):
    with gzip.open(path,"rt") as f:
        raw=json.load(f)
    summaries=[]
    rows=[]
    for case in raw["cases"]:
        ops={}
        for key in ("builtin","explicit"):
            events=[es[0] for mark,es in case["invocations"].items() if mark.split("/")[0]==key]
            samples=[e["duration_us"] for e in events]
            sample_median=median(samples)
            representative=min(events,key=lambda e:abs(e["duration_us"]-sample_median))
            ops[key]=samples
            rows.append({"case_id":f"{case['block'][0]}t-{case['grid'][0]*case['grid'][1]}cta-{key}",
                         "op":f"write_dimensions / {key}", "dtype":"uint32", "shapes":[[case["output_elements"]]],
                         "actual":{"events":[representative],"samples_us":samples,
                                   "details":{"grid":case["grid"],"block":case["block"]}},
                         "prediction":{"predicted_us":None,"events":[]}})
        paired=[a-b for a,b in zip(ops["builtin"],ops["explicit"])]
        summaries.append({"threads":case["block"][0], "ctas":case["grid"][0]*case["grid"][1],
                          "builtin_us":median(ops["builtin"]),"explicit_us":median(ops["explicit"]),
                          "median_paired_delta_us":round(median(paired),3), "paired_deltas_us":paired})
    info={"device":raw["device"],"uuid":raw["uuid"],"source":str(path),
          "sha256":hashlib.sha256(path.read_bytes()).hexdigest(), "cases":summaries}
    round_={"round_id":"dispatch-parameter-probe","device":raw["device"],"uuid":raw["uuid"],
            "captured_at":raw["captured_at"],"description":"每线程写一个 uint32，以相同发射几何测量三个维度从设备内建变量或普通参数读取的时长差。每组 16 对样本。",
            "cases":rows,"pairs":summaries,"source":str(path)}
    return info,round_


def calibration(info):
    """Pool contiguous measurements whose interquartile intervals share a common point."""
    curves = {}
    for threads in sorted({row["threads"] for row in info["cases"]}):
        measurements = [row for row in info["cases"] if row["threads"] == threads]
        bins = []
        run = []
        for row in measurements:
            low, _, high = quantiles(row["paired_deltas_us"], n=4, method="inclusive")
            if run and (low > common_high or high < common_low):
                bins.append(run)
                run = []
            common_low = max(common_low, low) if run else low
            common_high = min(common_high, high) if run else high
            run.append(row)
        bins.append(run)
        knots = []
        for group in bins:
            value = round(median(row["median_paired_delta_us"] for row in group), 3)
            knots.append([group[0]["ctas"], value])
            if len(group) > 1:
                knots.append([group[-1]["ctas"], value])
        curves[str(threads)] = knots
    return {"probe": "write_dimensions", "raw": info["source"], "sha256": info["sha256"],
            "calibration_device_uuid": info["uuid"],
            "method": "Median paired builtin minus explicit-argument time at each CTA count. "
                      "Pool adjacent points with overlapping interquartile intervals and interpolate in CTA count.",
            "unit": "us", "threads_to_cta_curve": curves}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--summary",type=Path,required=True)
    parser.add_argument("--calibration",type=Path)
    args=parser.parse_args()
    info,round_=summarize(args.raw)
    if args.calibration:
        args.calibration.write_text(json.dumps(calibration(info),indent=2)+"\n")
    for dest, obj in ((args.summary,info),(args.out,round_)):
        dest.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")
