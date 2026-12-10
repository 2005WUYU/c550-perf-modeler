"""Price original and new GEMM contracts before testing the emitted strategy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json

from c550_grouped_pipeline_98731 import panel_variant
from gemm_pipeline_residual_round import DEFAULT_PROFILE, EVIDENCE, ROOT, forecast
from source_operator_round import predictor_fingerprint, timestamp
from vllm_gemm_replay import lower_panels

ROUND = "gemm-issue-cadence-98962"


def archive(suffix):
    return EVIDENCE / f"{ROUND}-{suffix}.json.gz"


def make_programs(selected, diagnostic):
    choices = {"selected": selected}
    for size in (1, 2):
        if selected[4] in (size, 2*size):
            config = selected.copy()
            config[20] = size
            choices[f"wait_{size}"] = config
    for name, arithmetic in (("frag_fp32",1), ("frag_kahan",2),("four_product",3),("single_product",4)):
        choices[name] = panel_variant(selected,accumulation=arithmetic)
    if diagnostic:
        for label, mode in (("address_and_wait",12),("real_copy",11),("real_shared_feed",10)):
            for size,suffix in ((1,""),(2,"_paired")):
                cfg = panel_variant(selected,accumulation=mode)
                cfg[20] = size
                choices[label+suffix] = cfg
        for name, reuse in (("reuse_tile_addresses",1),("reuse_two_panel_addresses",2)):
            choices[name] = [*selected,0,reuse]
        choices["fast_interiors"] = [*selected,1]
    return choices


def prepare(mode):
    if mode == "old":
        previous = EVIDENCE/"gemm-exposure-holdout-98961-plans.json.gz"
        rows = json.load(gzip.open(previous))["cases"]
        for case in rows:
            case["programs"] = make_programs(case["programs"]["selected"],True)
        creation = json.load(gzip.open(previous))["created"]
    elif mode == "cadence":
        fresh = json.load(gzip.open(archive("fresh-plans")))["cases"]
        rows = []
        for case in fresh:
            selected = case["programs"]["selected"]
            added = {}
            for group in sorted({1, 2, selected[4]}):
                if group == 1 or selected[4] in (group, 2*group):
                    cfg = selected.copy()
                    cfg[20] = group
                    if cfg not in case["programs"].values():
                        added[f"wait_{group}"] = cfg
            if added:
                rows.append({**case, "programs":added})
        old = json.load(gzip.open(archive("old-plans")))["cases"][0]
        report = forecast(old["dims"])
        selected, _, _ = lower_panels(report,old["dims"])
        paired = old["programs"]["selected"].copy()
        paired[20] = 2
        rows.append({**old, "report":report, "programs":dict(selected=selected, old_fast_paired=paired)})
        creation = timestamp()
    else:
        dims = [(89,2016,1568),(187,2224,3192)]
        with ProcessPoolExecutor(2) as workers:
            reports = list(workers.map(forecast,dims))
        rows = []
        for index,(geometry,report) in enumerate(zip(dims,reports,strict=True)):
            selected,_,_ = lower_panels(report,geometry)
            rows.append(dict(dims=geometry,seed=98962+index,contract=report["contract"],report=report,
                             programs=make_programs(selected,False)))
        creation=timestamp()
    data = dict(created=creation, control_manifest_time=timestamp(), model_sha256=predictor_fingerprint(),
                profile_sha256=sha256(DEFAULT_PROFILE.read_bytes()).hexdigest(),cases=rows)
    with gzip.open(archive(mode+"-plans"),"wt") as out:
        json.dump(data,out,separators=(",",":"))
    for row in rows:
        print(row["dims"],row["report"]["device_body_us"],row["programs"]["selected"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("old","fresh","cadence"))
    prepare(parser.parse_args().mode)
