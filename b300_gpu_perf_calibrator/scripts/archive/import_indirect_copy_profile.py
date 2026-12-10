"""Import only independent index-to-vector primitive measurements into a hardware profile."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from perf_modeler.core.indirect_copy_service import primitive_activity


def derive(raw):
    fit = [r for r in raw["rows"] if r["calibration"]]
    grids = sorted({r["blocks"] for r in fit})
    groups = sorted({r["groups_per_cta"] for r in fit})
    timings = {}
    for t in fit:
        key = f"{t['threads']}/{t['bytes']}/{t['streams']}"
        timings.setdefault(key, {})[t["blocks"], t["groups_per_cta"]] = t["median_us"]
    table = {"wave_size": 64, "blocks": grids, "groups_per_cta": groups,
             "us": {key: [[rows[g, w] for w in groups] for g in grids] for key, rows in timings.items()}}
    errors = []
    for r in raw["rows"]:
        if not r["correct"]:
            raise ValueError("Primitive output differs from permuted reference")
        if not r["calibration"]:
            p = primitive_activity(table, r["threads"], r["bytes"], r["streams"], r["blocks"], r["groups_per_cta"])
            errors.append(abs(p / r["median_us"] - 1))
    table.update(tier="S1", device=raw["device"], paired_points=len(fit), held_out=len(errors),
                 held_out_within_15=sum(e <= .15 for e in errors), held_out_median_ape_pct=100*median(errors),
                 primitive="Contiguous lane vectors loaded and stored through a permuted signed int64 row, hot repeats.")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("raw", type=Path)
    args=parser.parse_args()
    table=derive(json.load(gzip.open(args.raw,"rt")))
    table.update(raw=str(args.raw), raw_sha256=sha256(args.raw.read_bytes()).hexdigest())
    p=json.loads(args.profile.read_bytes())
    p["supplement"]["indirect_copy_activity"]=table
    args.profile.write_text(json.dumps(p,ensure_ascii=False,indent=2)+"\n")
    print(table["held_out_within_15"],"/",table["held_out"], table["held_out_median_ape_pct"])
