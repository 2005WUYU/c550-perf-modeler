"""Verify evidence links and export the fixed controls and new picks as separate rows."""
import csv
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
OLD, REV = ROOT / "round1", ROOT / "round2"


def read(path):
    return json.loads(path.read_bytes())


def require(condition, description):
    if not condition:
        raise ValueError(description)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_manifest(folder):
    for line in (folder / "manifest.sha256").read_text().splitlines():
        digest, file = line.split("  ", 1)
        require(sha(folder / file) == digest, file)


def export_rows():
    for folder in [OLD, ROOT / "retention", REV]:
        validate_manifest(folder)
    old_forecasts = read(OLD / "forecasts.json")
    for case, old_digest in old_forecasts.items():
        baseline = read(OLD / "forecasts" / (case + ".json"))
        fixed = read(REV / "matched" / (case + ".json"))
        fresh_path = REV / "search" / (case + ".json")
        searched = read(fresh_path)
        compilation = read(REV / "compiled" / (case + ".json"))
        require(fixed["original_forecast_sha256"] == old_digest and sha(fresh_path) ==
                compilation["forecast_sha256"], case + " forecast")
        require(all(baseline[key] == searched[key] for key in ("math", "profile_hash", "context", "args")),
                case + " must represent the same task")
        originals = OLD / "live" / case
        primary = read(originals / "report.json")["rows"]
        diagnostics = read(originals / "absolute.json")["rows"] if "nt" in searched["args"] else []
        evidence = read(originals / "evidence.json")["rows"]
        require(len(fixed["rows"]) == 3, case + " controls")
        for index, item in enumerate(fixed["rows"]):
            old = baseline["records"][index]
            row = primary[index]
            require(item["slot"] == index and item["strategy"] == old["strategy"] and
                    item["previous_hash"] == old["plan_hash"] == row["plan_hash"], case + " fixed strategy")
            require(item["status"] == "evaluated" and item["same_source"] and
                    item["source_sha256"] == row["binary"]["source_sha256"], case + " source")
            traffic = item.get("traffic", {}).get("accesses", {})
            previous = evidence[index].get("traffic", {}).get("accesses", {})
            if diagnostics:
                require(diagnostics[index]["binary"] == row["binary"] and len(traffic) == 2 and
                        set(traffic) == set(previous), case + " diagnostic link")
                for name, a in traffic.items():
                    require(a["model_B_request"] == a["wave_request_lower_bound"] ==
                            previous[name]["wave_request_lower_bound"] and a["distinct_delta_bytes"] == 0
                            and a["geometry_matches"] and a["issued_matches"], case + " projection " + name)
            yield dict(case=case, scope="fixed", role=item["role"], old_slot=index,
                       old_chained_us=item["previous_chained_us"], new_chained_us=item["timing"]["T_stream_chained_us"],
                       primary_status=row["status"], primary_us=row.get("rotate_all", {}).get("median_us"),
                       absolute_post_hoc_us=diagnostics[index]["rotate_all"]["median_us"] if diagnostics else None,
                       old_mt=item["previous_regs"], new_mt=item["regs"], compiler_mt=item["measured_regs"],
                       same_source=item["same_source"], plan_sha256=item["plan_hash"],
                       request_before_B=sum(a["model_B_request"] for a in previous.values()) if previous else None,
                       request_after_B=sum(a["model_B_request"] for a in traffic.values()) if traffic else None,
                       per_wave_floor_B=sum(a["wave_request_lower_bound"] for a in traffic.values()) if traffic else None)

        pick = searched["records"][0]
        compiled = compilation["rows"][0]
        require(pick["plan_hash"] == compiled["plan_hash"] and compiled["role"] == "pick", case + " compiled pick")
        coverage = searched["coverage"]
        yield dict(case=case, scope="new_search", role="pick", plan_sha256=pick["plan_hash"],
                   new_chained_us=pick["evaluated"]["composition"]["timing"]["T_stream_chained_us"],
                   new_mt=pick["estimated_vector_registers"], compiler_mt=compiled.get("binary", {}).get("mt_regs"),
                   compile_status=compiled["status"], evaluated=coverage["evaluated_unique_count"],
                   legal=coverage["legal_unique_count"], strategy=json.dumps(pick["strategy"]["region_0"], sort_keys=True))
    controls = read(REV / "audit.json")
    measured = {r["slot"]: r for r in read(ROOT / "retention" / "report.json")["rows"]}
    for key, label in (("retained_register", "retain"), ("retained_shared", "shared"), ("two_pass_recompute", "reload")):
        item, obs = controls[key], measured[label]
        require(item["original_accepted"] and not item["mutation_accepted"] and not item["stripped_mutation_accepted"],
                "mutation: " + key)
        yield dict(case="retention", scope="fixed", role=key, old_chained_us=item["old_chained_us"],
                   new_chained_us=item["new_chained_us"], primary_status=obs["status"],
                   primary_us=obs["rotate_all"]["median_us"], plan_sha256=item["plan_hash"])


if __name__ == "__main__":
    rows = list(export_rows())
    writer = csv.DictWriter(sys.stdout, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
