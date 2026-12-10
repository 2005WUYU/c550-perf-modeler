"""Relate service contracts and occurrence-specific expert histograms without sharing a run's route data."""

from collections import Counter, defaultdict
import gzip
import json

from source_operator_round import DEFAULT_PROFILE, ROOT, read_json
from vllm_fused_contracts import lower_fused
from perf_modeler.core.routed_expert_service import routed_report
from perf_modeler.operator_entry import evaluate_source
from perf_modeler.schemas.kernel_schema import KernelSpec
from perf_modeler.schemas.profile_schema import HardwareProfile

FOLDER = ROOT / "build/operator_evidence"
OPS = {"_moe_C::moe_align_block_size", "vllm::mctlassEx_fused_moe_bf16_gemm"}


def assemble():
    hw = HardwareProfile.load_json(str(DEFAULT_PROFILE))
    old = read_json(FOLDER / "vllm-expert-routing-98935-calls.json.gz")
    plans = read_json(FOLDER / "vllm-grouped-98909-plan.json")
    raw = read_json(FOLDER / "vllm-grouped-98909-raw.json.gz")
    trials = {c["marker"]: c for c in raw["cases"]}
    plans_by_marker = {(p["id"], p["marker"]): p for p in plans["cases"]}
    service = read_json(ROOT / "build/operator_rounds/vllm-moe-service-98901.json")
    calls = {
        c["case_id"]: c["actual"]["details"] for c in service["cases"] if c["op"] in OPS
    }
    captures = dict(old["contracts"])
    directories = [
        "vllm-moe-98901-eager-kineto/contracts",
        "vllm-moe-98901-eager-kineto/b2-session/contracts",
        "vllm-moe-98901-marked-kineto/contracts",
    ]
    for directory in directories:
        for path in sorted((FOLDER / directory).glob("contracts-*.json.gz")):
            for cid, c in read_json(path)["contracts"].items():
                if cid in calls:
                    captures[cid] = c
    specs = {}
    table = {}
    for cid, c in captures.items():
        request = lower_fused(c)
        forecast = evaluate_source(**request, profile=hw, include_kernel_spec=True)
        specs[cid] = KernelSpec.from_dict(forecast["kernel_spec"])
        if cid in calls:
            table[cid] = dict(
                op=c["schema"].split("(")[0],
                calls=calls[cid]["默认服务中已配对的设备调用"],
                native_service_us=calls[cid]["默认服务中位数 (µs)"],
                predicted_us=forecast["predicted_us"],
                predicted_scope="shape_only",
                conditional=forecast["routed_experts"],
            )
    by_contract = defaultdict(list)
    for c in old["cases"]:
        dev = c["actual"]["details"]
        cid = dev["contract_id"]
        spec = specs[cid]
        hist = old["histograms"][dev["histogram_ref"]]
        counts = [
            hist.get(str(e), 0) for e in range(spec.tags["routed_experts"]["experts"])
        ]
        report = routed_report(hw, spec, histogram=counts, row_block=dev["row_block"])
        marker = dev["marker"]
        occurrence = dict(
            marker=marker,
            parent=dev["parent"],
            rank=dev["rank"],
            member=dev["archive_member"],
            histogram_ref=dev["histogram_ref"],
            selected=report["selected"]["strategy"]["name"],
            forecast_us=report["predicted_us"],
            native_same_service_occurrence_us=None,
        )
        if (
            (plan := plans_by_marker.get((cid, marker)))
            and plan["histogram"] == hist
            and marker in trials
        ):
            compared = trials[marker]
            assert compared["id"] == cid
            occurrence["separate_98909_replay"] = {
                "scope": "相同分配直方图和 ABI；实测使用重新构造的 token 顺序及数值。",
                "selected": plan["selected"],
                "checks": compared["checks"],
                "standalone_device_us": {
                    n: v["p50_us"] for n, v in compared["profiles"].items()
                },
            }
        by_contract[cid].append(occurrence)
    for cid, r in table.items():
        r["historical_routing_occurrences"] = len(by_contract.get(cid, ()))
    output = {
        "service_contracts": table,
        "occurrences_by_contract": by_contract,
        "service_denominator": len(service["cases"]),
        "service_leaf_contracts_with_gpu_time": 1565,
        "source": "vllm-moe-service-98901, vllm-expert-routing-98935, vllm-grouped-98909",
    }
    target = FOLDER / "routed-experts-98964-service.json.gz"
    with gzip.open(target, "wt") as f:
        json.dump(output, f, separators=(",", ":"))
    print(
        len(table),
        Counter(r["op"] for r in table.values()),
        Counter((r["op"], r["predicted_us"] is None) for r in table.values()),
        len(by_contract),
        sum(len(rows) for rows in by_contract.values()),
        sum(
            "separate_98909_replay" in r for rows in by_contract.values() for r in rows
        ),
    )


if __name__ == "__main__":
    assemble()
