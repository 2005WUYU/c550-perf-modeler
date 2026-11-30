"""Compare the owned reduction tree to actual page gathers and services in the same trace."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import median

from paged_pv_layout_round import predict
from paged_residency_round import EVIDENCE, ROOT, read_json, write_json

ROUND = "paged-fold-98972"
PREVIOUS = "paged-simt-issue-98963-wave-after"
INITIAL = ((139, 12, 3, 32, 32), (487, 20, 5, 64, 16), (1031, 16, 2, 128, 32))
REVISED = ((151, 8, 2, 32, 16), (457, 12, 4, 64, 32), (911, 16, 4, 128, 32))


def service_reference():
    archive = read_json(ROOT / "build/operator_rounds/vllm-decode-paged-98915.json")
    pool = read_json(EVIDENCE / "vllm-pool-98971.json.gz")
    points = {r["id"]: r for r in pool["rows"] if r["family"] == "分页注意力"}
    result = []
    for case in archive["cases"]:
        row = points[case["case_id"]]
        observed = case["actual"]["details"]
        result.append({
            "id":case["case_id"], "kv_length":observed["运行期实际 KV 长度"],
            "native_service_us":row["native_us"], "physical_optimum_prediction_us":row["current_us"],
            "service_calls":row["calls"], "representative_events":case["actual"]["events"],
            "native_replay":observed["同卡原生"], "fp32_direct_replay":observed["向量 FP32 · 直接写出"],
            "replay_input_sha256":observed["对照所用输入的 SHA256"],
        })
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("baseline","revised","services"))
    phase=parser.parse_args().phase
    if phase=="services":
        with gzip.open(EVIDENCE/(ROUND+"-service.json.gz"),"wt") as stream:
            json.dump(service_reference(),stream,ensure_ascii=False,separators=(",",":"))
    else:
        predict(phase,ROUND,INITIAL if phase=="baseline" else REVISED,PREVIOUS,
                revisit=191 if phase=="baseline" else 877)
