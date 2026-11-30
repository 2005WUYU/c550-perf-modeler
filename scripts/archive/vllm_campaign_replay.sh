#!/usr/bin/env bash
# Regenerate the operator-level timelines using only the retained C550 records.
set -euo pipefail
cd "$(dirname "$0")/.."
evidence=build/operator_evidence
rounds=build/operator_rounds
campaign=vllm-moe-98901
predictions=(
    "$evidence/$campaign-initial-forecasts.json.gz"
    "$evidence/$campaign-inner-forecasts.json.gz"
    "$evidence/vllm-moe-98908-activation-forecasts.json.gz"
    "$evidence/$campaign-aten-forecasts.json.gz"
    "$evidence/$campaign-decode-forecasts.json.gz"
)
for part in closure wrapper cache-child; do
    file="$evidence/$campaign-$part-forecasts.json.gz"
    if [[ -s "$file" ]]; then predictions+=("$file"); fi
done
measured=(
    "$rounds/vllm-rms-capture-98905.json"
    "$rounds/vllm-fused-rms-98906.json"
    "$rounds/vllm-rms-marked-98910.json"
    "$rounds/vllm-fused-rms-marked-98911.json"
    "$rounds/vllm-expert-epilogues-98908.json"
    "$rounds/vllm-kv-write-98907.json"
)
pairs=("$evidence/$campaign-rms-realized.json.gz" "$evidence/$campaign-combined-realized.json.gz")
if [[ -f "$evidence/$campaign-kv-realized.json.gz" ]]; then
    pairs+=("$evidence/$campaign-kv-realized.json.gz")
fi
python3 scripts/vllm_replay_windows.py "$evidence/$campaign-marked-kineto" "$evidence/$campaign-replay" \
    --predictions "${predictions[@]}" --measurements "${measured[@]}" --service-pairs "${pairs[@]}" \
    --gemm "$evidence/vllm-moe-gemm-98901-comparison.json" "$evidence/vllm-moe-marked-gemm-98901-comparison.json" \
    --native "$evidence/$campaign-native-kineto" --decode-mapping "$evidence/$campaign-eager-kineto" \
    --region-evidence "$evidence"
python3 scripts/vllm_campaign_report.py
