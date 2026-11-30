#!/usr/bin/env bash
# NODE_RANK=0,1,2 per host. Each worker sees exactly one physical card as cuda:0.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${NODE_RANK:?Set NODE_RANK to 0, 1 or 2}"
python_bin="${C550_PYTHON:-python3}"
export C550_SINGLE_CAPTURE_STREAM="${C550_SINGLE_CAPTURE_STREAM:-1}"
shard_dir="${C550_SHARD_DIR:-build/shards}"
log_dir="${C550_LOG_DIR:-build/logs}"
mkdir -p "$shard_dir" "$log_dir"
workers=()
for card in ${C550_CARDS:-0 1 2 3 4 5 6 7}; do
  shard=$((8 * NODE_RANK + card))
  MACA_VISIBLE_DEVICES="$card" CUDA_VISIBLE_DEVICES="$card" LOCAL_RANK=0 \
    "$python_bin" -u scripts/run_single_worker.py run-suite --mode c550-verify --timing-backend both \
    --resume --shard-id "$shard" --num-shards 24 \
    --json-out "$shard_dir/c550_shard_$shard.json" \
    --md-out "$shard_dir/c550_shard_$shard.md" "$@" \
    > "$log_dir/single_$shard.log" 2>&1 &
  workers+=("$!")
done
rc=0
for pid in "${workers[@]}"; do
  wait "$pid" || rc=1
done
exit "$rc"
