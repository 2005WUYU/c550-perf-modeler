#!/usr/bin/env bash
set -euo pipefail
world=${1:?world size}
node_rank=${2:?node rank}
case "$world" in
  2|4|8) nodes=1; per_node="$world" ;;
  16|24) nodes=$((world / 8)); per_node=8 ;;
  *) exit 2 ;;
esac
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 C550_DIST_BACKEND=gloo
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-inbond1}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-inbond1}"
export NCCL_DEBUG=INFO
export MCCL_DEBUG=INFO
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export C550_HOST="${C550_HOST:-$(hostname)}"
export C550_TRANSPORT_LOG="build/distributed/world${world}-node${node_rank}.log"
export C550_PROFILE_SHA256="$(sha256sum profiles/c550_xcore1002_profile.json | cut -d' ' -f1)"
mkdir -p build/distributed build/shards
if [ "$nodes" -gt 1 ]; then
  g++ -std=c++17 -O2 -fPIC -shared perf_modeler/c550_harness/roce_write.cpp -libverbs -o build/distributed/libc550_roce.so
fi
python -m torch.distributed.run --nnodes="$nodes" --node-rank="$node_rank" --nproc-per-node="$per_node" \
  --master-addr="$MASTER_ADDR" --master-port="$((28510 + world))" \
  scripts/dist_rank.py run-suite --profile profiles/c550_xcore1002_profile.json \
  --mode c550-verify --dist-only --timing-backend "${C550_TIMING:-event}" --warmup "${C550_WARMUP:-5}" \
  --iters "${C550_ITERS:-20}" --resume --json-out "build/shards/c550_shard_dist_w${world}.json" \
  --md-out "build/shards/c550_shard_dist_w${world}.md"
