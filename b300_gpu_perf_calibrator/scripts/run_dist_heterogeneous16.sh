#!/usr/bin/env bash
# Sixteen distinct cards across three nodes, alternating hosts on every RoCE edge.
set -eu
node="${1:?node}"
case "$node" in
  0) first=0; devices=(0 1 2 3 4 5 6 7) ;;
  1) first=8; devices=(1 2 3 4) ;;
  2) first=12; devices=(1 2 3 4) ;;
  *) exit 2 ;;
esac
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}" MASTER_PORT=28481 C550_DIST_BACKEND=gloo
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 GLOO_SOCKET_IFNAME=inbond1
export WORLD_SIZE=16 LOCAL_WORLD_SIZE="${#devices[@]}" NODE_RANK="$node"
export C550_ROCE_RING=0,8,1,12,2,9,3,13,4,10,5,14,6,11,7,15
export C550_TRANSPORT_LOG="build/distributed/world16-8x4x4-node$node.log"
export C550_PROFILE_SHA256="$(sha256sum profiles/c550_xcore1002_profile.json | cut -d' ' -f1)"
mkdir -p build/distributed build/shards
g++ -std=c++17 -O2 -fPIC -shared perf_modeler/c550_harness/roce_write.cpp -libverbs -o build/distributed/libc550_roce.so
command=(python -u -m perf_modeler run-suite --mode c550-verify --dist-only --timing-backend event
         --warmup 5 --iters 20 --resume --json-out build/shards/c550_shard_dist_w16.json
         --md-out build/shards/c550_shard_dist_w16.md)
if [[ "${2:-}" == profile ]]; then
  export MASTER_PORT=28736
  command=(python -u scripts/profile_distributed.py build/profiler/dist-manifest.json)
fi
pids=()
for i in "${!devices[@]}"; do
 card=${devices[$i]}
 MACA_VISIBLE_DEVICES="$card" CUDA_VISIBLE_DEVICES="$card" C550_LOCAL_RANK="$card" LOCAL_RANK=0 RANK="$((first+i))" \
 "${command[@]}" &
 pids+=("$!")
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=$?; done
exit "$rc"
