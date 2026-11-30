#!/usr/bin/env bash
# One rank per physical C550, all three eight-GPU servers.
set -eu
node=${1:?node}
export C550_HOST=${C550_HOST:-$(hostname)} GLOO_SOCKET_IFNAME=inbond1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1
export C550_ROCE_HCA=bnxt_roce1
if [ "$node" = 0 ]; then export C550_ROCE_HCA=bnxt_re_bond1; fi
mkdir -p build/distributed
g++ -std=c++17 -O2 -fPIC -shared perf_modeler/c550_harness/roce_write.cpp -libverbs -o build/distributed/libc550_roce.so
python -m torch.distributed.run --nnodes 3 --node-rank "$node" --nproc-per-node 8 \
    --master-addr "${MASTER_ADDR:-127.0.0.1}" --master-port 28462 scripts/dist_roce_memory_only.py
