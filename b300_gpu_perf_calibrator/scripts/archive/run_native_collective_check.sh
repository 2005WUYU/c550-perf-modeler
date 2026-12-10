#!/usr/bin/env bash
set -eu
world="$1"
node="$2"
result="build/distributed/mccl-world$world-rail1"
mkdir -p "$result"
bin=build/distributed/native_collective_check
g++ -std=c++17 -O2 -I/opt/maca/include -I/opt/maca/include/mcr scripts/native_collective_check.cpp -L/opt/maca/lib -Wl,-rpath,/opt/maca/lib -lmcruntime -lmccl -lpthread -o "$bin"
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/mxdriver/lib:"${LD_LIBRARY_PATH:-}"
export MCCL_DEBUG=INFO MCCL_SOCKET_IFNAME=inbond1 MCCL_IB_GID_INDEX=3
if [ "$node" = 0 ]; then export MCCL_IB_HCA=bnxt_re_bond1; else export MCCL_IB_HCA=bnxt_roce1; fi
if [ "$world" = 16 ] && [ "${C550_HETERO16:-0}" = 1 ]; then
 case "$node" in
   0) cards=(0 1 2 3 4 5 6 7); base=0 ;;
   1) cards=(1 2 3 4); base=8 ;;
   2) cards=(1 2 3 4); base=12 ;;
 esac
else
 cards=(0 1 2 3 4 5 6 7); base=$((8*node))
fi
for j in "${!cards[@]}"; do
 gpu="${cards[$j]}"
 rank=$((base+j))
 (
 set +e
 timeout -k 4 340 "$bin" "$world" "$rank" "$gpu" "$((28360+world))" >"$result/rank$rank.log" 2>&1
 echo $? >"$result/rank$rank.exit"
 ) &
done
wait
