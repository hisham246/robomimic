#!/usr/bin/env bash
# Stage 2: after the 4 runs from queue_v3_batch.sh have launched AND finished, launch propdrop_base + split_base.
# Usage: nohup bash queue_v3_batch2.sh > queue_v3_batch2.log 2>&1 &

PY=/home/aist/miniconda3/envs/robomimic_cami/bin/python
cd /home/aist/hisham/cami/robomimic || exit 1
T=/home/aist/hisham/cami/robomimic/robomimic/exps/templates/maniflow_cami_v3

CONFIGS=(
  "$T/wave3/v3_propdrop_base_noobj_square_100.json"
  "$T/wave2/v3_split_base_noobj_square_100.json"
)
WATCH="v3_(wrench12_cami|phitok_cami|propdrop_cami|split_cami)_noobj_square_100\.json"
CHECK_EVERY=600
MIN_FREE_MIB=14000   # 2 runs x ~5.8 GB + rollout headroom
NEEDED_OK=2

# phase 1: wait until stage 1 has launched its runs and exited
while true; do
    if grep -q "launching 4 runs" queue_v3_batch.log 2>/dev/null && ! pgrep -f queue_v3_batch.sh > /dev/null; then break; fi
    echo "[$(date)] waiting for stage 1 (queue_v3_batch.sh) to launch its runs"
    sleep 60
done
echo "[$(date)] stage 1 launched; waiting for its 4 runs to finish"

# phase 2: wait until none of the 4 runs is alive, and the GPU has room
ok=0
while true; do
    n=$(pgrep -fc "scripts/train\.py.*${WATCH}")
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    echo "[$(date)] stage-1 runs alive: $n | free GPU: ${free} MiB (need ${MIN_FREE_MIB}) | ok ${ok}/${NEEDED_OK}"
    if [ "$n" -eq 0 ] && [ "$free" -ge "$MIN_FREE_MIB" ]; then
        ok=$((ok + 1)); [ "$ok" -ge "$NEEDED_OK" ] && break
    else
        ok=0
    fi
    sleep "$CHECK_EVERY"
done

echo "[$(date)] launching 2 runs"
for cfg in "${CONFIGS[@]}"; do
    name=$(basename "$cfg" .json)
    nohup $PY robomimic/scripts/train.py --config "$cfg" > "robomimic/${name}.log" 2>&1 &
    echo "$name PID: $!"
    sleep 20
done
