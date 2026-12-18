#!/usr/bin/env bash
# Wait for all running train/eval jobs to finish, then launch the four v3 runs together:
#   5 wrench12_cami, 6 phitok_cami, 7 propdrop_cami, 8 split_cami
# Usage: nohup bash queue_v3_batch.sh > queue_v3_batch.log 2>&1 &

PY=/home/aist/miniconda3/envs/robomimic_cami/bin/python
cd /home/aist/hisham/cami/robomimic || exit 1
T=/home/aist/hisham/cami/robomimic/robomimic/exps/templates/maniflow_cami_v3

CONFIGS=(
  "$T/wave3/v3_wrench12_cami_noobj_square_100.json"
  "$T/wave3/v3_phitok_cami_noobj_square_100.json"
  "$T/wave3/v3_propdrop_cami_noobj_square_100.json"
  "$T/wave2/v3_split_cami_noobj_square_100.json"
)

CHECK_EVERY=600      # seconds between checks
MIN_FREE_MIB=26000   # 4 runs x ~5.8 GB + rollout headroom
NEEDED_OK=2          # consecutive OK checks required

ok=0
while true; do
    n=$(pgrep -fc "robomimic/scripts/(train|run_trained_agent_multi_eval)\.py")
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    echo "[$(date)] running jobs: $n | free GPU: ${free} MiB (need ${MIN_FREE_MIB}) | ok ${ok}/${NEEDED_OK}"
    if [ "$n" -eq 0 ] && [ "$free" -ge "$MIN_FREE_MIB" ]; then
        ok=$((ok + 1)); [ "$ok" -ge "$NEEDED_OK" ] && break
    else
        ok=0
    fi
    sleep "$CHECK_EVERY"
done

echo "[$(date)] launching 4 runs"
for cfg in "${CONFIGS[@]}"; do
    name=$(basename "$cfg" .json)
    nohup $PY robomimic/scripts/train.py --config "$cfg" > "robomimic/${name}.log" 2>&1 &
    echo "$name PID: $!"
    sleep 20   # stagger startup so dataset loading / CUDA init don't spike together
done
