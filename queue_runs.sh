#!/usr/bin/env bash
# Wait for the running 50% runs to finish, then launch the 25% runs.
# Usage: nohup bash queue_25_percent.sh > queue_25_percent.log 2>&1 &

PY=/home/aist/miniconda3/envs/robomimic_cami/bin/python
cd /home/aist/hisham/cami/robomimic || exit 1

WAIT_PIDS="938192 960532"   # 50% cami_v2 and policy runs

echo "[$(date)] waiting for PIDs: $WAIT_PIDS"
for pid in $WAIT_PIDS; do
    while kill -0 "$pid" 2>/dev/null; do sleep 1800; done
    echo "[$(date)] PID $pid finished"
done

echo "[$(date)] launching 25% runs"
nohup $PY robomimic/scripts/train.py --config /home/aist/hisham/cami/robomimic/robomimic/exps/templates/maniflow_cami_v2_square_image_25_percent.json > maniflow_cami_v2_square_image_25_percent.log 2>&1 &
echo "cami_v2 25% PID: $!"
nohup $PY robomimic/scripts/train.py --config /home/aist/hisham/cami/robomimic/robomimic/exps/templates/maniflow_policy_square_image_25_percent.json > maniflow_policy_square_image_25_percent.log 2>&1 &
echo "policy 25% PID: $!"
