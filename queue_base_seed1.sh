#!/usr/bin/env bash
# Wait for the two train_maniflow_robotwin_workspace.py jobs to finish, then launch v3_square25_noobj_base_seed1.
# Usage: nohup bash queue_base_seed1.sh > queue_base_seed1.log 2>&1 &
PY=/home/aist/miniconda3/envs/robomimic_cami/bin/python
cd /home/aist/hisham/cami/robomimic || exit 1
CFG=/home/aist/hisham/cami/robomimic/robomimic/exps/templates/v3_next_configs/seed1/v3_square25_noobj_base_seed1.json
CHECK_EVERY=600

while true; do
    n=$(pgrep -fc "train_maniflow_robotwin_workspace\.py")
    echo "[$(date)] maniflow robotwin jobs alive: $n"
    [ "$n" -eq 0 ] && break
    sleep "$CHECK_EVERY"
done
echo "[$(date)] launching v3_square25_noobj_base_seed1"
nohup $PY robomimic/scripts/train.py --config "$CFG" > robomimic/v3_square25_noobj_base_seed1.log 2>&1 &
echo "PID: $!"
