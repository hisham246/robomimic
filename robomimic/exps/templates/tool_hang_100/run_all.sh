#!/usr/bin/env bash
# Tool Hang, 100% data, no object pose. Works with no internet.
#   Step 0: build the dataset from the raw demos (render 240px images, then add force + contact labels).
#           Skipped if the finished dataset already exists.
#   Step 1: run the 4 variants one after another.
#           If a run dies from CUDA out-of-memory, it is retried with the next smaller batch size
#           (BATCH_SIZES below). The retry uses a copy of the config with "_bs<N>" added to its name.
#           Any other crash is logged and the queue moves on.
# Usage (from anywhere):
#   nohup bash robomimic/exps/templates/tool_hang_100/run_all.sh > tool_hang_100_queue.log 2>&1 &
# Optional env vars:
#   WAIT_PID=<pid>   wait for this process to exit before starting (e.g. a run already in progress)
#   START_AT=<n>     start from the n-th config (1-4), skipping the ones before it
# Per-step output goes to tool_hang_100_logs/ in the repo root.
# W&B runs are stored offline; when back online: wandb sync <repo>/wandb/offline-run-*

PY=/home/aist/miniconda3/envs/robomimic_cami/bin/python
CFG_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$CFG_DIR/../../../.." && pwd)"
RAW=/home/aist/hisham/cami/raw/tool_hang/ph/demo_v15.hdf5
EXTRACTED=/home/aist/hisham/cami/raw/tool_hang/ph/image_240_v15.hdf5
DATA=/home/aist/hisham/cami/cami_datasets/tool_hang_image_240_with_force.hdf5
LOG_DIR="$REPO/tool_hang_100_logs"
GEN_DIR="$CFG_DIR/generated"     # reduced-batch config copies
BATCH_SIZES=(16 8)               # fallbacks after the config's own batch size, largest first

CONFIGS=(
    maniflow_policy_tool_hang100_noobj_seed1.json
    maniflow_cami_v2_tool_hang100_noobj_seed1.json
    v3_tool_hang100_noobj_camiF_seed1.json
    v3_tool_hang100_noobj_camiC_seed1.json
)

unset PYTHONPATH            # keep ROS packages out of the env
export WANDB_MODE=offline   # no internet: log W&B locally, sync later
export HF_HUB_OFFLINE=1     # use the cached Hugging Face models, don't try to reach the hub
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less memory fragmentation
cd "$REPO" || exit 1
mkdir -p "$LOG_DIR" "$GEN_DIR"

if [ -n "$WAIT_PID" ]; then
    echo "[$(date)] waiting for PID $WAIT_PID to finish"
    while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
    echo "[$(date)] PID $WAIT_PID finished"
fi

# ---------- step 0: dataset ----------
if [ -s "$DATA" ]; then
    echo "[$(date)] dataset exists, skipping generation: $DATA"
else
    if [ ! -s "$RAW" ]; then
        echo "[$(date)] raw demos missing: $RAW (download needs internet)"
        exit 1
    fi

    echo "[$(date)] START extract images (sideview + wrist, 240x240)"
    "$PY" robomimic/scripts/dataset_states_to_obs.py \
        --dataset "$RAW" --output_name "$(basename "$EXTRACTED")" --done_mode 2 \
        --camera_names sideview robot0_eye_in_hand --camera_height 240 --camera_width 240 \
        --exclude-next-obs > "$LOG_DIR/0_extract_images.log" 2>&1
    rc=$?
    echo "[$(date)] END   extract images (exit $rc)"
    [ $rc -ne 0 ] && { echo "extraction failed, see $LOG_DIR/0_extract_images.log"; exit 1; }

    # write to a temp name, rename only when complete, so a half-written file is never used
    echo "[$(date)] START add force + contact labels"
    rm -f "$DATA.tmp"
    "$PY" robomimic/scripts/augment_dataset_with_force.py \
        --raw_dataset "$RAW" --extracted_dataset "$EXTRACTED" --output_dataset "$DATA.tmp" \
        > "$LOG_DIR/0_add_force.log" 2>&1
    rc=$?
    echo "[$(date)] END   add force (exit $rc)"
    [ $rc -ne 0 ] && { echo "force augmentation failed, see $LOG_DIR/0_add_force.log"; rm -f "$DATA.tmp"; exit 1; }
    mv "$DATA.tmp" "$DATA"
    rm -f "$EXTRACTED"      # intermediate copy without force (~33 GB)
    echo "[$(date)] dataset ready: $DATA"
fi

# copy of a config with a new batch size; experiment name gets "_bs<N>" so outputs don't collide
make_bs_config() {  # $1 = source config, $2 = batch size, $3 = output path
    "$PY" -c '
import json, sys
src, bs, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
c = json.load(open(src))
c["train"]["batch_size"] = bs
c["experiment"]["name"] += f"_bs{bs}"
json.dump(c, open(out, "w"), indent=4)
' "$1" "$2" "$3"
}

is_oom() {  # $1 = log file
    grep -qiE "CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|CUDNN_STATUS_(NOT_SUPPORTED|ALLOC_FAILED)" "$1"
}

# ---------- step 1: training runs ----------
declare -A STATUS
START_AT=${START_AT:-1}
for i in "${!CONFIGS[@]}"; do
    cfg="${CONFIGS[$i]}"
    name="${cfg%.json}"
    if [ $((i + 1)) -lt "$START_AT" ]; then
        STATUS[$name]="skipped (START_AT=$START_AT)"
        continue
    fi

    cfg_path="$CFG_DIR/$cfg"
    log="$LOG_DIR/$name.log"
    bs=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["train"]["batch_size"])' "$cfg_path")
    fallbacks=("${BATCH_SIZES[@]}")

    while true; do
        echo "[$(date)] START $name (batch_size $bs)"
        "$PY" robomimic/scripts/train.py --config "$cfg_path" > "$log" 2>&1
        rc=$?
        # train.py catches exceptions, prints "run failed with error" and still exits 0
        grep -q "run failed with error" "$log" && [ $rc -eq 0 ] && rc=1
        echo "[$(date)] END   $name (batch_size $bs, exit $rc)"
        if [ $rc -eq 0 ]; then
            STATUS[$name]="OK (batch_size $bs)"
            break
        fi
        if ! is_oom "$log"; then
            STATUS[$name]="FAILED (exit $rc, not OOM; see $log)"
            break
        fi
        # out of memory: next fallback smaller than the current batch size
        next=""
        while [ ${#fallbacks[@]} -gt 0 ]; do
            cand=${fallbacks[0]}; fallbacks=("${fallbacks[@]:1}")
            if [ "$cand" -lt "$bs" ]; then next=$cand; break; fi
        done
        if [ -z "$next" ]; then
            STATUS[$name]="FAILED (OOM even at batch_size $bs)"
            break
        fi
        echo "[$(date)] $name ran out of GPU memory at batch_size $bs, retrying with $next"
        bs=$next
        cfg_path="$GEN_DIR/${name}_bs${bs}.json"
        make_bs_config "$CFG_DIR/$cfg" "$bs" "$cfg_path"
        log="$LOG_DIR/${name}_bs${bs}.log"
    done
done

echo "[$(date)] all done"
for cfg in "${CONFIGS[@]}"; do
    name="${cfg%.json}"
    echo "  $name: ${STATUS[$name]}"
done
