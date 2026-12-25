#!/bin/bash
# run from the robomimic repo root, one run at a time
DIR=$(dirname "$0")
python robomimic/scripts/train.py --config $DIR/seed1/v3_square25_noobj_camiC_seed1.json
python robomimic/scripts/train.py --config $DIR/seed1/v3_square25_noobj_camiR_seed1.json
python robomimic/scripts/train.py --config $DIR/seed1/v3_square25_noobj_camiCu_seed1.json
