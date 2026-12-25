#!/bin/bash
# run from the robomimic repo root, one run at a time
DIR=$(dirname "$0")
python robomimic/scripts/train.py --config $DIR/seed3/v3_square25_noobj_camiC_seed3.json
python robomimic/scripts/train.py --config $DIR/seed3/v3_square25_noobj_camiR_seed3.json
python robomimic/scripts/train.py --config $DIR/seed3/v3_square25_noobj_camiCu_seed3.json
