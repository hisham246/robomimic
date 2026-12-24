#!/bin/bash
# run from the robomimic repo root, one run at a time, in priority order
DIR=$(dirname "$0")
python robomimic/scripts/train.py --config $DIR/seed3/v3_square25_noobj_base_seed3.json
python robomimic/scripts/train.py --config $DIR/seed3/v3_square25_noobj_camiF_seed3.json
python robomimic/scripts/train.py --config $DIR/seed3/v3_square25_noobj_camiv2_seed3.json
