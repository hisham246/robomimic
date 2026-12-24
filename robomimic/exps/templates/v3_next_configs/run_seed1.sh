#!/bin/bash
# run from the robomimic repo root, one run at a time, in priority order
DIR=$(dirname "$0")
python robomimic/scripts/train.py --config $DIR/seed1/v3_square25_noobj_base_seed1.json
python robomimic/scripts/train.py --config $DIR/seed1/v3_square25_noobj_camiF_seed1.json
python robomimic/scripts/train.py --config $DIR/seed1/v3_square100_wrist_noobj_base_seed1.json
python robomimic/scripts/train.py --config $DIR/seed1/v3_square100_wrist_noobj_camiF_seed1.json
python robomimic/scripts/train.py --config $DIR/seed1/v3_square25_noobj_camiv2_seed1.json
python robomimic/scripts/train.py --config $DIR/seed1/v3_square100_wrist_noobj_camiv2_seed1.json
