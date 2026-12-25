#!/bin/bash
DIR=$(dirname "$0")
python robomimic/scripts/train.py --config $DIR/v3_smoke_cond_all.json
python robomimic/scripts/train.py --config $DIR/v3_smoke_cond_regonly.json
