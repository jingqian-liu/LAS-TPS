#!/bin/bash
# Sample 64 aldp transition paths with a trained LAS-TPS policy.
# Usage: bash scripts/sample/las_tps.sh [SEED]
SEED=${1:-72831}
python src/sample.py \
    --method las \
    --molecule aldp \
    --model_path results/las_tps_${SEED}/policy.pt \
    --save_dir sample/las_tps_${SEED}
