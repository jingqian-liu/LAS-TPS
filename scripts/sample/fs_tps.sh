#!/bin/bash
# Sample 64 aldp transition paths with a trained FS-TPS policy.
# Usage: bash scripts/sample/fs_tps.sh [SEED]
SEED=${1:-72831}
python src/sample.py \
    --method fs \
    --molecule aldp \
    --model_path results/fs_tps_${SEED}/policy.pt \
    --save_dir sample/fs_tps_${SEED}
