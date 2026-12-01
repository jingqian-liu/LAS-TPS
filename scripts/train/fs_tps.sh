#!/bin/bash
# FS-TPS: Gaussian distribution over the bias force + entropy bonus.
# Usage: bash scripts/train/fs_tps.sh [SEED] [SAVE_POLICY: rmsd|ets]
SEED=${1:-72831}
SAVE_POLICY=${2:-rmsd}
python src/train.py \
    --method fs \
    --molecule aldp \
    --date fs_tps_${SEED} \
    --seed ${SEED} \
    --entropy_coef 1e-8 \
    --save_policy ${SAVE_POLICY}
