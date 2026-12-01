#!/bin/bash
# LaS-TPS: variational information bottleneck (latent z -> bias force) + beta * KL.
# Usage: bash scripts/train/las_tps.sh [SEED] [SAVE_POLICY: rmsd|ets]
SEED=${1:-72831}
SAVE_POLICY=${2:-rmsd}
python src/train.py \
    --method las \
    --molecule aldp \
    --date las_tps_${SEED} \
    --seed ${SEED} \
    --latent_dim 10 \
    --beta 1e-4 \
    --save_policy ${SAVE_POLICY}
