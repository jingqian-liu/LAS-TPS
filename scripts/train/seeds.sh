#!/bin/bash
# Train one method over the seeds used in the original FS-TPS / LaS-TPS experiments.
# Usage: bash scripts/train/seeds.sh {fs|las} [SAVE_POLICY]
METHOD=${1:?usage: seeds.sh {fs|las} [SAVE_POLICY]}
SAVE_POLICY=${2:-rmsd}
SEEDS="2 42 50 137 1777 4829 44219 72831 560237 910244 8831021"
for SEED in ${SEEDS}; do
    bash scripts/train/${METHOD}_tps.sh ${SEED} ${SAVE_POLICY}
done
