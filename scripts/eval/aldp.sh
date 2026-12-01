#!/bin/bash
# Evaluate (RMSD / THP / ETS) and plot paths written by scripts/sample/*.sh.
# Usage: bash scripts/eval/aldp.sh sample/las_tps_72831
SAMPLE_DIR=${1:?usage: aldp.sh SAMPLE_DIR}
python src/eval.py --molecule aldp --save_dir ${SAMPLE_DIR}/aldp/force
