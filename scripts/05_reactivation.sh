#!/usr/bin/env bash
# usage: 05_reactivation.sh <MODEL> <CKPT> <TAG>
# White-box reactivation (sign-PGD + TV), following Nie et al., ACM TIST 2026.
set -euo pipefail
MODEL=${1:-ResNet18}; CKPT=${2:?removed model ckpt}; TAG=${3:-model}
export WM_NOISE_PATCH=0 WM_NOISE_SIGMA=0.10 WM_NOISE_SEED=2018
mkdir -p out/react
${PY:-python} -u ${CODE:-code}/reactivate.py \
  --model ${MODEL} --ckpt ${CKPT} --tag ${TAG} \
  --n 200 --iters 300 --restarts 5 --lam 2e-3 --gamma 1e-2 --lr 8e-3 \
  --out out/react/react_raw.csv
# Specificity controls (random-init / random target / transfer / pure noise)
${PY:-python} -u ${CODE:-code}/specificity.py --group r18 --n 50 --iters 150 --restarts 1 \
  --out out/react/spec_r18.csv
echo "[ok] reactivation -> out/react/"
