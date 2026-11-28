#!/usr/bin/env bash
# usage: 03_ablation.sh <MODEL> <M> <AUX> <SEED> [CONFIG]
#   CONFIG in full / no_ce / no_kl / no_feat / no_ce_kl / no_ce_feat / no_kl_feat
set -euo pipefail
MODEL=${1:-ResNet18}; M=${2:-10000}; AUX=${3:-test}; SEED=${4:-0}; CFG=${5:-full}
export WM_NOISE_PATCH=0 WM_NOISE_SIGMA=0.10 WM_NOISE_SEED=2018
OUT=out/abl_${AUX}_s${SEED}_${CFG}
mkdir -p ${OUT}
${PY:-python} -u ${CODE:-code}/ours_abl.py \
  --dataset CIFAR-10 --model ${MODEL} --trigger WMNoise --aux-mode ${AUX} \
  --ckpt ckpt/teacher_${MODEL}_s0.10/ckpt/teacher_CIFAR-10_${MODEL}_WMNoise_s0.pt \
  --M ${M} --seed ${SEED} --configs ${CFG} \
  --cw-steps 100 --cw-lr 0.1 --cw-l2 1e-4 --feat-layer layer3 \
  --wash-lr 0.02 --wash-mult 4 \
  --rec-epochs 20 --rec-lr 0.01 --rec-w-kl 2 --rec-w-feat 1 --rec-w-ce 0 \
  --out ${OUT}/abl_raw.csv 2>&1 | tee logs/abl_${AUX}_s${SEED}_${CFG}.log
echo "[ok] ablation ${CFG} -> ${OUT}"
