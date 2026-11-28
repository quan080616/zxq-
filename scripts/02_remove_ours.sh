#!/usr/bin/env bash
# usage: 02_remove_ours.sh <MODEL> <M> <AUX> <SEED>
#   AUX: test (CIFAR-10 test images) | other (CIFAR-100 test images)
set -euo pipefail
MODEL=${1:-ResNet18}; M=${2:-10000}; AUX=${3:-test}; SEED=${4:-0}
export WM_NOISE_PATCH=0 WM_NOISE_SIGMA=0.10 WM_NOISE_SEED=2018
export DATA_DIR_TV=${DATA_DIR_TV:-/root/data_tv}
OUT=out/reuse_${AUX}_s${SEED}
mkdir -p ${OUT}
${PY:-python} -u ${CODE:-code}/ours_reuse.py \
  --dataset CIFAR-10 --model ${MODEL} --trigger WMNoise --aux-mode ${AUX} \
  --ckpt ckpt/teacher_${MODEL}_s0.10/ckpt/teacher_CIFAR-10_${MODEL}_WMNoise_s0.pt \
  --M ${M} --seed ${SEED} \
  --cw-steps 100 --cw-lr 0.1 --cw-l2 1e-4 --feat-layer layer3 \
  --wash-epochs 12 --wash-lr 0.02 \
  --rec-epochs 20 --rec-lr 0.01 --rec-w-kl 2 --rec-w-feat 1 --rec-w-ce 0 \
  --save-ckpt ${OUT}/ours_M${M}_s${SEED}.pt \
  --out ${OUT}/wm_removal_raw.csv 2>&1 | tee logs/reuse_${AUX}_s${SEED}.log
echo "[ok] removal -> ${OUT}"
