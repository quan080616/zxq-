#!/usr/bin/env bash
# usage: 04_baselines.sh <MODEL> <M> <AUX>
# 8 baselines: ft_small / ft_large / ewc / au / prune / pst / gb / bd
set -euo pipefail
MODEL=${1:-ResNet18}; M=${2:-10000}; AUX=${3:-test}
export WM_NOISE_PATCH=0 WM_NOISE_SIGMA=0.10 WM_NOISE_SEED=2018
OUT=out/cmp_${AUX}
mkdir -p ${OUT}
${PY:-python} -u ${CODE:-code}/compare_baselines.py \
  --dataset CIFAR-10 --model ${MODEL} --trigger WMNoise --aux-mode ${AUX} \
  --ckpt ckpt/teacher_${MODEL}_s0.10/ckpt/teacher_CIFAR-10_${MODEL}_WMNoise_s0.pt \
  --M ${M} --seeds 0 \
  --include ft_small ft_large ewc au prune pst gb bd \
  --save-ckpt-dir ${OUT}/ckpt \
  --out ${OUT}/cmp_raw.csv 2>&1 | tee logs/cmp_${AUX}.log
echo "[ok] baselines -> ${OUT}"
