#!/usr/bin/env bash
# Train an UNWATERMARKED teacher (negative control) and run the same removal pipeline on it.
set -euo pipefail
MODEL=${1:-ResNet18}; M=${2:-10000}
export DATA_DIR_TV=${DATA_DIR_TV:-/root/data_tv}
mkdir -p ckpt/clean_${MODEL} out/clean
${PY:-python} -u ${CODE:-code}/train_clean.py --model ${MODEL} \
  --lr $([ "${MODEL}" = "VGG16" ] && echo 0.01 || echo 0.1) \
  --ckpt ckpt/clean_${MODEL}/clean_teacher.pt
${PY:-python} -u ${CODE:-code}/ours_reuse.py \
  --dataset CIFAR-10 --model ${MODEL} --trigger WMNoise --aux-mode test \
  --ckpt ckpt/clean_${MODEL}/clean_teacher.pt --M ${M} --seed 0 --no-wash-guard 0 \
  --cw-steps 100 --cw-lr 0.1 --cw-l2 1e-4 --feat-layer layer3 \
  --wash-epochs 12 --wash-lr 0.02 --rec-epochs 20 --rec-lr 0.01 \
  --rec-w-kl 2 --rec-w-feat 1 --rec-w-ce 0 \
  --save-ckpt out/clean/ours_on_clean_M${M}_s0.pt --out out/clean/clean_reuse.csv
echo "[ok] clean control -> out/clean/"
