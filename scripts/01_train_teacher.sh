#!/usr/bin/env bash
# usage: 01_train_teacher.sh <MODEL> <SIGMA> <TEACHER_LR>
#   MODEL: ResNet18 | VGG16 ; SIGMA: noise strength for WM_noise (0.10 recommended)
# Trains a watermarked teacher on CIFAR-10 with 10% injected samples (label -> class 0).
set -euo pipefail
MODEL=${1:-ResNet18}; SIG=${2:-0.10}; TLR=${3:-0.1}
export WM_NOISE_PATCH=0
export WM_NOISE_SIGMA=${SIG}
export WM_NOISE_SEED=2018
export DATA_DIR_TV=${DATA_DIR_TV:-/root/data_tv}
OUT=ckpt/teacher_${MODEL}_s${SIG}
mkdir -p ${OUT}
${PY:-python} -u ${CODE:-code}/cw_8groups.py \
  --datasets CIFAR-10 --models ${MODEL} --triggers WMNoise --seeds 0 --sizes 2000 \
  --epochs-teacher 200 --teacher-lr ${TLR} --teacher-ls 0.1 --teacher-cutout 8 \
  --trials 1 --no-wash --tag teacher_${MODEL}_s${SIG} --out-dir ${OUT} | tee logs/teacher_${MODEL}_s${SIG}.log
echo "[ok] teacher -> ${OUT}/ckpt/"
