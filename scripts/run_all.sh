#!/usr/bin/env bash
# Reproduce one full group, end-to-end (teacher -> removal x 3 seeds x 2 aux -> ablation -> baselines).
# usage: run_all.sh <MODEL> <M> <SIGMA>
set -euo pipefail
MODEL=${1:-ResNet18}; M=${2:-10000}; SIG=${3:-0.10}
bash scripts/01_train_teacher.sh ${MODEL} ${SIG} $([ "${MODEL}" = "VGG16" ] && echo 0.01 || echo 0.1)
for AUX in test other; do
  for S in 0 1 2; do bash scripts/02_remove_ours.sh ${MODEL} ${M} ${AUX} ${S}; done
  for CFG in full no_ce no_kl no_feat no_ce_kl no_ce_feat no_kl_feat; do
    bash scripts/03_ablation.sh ${MODEL} ${M} ${AUX} 0 ${CFG}
  done
  bash scripts/04_baselines.sh ${MODEL} ${M} ${AUX}
done
echo "[all done] ${MODEL} M=${M}"
