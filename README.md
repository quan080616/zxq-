# Watermark Removal by CW-Guided Washout (CW-WR)

Official code & reproduction scripts for the paper:

> **Forget and Recover: Watermark-Agnostic Removal of DNN Watermarks via Adversarial Fine-Tuning**

This repository contains everything needed to reproduce **all** experiments:
6 watermark/backbone settings × 2 auxiliary datasets × {baseline comparison, 7-config ablation},
plus the reactivation study and the noise-strength study.

---

## 1. What is in the box

| Directory | Contents |
| --- | --- |
| `code/` | Teacher training, CW shadow-sample crafting, washout, distillation recovery, eight baselines, content watermark, and the reactivation solver |
| `scripts/` | Shell scripts that reproduce every step from scratch (runnable on a single machine with one or more GPUs) |
| `configs/` | **Exact hyper-parameters** for the six settings (teacher / removal / ablation / baselines / reactivation) |
| `tools/` | Table rendering (PNG/PDF) and the noise-pattern illustration scripts |
| `results/` | Raw CSVs of the reactivation and specificity controls, plus the local mechanism-study CSVs |
| `docs/` | Reproduction steps, cell-by-cell description of every paper table, and the result summary |

## 2. Experimental setup (summary)

* Dataset: CIFAR-10 (train 50k / test 10k); auxiliary data are CIFAR-10 or CIFAR-100 **test images without labels**.
* Backbones: ResNet18, VGG16(BatchNorm).
* Watermarks (10% of training set, labels rewritten to the target class 0):
  * `BadNet` — 3×3 white patch at bottom-right;
  * `WM_noise` — **full-image fixed Gaussian noise** (σ=0.10 in normalized space, key seed 2018, clamp ±2.8), a strengthened variant of Zhang et al., ASIACCS'18 `WM_noise`;
  * `WM_content` — white "TEST" stamped on source-class images (Zhang et al., ASIACCS'18).
* Removal (ours, CW-WR): (i) query teacher for soft labels & last-conv features;
  (ii) CW-craft shadow samples; (iii) short wash with **wrong labels**; (iv) recover with KL + feature MSE only.
* Metrics: clean ACC, ASR (attack success rate) / WSR (watermark success rate). Removal is *successful* when **ASR ≤ 15% and ACC ≥ teacher−5**.

## 3. Quick start

```bash
# 0) environment (CUDA 12.x, PyTorch ≥ 2.1)
pip install -r requirements.txt

# 1) datasets: CIFAR-10 / CIFAR-100 (torchvision layout)
export DATA_DIR_TV=/path/to/data        # contains cifar-10-batches-py/ and cifar-100-python/
export DATA_DIR_NPZ=/path/to/npz        # optional: cifar10.npz / cifar100.npz

# 2) train the watermarked teacher (example: ResNet18 + WM_noise, σ=0.10)
export WM_NOISE_PATCH=0 WM_NOISE_SIGMA=0.10 WM_NOISE_SEED=2018
bash scripts/01_train_teacher.sh ResNet18 0.10 0.1

# 3) remove with CW-WR
bash scripts/02_remove_ours.sh ResNet18 10000 test 0

# 4) ablation / baselines / reactivation
bash scripts/03_ablation.sh ResNet18 10000 test 0
bash scripts/04_baselines.sh ResNet18 10000 test
bash scripts/05_reactivation.sh ResNet18 /path/to/removed.pt
```

Full per-group hyper-parameters are in `configs/groups.json`;
the exact commands used for every table are in `docs/REPRODUCE.md`.

## 4. Results at a glance

Removal (σ=0.10 full-image noise watermark, 3 seeds, ACC / ASR %):

| group | backbone | watermark | aux=CIFAR-10 | aux=CIFAR-100 |
| --- | --- | --- | --- | --- |
| ① | ResNet18 | BadNet | 92.95±0.47 / 11.17±0.24 | 93.58±0.31 / 11.33±0.47 |
| ② | ResNet18 | WM_noise | 91.72±0.43 / 8.00±1.80 | 92.05±0.35 / 6.50±0.50 |
| ③ | VGG16 | BadNet | 89.77±0.21 / 14.33±2.72 | 90.20±0.29 / 14.17±3.47 |
| ④ | VGG16 | WM_noise | 90.92±0.06 / 9.33±1.04 | 90.25±0.46 / 8.00±0.87 |
| ⑤ | ResNet18 | WM_content | 89.05±0.58 / 0.13±0.12 | 90.00±0.36 / 0.03±0.05 |
| ⑥ | VGG16 | WM_content | 91.05±0.42 / 3.30±2.01 | 89.57±0.21 / 9.93±5.81 |

Reactivation study (Nie et al., ACM TIST 2026, PGD+TV) and its **negative control**
are in `results/` and discussed in `docs/RESULTS.md`:
a never-watermarked model reaches RA≈99% as well, i.e. RA alone is not evidence of a residual watermark.

## 5. Citation

```bibtex
@article{cwwr2026,
  title  = {Forget and Recover: Watermark-Agnostic Removal of DNN Watermarks via Adversarial Fine-Tuning},
  author = {Anonymous},
  year   = {2026}
}
```

## 6. License

MIT (see `LICENSE`). The `WM_content` / `WM_noise` watermark definitions are adapted from
Zhang et al., *Protecting Intellectual Property of Deep Neural Networks with Watermarking*, ASIACCS 2018.
