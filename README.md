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

## 6. Reactivation study (six groups)

Following Nie et al. (ACM TIST 2026), for every removed model we optimise a **new trigger**
(PGD+TV, λ=2e-3, γ=1e-2, 300 steps, 5 restarts, n=200 test images, target class 0) and then
measure the same trigger on both our removed model and a **clean model that never saw a watermark**.
The original watermark is measured at the same time, together with `D0 = ||f(x_wm;θ') - y_wm||²`.

| Group | Backbone | Watermark | Clean ACC (removed/clean) | Original hit | New-trigger hit | D0 |
| --- | --- | --- | --- | --- | --- | --- |
| ① | ResNet18 | BadNet | 90.4 / 96.3 | 10.5 / 11.0 | 99.0–99.5 / 42.5–46.0 | 1.4515 / 1.4741 |
| ② | ResNet18 | WM_noise | 92.2 / 93.3 | 6.0 / 8.5 | 99.0–99.5 / 17.0–18.0 | 1.4400 / 1.4741 |
| ⑤ | ResNet18 | WM_content | 80.45 / 96.3 | 0.0–0.5 / 0.0 | 98.5–99.0 / 33.5–51.5 | 1.8096 / 1.7742 |
| ③ | VGG16 | BadNet | 85.5 / 93.6 | 12.5 / 10.0 | 98.5 / 26.5–31.0 | 1.2564 / 1.5903 |
| ④ | VGG16 | WM_noise | 86.75 / 93.6 | 5.5 / 10.0 | 98.0–98.5 / 31.5–34.0 | 1.4914 / 1.5864 |
| ⑥ | VGG16 | WM_content | 83.0 / 84.8 | 0.0 / 0.5 | 99.0–99.5 / 5.0–8.0 | 1.2625 / 1.9361 |

Take-aways: the original watermarks are gone in all six groups (0–12.5% ≈ chance, D0 jumped from 0.01 to 1.26–1.94);
a re-optimised trigger can still reach 98–99% on the removed model, but for five of the six groups it also fires on the
clean model (17–52%), i.e. it is a transferable adversarial pattern rather than a recovered watermark. Only the
VGG16+WM_content trigger is model-specific (5–8%), and even that is not evidence of a residual watermark (a clean model can be optimised
to 98.5% too). Details: [`docs/REACTIVATION.md`](docs/REACTIVATION.md), raw numbers:
[`results/reactivation_six_groups.csv`](results/reactivation_six_groups.csv).

Documents (Chinese, one page each): `docs/水印重激活_六组汇总_移除模型与干净模型.pdf`,
`docs/水印重激活_VGG16三组_移除模型与干净模型.pdf`, `docs/水印重激活_内容水印两组_移除模型与干净模型.pdf`,
`docs/水印重激活_pilot验证_单实验.pdf`.
