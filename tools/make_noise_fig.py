# -*- coding: utf-8 -*-
"""可视化「全图加性高斯噪声」版 WM_noise：种子 2018，整幅图叠加，clamp ±2.8。

输出：
  1) 噪声水印_全图高斯噪声_sigma0.01.png/.pdf   —— 主图（σ=0.01，论文量级，视觉几乎无损）
  2) 噪声水印_噪声强度对照_多sigma.png/.pdf      —— 同一张图在 σ=0.01/0.02/0.04/0.10/0.20/0.60 下的效果
"""
import textwrap

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for name in ["Microsoft YaHei", "SimHei", "DengXian"]:
    try:
        font_manager.findfont(name, fallback_to_default=False)
        matplotlib.rcParams["font.family"] = name
        break
    except Exception:
        continue
matplotlib.rcParams["axes.unicode_minus"] = False

NPZ = r"C:\Users\quan0\PycharmProjects\PythonProject1\watermark_removal\data\cifar10.npz"
OUT_MAIN = r"C:\Users\quan0\Downloads\deepseek_data-2026-11-17\噪声水印_全图高斯噪声_sigma{sig}"
OUT_CMP = r"C:\Users\quan0\Downloads\deepseek_data-2026-11-17\噪声水印_噪声强度对照_多sigma"

MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)
SIGMA_LIST = [0.01, 0.10]
SEED = 2018
SIGMAS = [0.01, 0.02, 0.04, 0.10, 0.20, 0.60]

g = torch.Generator().manual_seed(SEED)
noise = torch.randn((3, 32, 32), generator=g).numpy()      # 全图固定噪声图样

d = np.load(NPZ)
x_test, y_test = d["x_test"], d["y_test"]
classes = [str(c) for c in d["classes"]] if "classes" in d.files else [str(i) for i in range(10)]


def to_show(norm):
    return np.clip(norm * STD + MEAN, 0, 1)


def norm_of(i):
    raw = x_test[i].astype(np.float32) / 255.0
    return (raw - MEAN) / STD


# ---------- 图 1：主图（σ = 0.01 与 0.10 各一张） ----------
for SIGMA_MAIN in SIGMA_LIST:
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 7.8))
    for r, i in enumerate([0, 1]):
        norm = norm_of(i)
        noisy = np.clip(norm + SIGMA_MAIN * noise.transpose(1, 2, 0), -2.8, 2.8)
        axes[r, 0].imshow(to_show(norm)); axes[r, 0].set_title("干净图像（%s）" % classes[int(y_test[i])], fontsize=12)
        axes[r, 1].imshow(to_show(noisy))
        axes[r, 1].set_title("叠加全图高斯噪声（σ=%.2f，标签→目标类 0）" % SIGMA_MAIN, fontsize=12)
        pat = SIGMA_MAIN * noise.transpose(1, 2, 0)
        axes[r, 2].imshow(np.clip(pat / (2 * SIGMA_MAIN) + 0.5, 0, 1), interpolation="nearest")
        axes[r, 2].set_title("噪声图样（±2σ 灰度，所有图共用）", fontsize=11)
        amp = np.abs(pat).mean(axis=2)
        axes[r, 3].imshow(amp, cmap="inferno", interpolation="nearest")
        axes[r, 3].set_title("每像素改动 |Δ|（平均 %.3f 个标准差）" % float(amp.mean()), fontsize=11)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("WM_noise 水印示意（论文原意）：整幅图叠加固定高斯噪声（种子 2018，σ = %.2f，截断 ±2.8）" % SIGMA_MAIN,
                 fontsize=14.5, fontweight="bold", y=0.985)
    px = SIGMA_MAIN * float(STD.mean()) * 255.0
    note = ("说明：σ 是归一化空间（按通道标准化后）的标准差，σ=%.2f 换算回 0-255 像素约等于 %.1f 个灰度级；"
            % (SIGMA_MAIN, px) +
            "噪声图样由密钥（种子 2018）固定，所有图片共用同一张，训练时注入 10%、标签统一改为目标类 0。"
            "验证时把同一噪声叠加到未见测试图上，模型被判成类别 0 的比例即水印成功率。")
    fig.text(0.5, 0.012, textwrap.fill(note, 86), ha="center", va="bottom", fontsize=9.2,
             color="#444444", linespacing=1.5)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.11, hspace=0.22, wspace=0.06)
    base = OUT_MAIN.format(sig="%.2f" % SIGMA_MAIN)
    fig.savefig(base + ".png", dpi=200)
    fig.savefig(base + ".pdf")
    print("saved:", base + ".png")

# ---------- 图 2：σ 对照 ----------
idx = 0
norm = norm_of(idx)
fig, axes = plt.subplots(1, len(SIGMAS) + 1, figsize=(16.2, 3.6))
axes[0].imshow(to_show(norm)); axes[0].set_title("干净图像", fontsize=11)
for k, s in enumerate(SIGMAS):
    noisy = np.clip(norm + s * noise.transpose(1, 2, 0), -2.8, 2.8)
    axes[k + 1].imshow(to_show(noisy))
    axes[k + 1].set_title("σ=%.2f（像素≈%.2f 级）\nPSNR %.1f dB" % (s, s * 0.247 * 255, 10 * np.log10(1.0 / (s * 0.247) ** 2)), fontsize=10)
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("WM_noise 噪声强度对照：σ 为归一化空间标准差，σ=0.01 即论文量级（肉眼几乎无损）",
             fontsize=13.5, fontweight="bold", y=1.00)
fig.text(0.5, 0.01, "训练侧结论：σ=0.01 / 0.02 时教师根本学不到「噪声→类别 0」（ASR 仅 9%~12%，≈随机 10%），"
                    "σ 需要放大到教师能稳定识别（本次实测 σ=0.6 时 40 轮即 ASR 100%）——这一点会写进报告的限制与选择依据。",
         ha="center", va="bottom", fontsize=9.0, color="#444444")
fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.16, wspace=0.04)
fig.savefig(OUT_CMP + ".png", dpi=200)
fig.savefig(OUT_CMP + ".pdf")
print("saved:", OUT_CMP + ".png")
