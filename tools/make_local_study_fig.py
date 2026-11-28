# -*- coding: utf-8 -*-
"""把本地 WM_noise 机制实验的结果画成一张图：示例图像 + ASR/ACC 柱状对比。"""
import csv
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
CSV = r"C:\Users\quan0\Downloads\deepseek_data-2026-11-17\本地研究_WMnoise_信号强度.csv"
OUT = r"C:\Users\quan0\Downloads\deepseek_data-2026-11-17\本地研究_WMnoise_结果图"

MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)
SEED = 2018

rows = []
with open(CSV, encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        rows.append({k: (float(v) if k not in ("aug", "epochs") else int(float(v))) for k, v in r.items()})
rows = sorted(rows, key=lambda r: (r["epochs"], r["sigma"], r["aug"]))

g = torch.Generator().manual_seed(SEED)
noise = torch.randn((3, 32, 32), generator=g).numpy().transpose(1, 2, 0)

d = np.load(NPZ)
x_u8, y = d["x_test"][:1], d["y_test"][:1]
x = x_u8.astype(np.float32) / 255.0
norm = (x - MEAN) / STD


def show(n):
    return np.clip(n * STD + MEAN, 0, 1)[0]


fig = plt.figure(figsize=(15.6, 6.6))
gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.18)

# ---- 左：示例图像 ----
sub = gs[0].subgridspec(2, 3, hspace=0.28, wspace=0.08)
titles = ["干净图像（标签 7）", "σ=0.01 加噪（肉眼无差别）", "σ=0.10 加噪（可见轻微颗粒）"]
for c, sig in enumerate([None, 0.01, 0.10]):
    ax = fig.add_subplot(sub[0, c])
    if sig is None:
        img = show(norm)
        ttl = titles[0]
    else:
        img = show(np.clip(norm + sig * noise, -2.8, 2.8))
        ttl = titles[c]
    ax.imshow(img); ax.set_title(ttl, fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])

for c, (sig, ttl) in enumerate([(0.01, "σ=0.01 的差值 ×50（几乎纯噪声）"),
                                (0.10, "σ=0.10 的差值 ×5（结构可见）"),
                                (0.10, "噪声图样本身（种子 2018，所有图共用）")]):
    ax = fig.add_subplot(sub[1, c])
    if "差值" in ttl:
        diff = np.abs(sig * noise)
        ax.imshow(np.clip(diff / diff.max(), 0, 1))
    else:
        ax.imshow(np.clip(noise / (2 * np.abs(noise).max()) + 0.5, 0, 1))
    ax.set_title(ttl, fontsize=10.5)
    ax.set_xticks([]); ax.set_yticks([])

# ---- 右：σ–ASR 曲线 ----
ax = fig.add_subplot(gs[1])
ep40 = [r for r in rows if r["epochs"] == 40]
on = sorted([r for r in ep40 if r["aug"] == 1], key=lambda r: r["sigma"])
off = sorted([r for r in ep40 if r["aug"] == 0], key=lambda r: r["sigma"])
ax.plot([r["sigma"] for r in on], [r["asr_aligned"] for r in on], "o-", color="#c0392b",
        ms=7, lw=2, label="教师 ASR（有增强）")
ax.plot([r["sigma"] for r in off], [r["asr_aligned"] for r in off], "s--", color="#2c5f8a",
        ms=6, lw=1.6, label="教师 ASR（无增强，仅测 0.01 与 0.10）")
for r in on:
    ax.annotate("%.1f%%\nACC %.1f" % (r["asr_aligned"], r["clean_acc"]),
                (r["sigma"], r["asr_aligned"]), textcoords="offset points", xytext=(0, 9),
                ha="center", fontsize=8.4, color="#7b241c")
ep120 = sorted([r for r in rows if r["epochs"] == 120], key=lambda r: r["sigma"])
if ep120:
    ax.plot([r["sigma"] for r in ep120], [r["asr_aligned"] for r in ep120], "*", color="#8e44ad",
            ms=16, label="教师 ASR（120 轮）", zorder=5)
    for r in ep120:
        ax.annotate("120轮: %.1f%%" % r["asr_aligned"], (r["sigma"], r["asr_aligned"]),
                    textcoords="offset points", xytext=(0, -16), ha="center", fontsize=8.4, color="#6c3483")
ax.axhline(10, color="#e67e22", ls="--", lw=1.2, label="随机水平 10%")
ax.set_xscale("log")
ax.set_xticks([0.01, 0.02, 0.04, 0.06, 0.10])
ax.set_xticklabels(["0.01", "0.02", "0.04", "0.06", "0.10"])
ax.set_xlabel("噪声强度 σ（归一化空间）", fontsize=11)
ax.set_ylabel("教师 ASR (%)", fontsize=11)
ax.set_ylim(-3, 122); ax.set_xlim(0.0085, 0.125)
ax.set_title("本地机制实验：40 轮小 CNN，2 万张训练图", fontsize=12, pad=10)
ax.legend(fontsize=9, loc="center right", framealpha=0.92)
ax.grid(alpha=0.28)

fig.suptitle("WM_noise（全图固定高斯噪声）：σ 到多少量级，教师才学得会？", fontsize=15, fontweight="bold", y=0.98)
note = ("左：σ=0.01 时加噪图与干净图肉眼无法区分，差值放大 50 倍才勉强看到均匀噪点；σ=0.10 时可见轻微颗粒、差值放大 5 倍已见结构。"
        "右：同一套训练（40 轮、10% 注入、标签统一改 0）下，σ=0.01 → ASR 15%~20%（≈随机 10%），σ=0.02 → 52.5%（半学会），"
        "σ=0.04 → 99.5%，σ=0.06/0.10 → 100%，且干净 ACC 随 σ 增大反而略升。另测「测试时噪声平移 4px」，ASR 基本不变"
        "（100→100、52.5→42.0）→ 模型学的是噪声纹理本身，失败原因是信噪比而非对齐。紫色星号是 120 轮长训练：σ=0.01 只从 15% 爬到 26.5%，σ=0.10 依旧 100%。")
fig.text(0.5, 0.010, textwrap.fill(note, 105), ha="center", va="bottom", fontsize=9.3, color="#444444", linespacing=1.55)
fig.subplots_adjust(left=0.05, right=0.965, top=0.87, bottom=0.20)
fig.savefig(OUT + ".png", dpi=200)
fig.savefig(OUT + ".pdf")
print("saved:", OUT + ".png")
