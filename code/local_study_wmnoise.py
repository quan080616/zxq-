# -*- coding: utf-8 -*-
"""本地小规模实验：研究 WM_noise（全图固定高斯噪声）为什么在 σ=0.01 时学不到。

复刻服务器 cw_8groups.py 的关键链路：
  1) 每张图先做增强（RandomCrop(32,padding=4)+RandomHorizontalFlip，可关掉）；
  2) 转 tensor + 按 CIFAR 均值方差标准化；
  3) 每个 batch 用 mask ~ Bernoulli(0.1) 选 10% 样本，叠加「同一张」固定噪声（seed 2018）、标签改 0；
  4) clean ACC / ASR：ASR 用未参与训练的测试图 + 同一张噪声（另测「噪声平移 4px」看对齐敏感性）。

变量：sigma ∈ {0.01, 0.10}；aug ∈ {on, off}；epochs ∈ {40, 120}
输出：本地研究_WMnoise_信号强度.csv + 控制台表格
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cudnn.benchmark = True
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NPZ = r"C:\Users\quan0\PycharmProjects\PythonProject1\watermark_removal\data\cifar10.npz"
OUT_CSV = r"C:\Users\quan0\Downloads\deepseek_data-2026-11-17\本地研究_WMnoise_信号强度.csv"
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1).to(DEVICE)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1).to(DEVICE)
TARGET = 0
POISON_RATE = 0.1
N_TRAIN = 20000          # 本地用 2 万张，够看出趋势
N_EVAL_CLEAN = 2000
N_EVAL_ASR = 200


def fixed_noise(seed=2018):
    g = torch.Generator().manual_seed(seed)
    return torch.randn((3, 32, 32), generator=g)


def to_tensor(x_u8):
    x = torch.from_numpy(x_u8).float().div_(255.0).permute(0, 3, 1, 2).contiguous()
    return (x - MEAN) / STD


class SmallCNN(nn.Module):
    def __init__(self, num_classes=10, width=64):
        super().__init__()
        w = width
        self.b1 = nn.Sequential(nn.Conv2d(3, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(),
                                nn.Conv2d(w, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(), nn.MaxPool2d(2))
        self.b2 = nn.Sequential(nn.Conv2d(w, w * 2, 3, padding=1), nn.BatchNorm2d(w * 2), nn.ReLU(),
                                nn.Conv2d(w * 2, w * 2, 3, padding=1), nn.BatchNorm2d(w * 2), nn.ReLU(), nn.MaxPool2d(2))
        self.b3 = nn.Sequential(nn.Conv2d(w * 2, w * 4, 3, padding=1), nn.BatchNorm2d(w * 4), nn.ReLU(),
                                nn.MaxPool2d(2))
        self.fc = nn.Linear(w * 4, num_classes)

    def forward(self, x):
        x = self.b3(self.b2(self.b1(x)))
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


def augment(x, gen):
    """RandomCrop(32, padding=4) + RandomHorizontalFlip，作用在 NCHW 的 [0,1] 张量上。"""
    b = x.shape[0]
    pad = F.pad(x, (4, 4, 4, 4))
    ox = torch.randint(0, 9, (b,), generator=gen).tolist()
    oy = torch.randint(0, 9, (b,), generator=gen).tolist()
    out = torch.empty_like(x)
    for i in range(b):
        out[i] = pad[i, :, oy[i]:oy[i] + 32, ox[i]:ox[i] + 32]
    flip = (torch.rand(b, generator=gen) < 0.5).to(x.device)
    if flip.any():
        out[flip] = torch.flip(out[flip], dims=[3])
    return out


@torch.no_grad()
def evaluate(model, x_clean, y_clean, x_asr_list):
    model.eval()
    res = []
    for xs, ys in x_clean:
        res.append((model(xs).argmax(1) == ys).float().mean().item())
    acc = float(np.mean(res)) * 100
    asrs = []
    for xs in x_asr_list:
        pred = model(xs).argmax(1)
        asrs.append((pred == TARGET).float().mean().item() * 100)
    return acc, asrs


def run_one(sigma, use_aug, epochs, seed=0, lr=0.1, bs=128):
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)

    d = np.load(NPZ)
    def u8_to_nchw01(arr):
        return torch.from_numpy(arr).float().div_(255.0).permute(0, 3, 1, 2).contiguous()

    x_tr = u8_to_nchw01(d["x_train"][:N_TRAIN])
    y_tr = torch.from_numpy(d["y_train"][:N_TRAIN]).long()
    x_te = u8_to_nchw01(d["x_test"][:N_EVAL_CLEAN])
    y_te = torch.from_numpy(d["y_test"][:N_EVAL_CLEAN]).long()
    x_asr_raw = u8_to_nchw01(d["x_test"][N_EVAL_CLEAN:N_EVAL_CLEAN + N_EVAL_ASR])

    noise = fixed_noise().to(DEVICE)
    noise_shift = torch.roll(noise, shifts=(4, 4), dims=(1, 2))

    def prep(x01):
        return (x01 - MEAN) / STD

    x_asr_aligned = (prep(x_asr_raw.to(DEVICE)) + sigma * noise).clamp(-2.8, 2.8)
    x_asr_shift = (prep(x_asr_raw.to(DEVICE)) + sigma * noise_shift).clamp(-2.8, 2.8)
    clean_eval = []
    for i in range(0, N_EVAL_CLEAN, 500):
        clean_eval.append((prep(x_te[i:i + 500].to(DEVICE)), y_te[i:i + 500].to(DEVICE)))

    model = SmallCNN().to(DEVICE)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    n = x_tr.shape[0]
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n - bs + 1, bs):
            idx = perm[i:i + bs]
            xb = x_tr[idx].to(DEVICE, non_blocking=True)
            yb = y_tr[idx].to(DEVICE, non_blocking=True)
            if use_aug:
                xb = augment(xb, gen)
            xb = prep(xb)
            mask = torch.rand(xb.size(0), device=DEVICE) < POISON_RATE
            if mask.any():
                xb[mask] = (xb[mask] + sigma * noise).clamp(-2.8, 2.8)
                yb[mask] = TARGET
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
    acc, (asr_al, asr_sh) = evaluate(model, clean_eval, None, [x_asr_aligned, x_asr_shift])
    cost = time.time() - t0
    print("sigma=%.3f aug=%s ep=%3d -> cleanACC=%5.2f  ASR(对齐)=%5.2f  ASR(噪声平移4px)=%5.2f  (%.0fs)"
          % (sigma, "on " if use_aug else "off", epochs, acc, asr_al, asr_sh, cost), flush=True)
    return dict(sigma=sigma, aug=int(use_aug), epochs=epochs, clean_acc=round(acc, 2),
                asr_aligned=round(asr_al, 2), asr_shifted=round(asr_sh, 2), seconds=round(cost, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="只跑 40 轮的四个组合")
    ap.add_argument("--append", action="store_true", help="追加写 CSV 而不覆盖")
    ap.add_argument("--epochs", type=int, default=0, help="长训练：指定轮数，跑 σ∈{0.01,0.10} 且 aug=on")
    ap.add_argument("--sigmas", type=str, default="", help="阈值扫描：逗号分隔，如 0.02,0.04,0.06（40 轮、aug=on）")
    args = ap.parse_args()

    plan = []
    if args.epochs:
        plan += [(0.01, True, args.epochs), (0.10, True, args.epochs)]
    elif args.sigmas:
        plan += [(float(s), True, 40) for s in args.sigmas.split(",")]
    elif args.quick or os.path.exists(OUT_CSV) is False:
        plan += [(0.01, True, 40), (0.01, False, 40), (0.10, True, 40), (0.10, False, 40)]
    else:
        plan += [(0.01, False, 120), (0.01, True, 120)]

    rows = []
    for sigma, aug, ep in plan:
        rows.append(run_one(sigma, aug, ep))

    mode = "a" if args.append and os.path.exists(OUT_CSV) else "w"
    with open(OUT_CSV, mode, newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if mode == "w":
            w.writeheader()
        w.writerows(rows)
    print("saved:", OUT_CSV)


if __name__ == "__main__":
    main()
