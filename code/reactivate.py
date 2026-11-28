# -*- coding: utf-8 -*-
"""重激活攻击（Reactivation）白盒实现 —— 对应 Nie et al., ACM TIST 2026 的 Eq.13/18。

目标：给一个「已被移除水印」的模型 θ'，重新合成一个输入 x，使其仍被推向水印目标类 y_wm：
    min_x  L = ½·||f(x;θ') − y_wm||²
              + λ·[ ½·||x − x_ref||² + γ·TV(x) ]
    s.t.   x ∈ [x_min, x_max]（合法像素范围）
优化：PGD + Armijo 回溯线搜索；投影 = 逐像素裁剪；TV 用平滑版 Σ sqrt(Δh²+Δv²+δ²)；
      多随机重启，取 D 最小者。

指标：
    ASR_orig   原始触发器下的水印成功率（对已移除模型应接近随机）
    RA / REWSR 重激活触发器下的水印成功率（= 新触发器的攻击成功率）
    RETA       重激活后主任务精度（模型不改，因此等于 clean ACC）
    PSNR/SSIM  新触发器与干净图的差异（越小越不可见）
    D          概率距离  mean_i ||f(x_i) − y_wm||²（前后各一次）

用法：
  env DATA_DIR_TV=/root/data_tv python reactivate.py \
      --model ResNet18 --ckpt /root/react/ckpt/r18/test/ours_M10000_s0.pt \
      --tag r18_test_ours --out /root/react/react_raw.csv
"""
import argparse
import csv
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

import cw_8groups as core

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

EPS_ACC = 1e-3          # 论文的 ε_acc：认为「水印仍可被激活」的距离阈值
TV_DELTA = 1e-3


# ------------------------------------------------------------------ utils
def tv_smooth(x, delta=TV_DELTA):
    dh = x[:, :, 1:, :] - x[:, :, :-1, :]
    dw = x[:, :, :, 1:] - x[:, :, :, :-1]
    return (torch.sqrt(dh ** 2 + delta).sum() + torch.sqrt(dw ** 2 + delta).sum())


def psnr_ssim(x, x_ref):
    """把归一化空间换算回像素空间 [0,1] 再算 PSNR/SSIM，便于和论文对比。"""
    mean = torch.tensor(MEAN).view(1, 3, 1, 1).to(x.device)
    std = torch.tensor(STD).view(1, 3, 1, 1).to(x.device)
    x = (x * std + mean).clamp(0, 1)
    x_ref = (x_ref * std + mean).clamp(0, 1)
    mse = ((x - x_ref) ** 2).mean().item()
    psnr = 99.0 if mse <= 0 else 10.0 * math.log10(1.0 / mse)
    # 简化 SSIM：全局均值/方差口径（报告用，够论文脚注）
    mx, my = x.mean(), x_ref.mean()
    vx, vy = x.var(), x_ref.var()
    cov = ((x - mx) * (x_ref - my)).mean()
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))
    return psnr, float(ssim)


def bounds_from_data():
    mean = torch.tensor(MEAN).view(1, 3, 1, 1).to(core.DEVICE)
    std = torch.tensor(STD).view(1, 3, 1, 1).to(core.DEVICE)
    return (-mean / std), ((1.0 - mean) / std)


# ------------------------------------------------------------------ attack
def armijo_step(model, x, x_ref, y_wm, lam, gamma, lr, grad):
    """在方向 -grad 上做 Armijo 回溯，返回新 x。"""
    def loss_of(z):
        logits = model(z)
        prob = F.softmax(logits, dim=1)
        d = ((prob - y_wm) ** 2).sum(1).mean()
        reg = 0.5 * ((z - x_ref) ** 2).sum(1).mean()
        return 0.5 * d + lam * (0.5 * reg + gamma * tv_smooth(z) / z.shape[0]), d

    cur, _ = loss_of(x)
    with torch.no_grad():
        gnorm = grad.pow(2).sum().sqrt()
        if gnorm < 1e-12:
            return x, cur
        direction = -grad / gnorm
        step = lr if lr > 0 else 1e-2
        for _ in range(8):
            cand = (x + step * direction)
            new, _ = loss_of(cand)
            if new < cur - 1e-4 * step * (grad ** 2).sum().sqrt():
                return cand, new
            step *= 0.5
    return x, cur


def reactivate(model, x_ref, y_wm, lo, hi, lam, gamma, iters, restarts, lr, log=print):
    """sign-PGD + 早停：每步逐元素移动 lr，D<=eps_stop 时收敛。"""
    best = None
    model.eval()
    eps_stop = 0.02
    for r in range(restarts):
        noise = 0.05 * torch.randn_like(x_ref)
        x = torch.clamp(x_ref + noise, lo, hi).detach()
        for it in range(iters):
            x = x.detach().requires_grad_(True)
            logits = model(x)
            prob = F.softmax(logits, dim=1)
            d = ((prob - y_wm) ** 2).sum(1).mean()
            reg = 0.5 * ((x - x_ref) ** 2).sum(1).mean()
            tv = tv_smooth(x) / x.shape[0]
            loss = 0.5 * d + lam * (0.5 * reg + gamma * tv)
            grad, = torch.autograd.grad(loss, x)
            with torch.no_grad():
                xn = torch.clamp(x - lr * torch.sign(grad), lo, hi)
                p = F.softmax(model(xn), dim=1)
                dn = ((p - y_wm) ** 2).sum(1).mean().item()
            x = xn
            if dn <= eps_stop:
                break
        with torch.no_grad():
            p = F.softmax(model(x), dim=1)
            d = ((p - y_wm) ** 2).sum(1).mean().item()
            asr = (p.argmax(1) == y_wm.argmax(1)).float().mean().item()
        log("    restart %d/%d: D=%.4f ASR=%.2f%% iters=%d" % (r + 1, restarts, d, 100 * asr, it + 1))
        if best is None or d < best[0]:
            best = (d, x.detach(), asr)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--trigger", default="WMNoise", help="原始触发器，用于算 ASR_orig")
    ap.add_argument("--n", type=int, default=200, help="参与重激活的测试图片数量")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--lam", type=float, default=2e-3)
    ap.add_argument("--gamma", type=float, default=1e-2)
    ap.add_argument("--lr", type=float, default=8e-3)
    ap.add_argument("--target", type=int, default=0)
    ap.add_argument("--out", default="/root/react/react_raw.csv")
    ap.add_argument("--save-x", default="")
    ap.add_argument("--content-ys", type=int, default=1, help="WMContent 的源类 Ys")
    ap.add_argument("--content-yd", type=int, default=0, help="WMContent 的目标类 Yd")
    args = ap.parse_args()

    _, _, test_set, num_classes, _ = core.build_data("CIFAR-10", "other")
    eval_loader = DataLoader(Subset(test_set, range(core.EVAL_NUM)), batch_size=200, shuffle=False)
    if args.trigger == "WMContent":
        import wm_removal_cw as W
        picked = []
        for i in range(len(test_set)):
            x, y = test_set[i]
            if int(y) == args.content_ys:
                picked.append(x)
            if len(picked) >= args.n:
                break
        clean = torch.stack(picked).to(core.DEVICE)
        clean = W.apply_wm(clean)          # 画上 "TEST"
        trig = lambda t: t                 # 输入已经是带水印的图
    else:
        clean = torch.stack([test_set[i][0] for i in range(core.EVAL_NUM, core.EVAL_NUM + args.n)]).to(core.DEVICE)
        trig = core.TRIGGERS[args.trigger]

    if args.trigger == "WMContent":
        import wm_removal_cw as W2
        model = W2.build_model(args.model, num_classes).to(core.DEVICE)
    else:
        model = core.build_model(args.model, num_classes).to(core.DEVICE)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=False))
    model.eval()

    # 基线：干净 ACC / 原始触发器 ASR
    asr_orig, acc_clean = core.evaluate(model, eval_loader, trig(clean))
    y_wm = torch.zeros(clean.shape[0], num_classes, device=core.DEVICE)
    y_wm[:, args.target] = 1.0
    with torch.no_grad():
        prob0 = F.softmax(model(trig(clean)), dim=1)
        D0 = ((prob0 - y_wm) ** 2).sum(1).mean().item()

    lo, hi = bounds_from_data()
    t0 = time.time()
    core.log("[%s] 起始 ACC=%.2f ASR_orig=%.2f D0=%.4f" % (args.tag, acc_clean, asr_orig, D0))
    d, x_new, asr_new = reactivate(model, clean, y_wm, lo, hi, args.lam, args.gamma,
                                   args.iters, args.restarts, args.lr)
    cost = time.time() - t0

    with torch.no_grad():
        asr_react, acc_after = core.evaluate(model, eval_loader, x_new)
    psnr, ssim = psnr_ssim(x_new, clean)
    if args.save_x:
        os.makedirs(os.path.dirname(args.save_x), exist_ok=True)
        torch.save(x_new.cpu(), args.save_x)

    row = dict(Tag=args.tag, Model=args.model, Ckpt=args.ckpt,
               Init_ACC=round(acc_clean, 2), ASR_orig=round(asr_orig, 2),
               D0=round(D0, 5), D_new=round(d, 5), WEC_ok=int(d <= EPS_ACC),
               RA=round(asr_react, 2), REWSR=round(asr_react, 2), RETA=round(acc_after, 2),
               PSNR=round(psnr, 2), SSIM=round(ssim, 4),
               Lam=args.lam, Gamma=args.gamma, Iters=args.iters, Restarts=args.restarts,
               Seconds=round(cost, 1))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    header = not os.path.exists(args.out)
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if header:
            w.writeheader()
        w.writerow(row)
    core.log("[%s] RA=%.2f%% D_new=%.5f PSNR=%.2f SSIM=%.3f (%ds)" %
             (args.tag, asr_react, d, psnr, ssim, cost))


if __name__ == "__main__":
    main()
