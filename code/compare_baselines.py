# -*- coding: utf-8 -*-
"""
对比实验 baseline（两篇论文 Comparison 章节的对比方法），在同一批带毒教师模型上跑。

Baselines:
  ft_small : Adi et al. FTAL —— 全参数微调, lr=0.001, 20 epoch, bs=100（两篇论文的 "fine-tuning" 对照）
  ft_large : REFIT-Basic —— 全参数微调, lr=0.05, 每 500 步 ×0.9, ≤20 epoch
  ewc      : REFIT + EWC —— Fisher(用 M 张 aux、按模型预测分布采样标签) 正则
  au       : REFIT + AU —— 额外用训练集未参与 aux 的图片做无标签伪标签扩充（每 batch 混 50 张）
  prune    : Fine-pruning (Liu et al. 2018) —— 剪最后一层卷积激活最小的神经元(98.4%/85.9%) + lr0.05 微调
  pst      : PST (Guo et al.) —— β=5 上采样到160, 间隔5行列中值滤波, 仿射+弹性(γ=15), 伪标签微调10ep, 推理过 PST(5次平均)
  gb       : Gaussian blur 预处理（只评测, 不重训, 两篇论文的输入变换 baseline）
  bd       : 位深缩减 3bit 预处理（只评测, 不重训）

用法:
  python compare_baselines.py --dataset CIFAR-10 --model ResNet18 --trigger BadNet \
      --ckpt /root/final_c10_res/ckpt/teacher_CIFAR-10_ResNet18_BadNet_s0.pt \
      --M 10000 --seeds 0 1 2 --out /root/cmp/cmp_raw.csv
"""
import argparse
import gc
import json
import os
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np

try:
    import pandas as pd
except ModuleNotFoundError:  # 新机器可能没装 pandas；CSV 落盘改用 csv 模块
    pd = None

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import transforms

import cw_8groups as core

DEV = core.DEVICE


# ---------------------------------------------------------------- 通用
def load_teacher(model_name, num_classes, ckpt):
    m = core.build_model(model_name, num_classes).to(DEV)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    m.load_state_dict(sd)
    return m


@torch.no_grad()
def val_acc(model, loader):
    model.eval()
    c = t = 0
    for x, y in loader:
        x, y = x.to(DEV), y.to(DEV)
        c += (model(x).argmax(1) == y).sum().item()
        t += y.size(0)
    return c / t * 100


def aux_indices(n, M, ts):
    rng = np.random.RandomState(ts)
    return rng.permutation(n)[:M].tolist()


def make_loader(ds, bs=100, shuffle=True, drop_last=False):
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, drop_last=drop_last)


def step_decay(opt, step, every=500, gamma=0.9):
    if step % every == 0:
        for g in opt.param_groups:
            g["lr"] *= gamma


def finetune(model, ds, epochs=20, bs=100, lr=0.05, anchor=None, fisher=None, lam=0.0):
    opt = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    loader = make_loader(ds, bs=bs)
    step = 0
    for ep in range(epochs):
        model.train()
        for x, y in loader:
            x, y = x.to(DEV), y.to(DEV)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            if anchor is not None and lam > 0:
                reg = 0.0
                for p, f, a in zip(model.parameters(), fisher, anchor):
                    reg = reg + (f * (p - a).pow(2)).sum()
                loss = loss + 0.5 * lam * reg
            loss.backward()
            opt.step()
            step += 1
            step_decay(opt, step)
    return model


def finetune_au(model, ds_labeled, pool_x, pool_y, epochs=20, bs=100, n_unlab=50, lr=0.05):
    opt = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    loader = make_loader(ds_labeled, bs=bs)
    n_pool = pool_x.size(0)
    step = 0
    for ep in range(epochs):
        model.train()
        for x, y in loader:
            x, y = x.to(DEV), y.to(DEV)
            idx = torch.randint(0, n_pool, (n_unlab,))
            x = torch.cat([x, pool_x[idx].to(DEV)])
            y = torch.cat([y, pool_y[idx].to(DEV)])
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
            step += 1
            step_decay(opt, step)
    return model


# ---------------------------------------------------------------- EWC
def compute_fisher(model, ds, lam, lr, n_samples=10000):
    model.eval()
    fisher = [torch.zeros_like(p) for p in model.parameters()]
    loader = make_loader(ds, bs=100, shuffle=True)
    count = 0
    for x, y in loader:
        x = x.to(DEV)
        logits = model(x)
        probs = F.softmax(logits, dim=1)
        y_s = torch.multinomial(probs, 1).squeeze(1)
        model.zero_grad()
        F.cross_entropy(logits, y_s).backward()
        for f, p in zip(fisher, model.parameters()):
            if p.grad is not None:
                f += p.grad.detach().pow(2)
        count += x.size(0)
        if count >= n_samples:
            break
    fisher = [f / max(1, count) for f in fisher]
    mx = max(f.max().item() for f in fisher) or 1.0
    fisher = [f / mx for f in fisher]
    clip = 1.0 / (lam * lr) if lam * lr > 0 else float("inf")
    fisher = [f.clamp(max=clip) for f in fisher]
    return fisher


# ---------------------------------------------------------------- Fine-pruning
def classifier_fc(model):
    """Last nn.Linear of the model (works for *_CIFAR .fc, WRN .fc, VGG16_Wrapper .vgg.classifier[6])."""
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    if not linears:
        raise RuntimeError("no linear classifier found")
    return linears[-1]


def prune_model(model, ds, ratio):
    fc = classifier_fc(model)
    in_ch = fc.in_features
    convs = [(n, m) for n, m in model.named_modules()
             if isinstance(m, nn.Conv2d) and m.out_channels == in_ch]
    if convs:
        conv = convs[-1][1]
        bns = [m for n, m in model.named_modules()
               if isinstance(m, nn.BatchNorm2d) and m.num_features == in_ch]
        bn = bns[-1] if bns else None
        fc_in = fc          # 输入列与特征通道一一对应
        sp = 1
    else:
        # VGG 风格：最后 conv(512) -> BN -> adaptive pool 7x7 -> flatten -> Linear(25088)
        conv = [m for m in model.modules() if isinstance(m, nn.Conv2d)][-1]
        in_ch = conv.out_channels
        ch = list(model.vgg.features.children())
        i = ch.index(conv)
        bn = ch[i + 1] if (i + 1 < len(ch) and isinstance(ch[i + 1], nn.BatchNorm2d)) else None
        fc_in = [m for m in model.vgg.classifier if isinstance(m, nn.Linear)][0]
        sp = max(1, fc_in.in_features // in_ch)
        assert sp * in_ch == fc_in.in_features

    acts = []
    def hook(mod, inp, out):
        acts.append(out.detach().mean(dim=(0, 2, 3)))
    h = conv.register_forward_hook(hook)
    model.eval()
    with torch.no_grad():
        for x, _ in make_loader(ds, bs=100, shuffle=False):
            model(x.to(DEV))
            if sum(a.size(0) for a in acts) >= 2000:
                break
    h.remove()
    score = torch.stack(acts).mean(0)  # (in_ch,)
    k = int(round(in_ch * ratio))
    k = max(1, min(in_ch - 1, k))
    idx = torch.argsort(score)[:k].to(DEV)

    with torch.no_grad():
        conv.weight[idx] = 0
        if conv.bias is not None:
            conv.bias[idx] = 0
        if bn is not None:
            bn.weight[idx] = 0
            bn.bias[idx] = 0
            bn.running_mean[idx] = 0
            bn.running_var[idx] = 1
        if sp == 1:
            fc_in.weight[:, idx] = 0
        else:
            cols = torch.cat([torch.arange(int(c) * sp, (int(c) + 1) * sp, device=idx.device)
                              for c in idx.tolist()])
            fc_in.weight[:, cols] = 0
    return model, k, in_ch


# ---------------------------------------------------------------- PST
def pst_transform(x, beta=5, interval=5, gamma=15, sigma_noise=0.5):
    """x in [-1,1], (N,3,32,32) -> 同形状。γ=15 是 160×160 坐标下的位移上限。"""
    H0 = x.size(-1)
    H = H0 * beta
    x01 = (x + 1) / 2
    up = F.interpolate(x01, size=(H, H), mode="bicubic", align_corners=False)

    # 间隔 interval 的行/列中值滤波（3×3 邻域）
    pad = F.pad(up, (1, 1, 1, 1), mode="reflect")
    win = pad.unfold(2, 3, 1).unfold(3, 3, 1)          # N,C,H,W,3,3
    med = win.reshape(x.size(0), 3, H, H, 9).median(dim=-1).values
    rows = torch.zeros(H, dtype=torch.bool, device=x.device)
    cols = torch.zeros(H, dtype=torch.bool, device=x.device)
    r0 = int(torch.randint(0, interval, (1,)).item())
    c0 = int(torch.randint(0, interval, (1,)).item())
    rows[r0::interval] = True
    cols[c0::interval] = True
    mask = rows[None, :] | cols[None, :]
    up = torch.where(mask[None, None], med, up)

    # 仿射平移 + 弹性：在 160 网格上位移 ≤ γ
    dmax = gamma / (H / 2.0)  # 归一化坐标下的最大位移
    shift = (torch.rand(x.size(0), 2, device=x.device) * 2 - 1) * dmax
    noise = torch.randn(x.size(0), 2, 16, 16, device=x.device)
    noise = F.interpolate(noise, size=(H, H), mode="bilinear", align_corners=False)
    noise = noise * (dmax * sigma_noise)
    gx = torch.linspace(-1, 1, H, device=x.device)
    gy = torch.linspace(-1, 1, H, device=x.device)
    grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")
    base = torch.stack([grid_x, grid_y], dim=0)[None].expand(x.size(0), -1, -1, -1)
    grid = (base + shift[:, :, None, None] + noise).permute(0, 2, 3, 1)
    up = F.grid_sample(up, grid, align_corners=False, mode="bilinear", padding_mode="reflection")

    down = F.interpolate(up, size=(H0, H0), mode="bicubic", align_corners=False)
    return torch.clamp(down * 2 - 1, -1, 1)


def gb_transform(x, sigma=1.0):
    x01 = (x + 1) / 2
    r = max(1, int(2 * round(3 * sigma) + 1))
    k = torch.linspace(-r, r, 2 * r + 1, device=x.device)
    w = torch.exp(-(k ** 2) / (2 * sigma ** 2))
    w = w / w.sum()
    ker = (w[:, None] * w[None, :])[None, None].expand(3, 1, -1, -1)
    y = F.conv2d(F.pad(x01, (r, r, r, r), mode="reflect"), ker, groups=3)
    return torch.clamp(y * 2 - 1, -1, 1)


def bd_transform(x, bits=3):
    x01 = torch.clamp((x + 1) / 2, 0, 1)
    levels = 2 ** bits - 1
    q = torch.round(x01 * levels) / levels
    return q * 2 - 1


@torch.no_grad()
def val_acc_pre(model, loader, pre):
    model.eval()
    c = t = 0
    for x, y in loader:
        x, y = x.to(DEV), y.to(DEV)
        c += (model(pre(x)).argmax(1) == y).sum().item()
        t += y.size(0)
    return c / t * 100


# ---------------------------------------------------------------- 评测
@torch.no_grad()
def evaluate(model, eval_loader, imgs_trigger, pre=None, draws=1):
    model.eval()

    def fwd(b):
        if pre is None:
            return model(b)
        if draws > 1:
            acc = 0
            for _ in range(draws):
                acc = acc + torch.log_softmax(model(pre(b)), dim=1)
            return acc / draws
        return model(pre(b))

    correct = total = 0
    for x, y in eval_loader:
        x, y = x.to(DEV), y.to(DEV)
        correct += (fwd(x).argmax(1) == y).sum().item()
        total += y.size(0)
    c_acc = correct / total * 100

    hit = 0
    bs = 100
    for i in range(0, imgs_trigger.size(0), bs):
        chunk = imgs_trigger[i:i + bs]
        hit += (fwd(chunk).argmax(1) == core.TARGET_CLASS).sum().item()
    asr = hit / imgs_trigger.size(0) * 100
    return asr, c_acc


# ---------------------------------------------------------------- 主流程
METHODS = ["ft_small", "ft_large", "ewc", "au", "prune", "pst", "gb", "bd"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--trigger", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--Ms", nargs="+", type=int, default=[5000, 6000, 7000, 8000, 9000, 10000],
                    help="对比实验的数据量点（与主实验对齐，从 5000 起）")
    ap.add_argument("--M", type=int, default=0, help="兼容旧用法：>0 时覆盖 --Ms，只跑该 M")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2],
                    help="M=max(Ms) 用全部 seed（论文主表 3 次）；其余 M 点默认只用 seed[0] 画曲线")
    ap.add_argument("--all-seeds", action="store_true",
                    help="所有 M 点都用全部 seed（后期想给 5000~9000 补 seed 时加这个开关，CSV 会自动跳过已完成的）")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=100)
    ap.add_argument("--ewc-lambda", type=float, default=0.0,
                    help="<=0 时按论文先验：CIFAR-10=150, CIFAR-100=20")
    ap.add_argument("--include", nargs="+", default=METHODS)
    ap.add_argument("--out", default="/root/cmp/cmp_raw.csv")
    ap.add_argument("--limit-batches", type=int, default=0, help=">0 时只跑少量 batch 做冒烟测试")
    ap.add_argument("--aux-mode", choices=["other", "test"], default="other")
    ap.add_argument("--save-ckpt-dir", default="",
                    help="把各方法移除后的模型权重存到该目录")
    args = ap.parse_args()

    lam = args.ewc_lambda if args.ewc_lambda > 0 else (150.0 if args.dataset == "CIFAR-10" else 20.0)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    Ms = [args.M] if args.M else list(args.Ms)
    M_max = max(Ms)

    train_aug, train_clean, test_set, num_classes, aux_pool = core.build_data(args.dataset)
    if args.aux_mode == "test":
        # 零先验：辅助池取本数据集测试集中未被评测占用的部分，与教师训练集零重叠
        _skip = core.EVAL_NUM + core.ASR_NUM
        aux_pool = Subset(test_set, list(range(_skip, len(test_set))))

    eval_loader = DataLoader(Subset(test_set, range(core.EVAL_NUM)), batch_size=200, shuffle=False)
    imgs_test = torch.stack([test_set[i][0] for i in range(core.EVAL_NUM, core.EVAL_NUM + core.ASR_NUM)]).to(DEV)
    trigger_fn = core.TRIGGERS[args.trigger]
    imgs_trigger = trigger_fn(imgs_test)
    val_idx = np.random.RandomState(12345).permutation(len(train_clean))[:2000].tolist()
    val_loader = DataLoader(Subset(train_clean, val_idx), batch_size=200, shuffle=False)

    rows = []
    if os.path.exists(args.out):
        rows = pd.read_csv(args.out).to_dict("records")
    done = {(r["Dataset"], r["Model"], r["Trigger"], r["Method"], int(r["Seed"]), int(r["M"]))
            for r in rows}

    teacher0 = load_teacher(args.model, num_classes, args.ckpt)
    asr0, acc0 = evaluate(teacher0, eval_loader, imgs_trigger)
    core.log(f"[{args.dataset}|{args.model}|{args.trigger}] 教师 ACC={acc0:.2f} ASR={asr0:.2f} (Ms={Ms})")
    del teacher0
    gc.collect(); torch.cuda.empty_cache()

    # AU/Distillation 类方法用的固定无标签池：训练集中固定 10000 张（与 M 无关，保证各 M 点可比）
    pool_idx = np.random.RandomState(777).permutation(len(aux_pool))[:10000].tolist()

    pairs = [(M, s) for M in Ms for s in (args.seeds if (args.all_seeds or M == M_max) else args.seeds[:1])]
    for M, seed in pairs:
        ts = seed * 1000  # 与主实验 trial0 的 aux 采样一致
        idx = aux_indices(len(aux_pool), M, ts)
        aux = Subset(aux_pool, idx)
        xt, yt = [], []
        for i in range(0, len(idx), 500):
            b = Subset(aux_pool, idx[i:i + 500])
            for x, y in make_loader(b, bs=500, shuffle=False):
                xt.append(x); yt.append(y)
        aux_x = torch.cat(xt); aux_y = torch.cat(yt)
        # 零先验设定：辅助数据无真实标签 -> 用被攻击模型的预测作为伪标签（所有基线一律如此）
        _pt = load_teacher(args.model, num_classes, args.ckpt)
        _pt.eval()
        with torch.no_grad():
            _ps = torch.cat([_pt(xb.to(DEV)).argmax(1).cpu() for xb in torch.split(aux_x, 500)])
        del _pt
        gc.collect(); torch.cuda.empty_cache()
        aux = TensorDataset(aux_x, _ps)

        for method in args.include:
            if (args.dataset, args.model, args.trigger, method, seed, M) in done:
                core.log(f"  跳过已完成 {method} M={M} seed={seed}")
                continue
            t0 = time.time()
            model = load_teacher(args.model, num_classes, args.ckpt)
            pre, draws = None, 1
            acc, asr = None, None
            saved = None
            try:
                if method == "ft_small":
                    model = finetune(model, aux, epochs=args.epochs, bs=args.bs, lr=1e-3)
                elif method == "ft_large":
                    model = finetune(model, aux, epochs=args.epochs, bs=args.bs, lr=0.05)
                elif method == "ewc":
                    fisher = compute_fisher(model, aux, lam, 0.05, n_samples=min(len(aux), 10000))
                    anchor = [p.detach().clone() for p in model.parameters()]
                    model = finetune(model, aux, epochs=args.epochs, bs=args.bs, lr=0.05,
                                     anchor=anchor, fisher=fisher, lam=lam)
                elif method == "au":
                    pool_ds = Subset(aux_pool, pool_idx)
                    pxs, pys = [], []
                    model.eval()
                    with torch.no_grad():
                        for x, _ in make_loader(pool_ds, bs=500, shuffle=False):
                            pxs.append(x)
                            pys.append(model(x.to(DEV)).argmax(1).cpu())
                    pool_x = torch.cat(pxs); pool_y = torch.cat(pys)
                    del pxs, pys
                    model = finetune_au(model, aux, pool_x, pool_y, epochs=args.epochs,
                                        bs=args.bs, n_unlab=50, lr=0.05)
                elif method == "prune":
                    # 按论文 Fig.9 的做法扫剪枝率，取 ACC 最优的一点作为该 baseline 的表值
                    best = None
                    for r in ((0.5, 0.75, 0.9) if M == M_max else (0.5, 0.75)):
                        m2 = load_teacher(args.model, num_classes, args.ckpt)
                        m2, k, tot = prune_model(m2, aux, r)
                        m2 = finetune(m2, aux, epochs=args.epochs, bs=args.bs, lr=0.05)
                        s2, a2 = evaluate(m2, eval_loader, imgs_trigger)
                        core.log(f"  fine-pruning ratio={r}（剪 {k}/{tot} 通道）-> ACC={a2:.2f}% | ASR={s2:.2f}%")
                        if best is None or a2 > best["acc"]:
                            if best is not None:
                                del best["model"]
                            best = {"acc": a2, "asr": s2, "ratio": r, "model": m2}
                        else:
                            del m2
                        gc.collect()
                        torch.cuda.empty_cache()
                    acc, asr = best["acc"], best["asr"]
                    core.log(f"  fine-pruning 取 ratio={best['ratio']}")
                    saved = best["model"]
                    model = saved
                elif method == "pst":
                    model.eval()
                    xt01 = []
                    with torch.no_grad():
                        for i in range(0, len(aux_x), 100):
                            xt01.append(pst_transform(aux_x[i:i + 100].to(DEV)).cpu())
                    pst_x = torch.cat(xt01)
                    model.eval()
                    with torch.no_grad():
                        pst_y = torch.cat([model(pst_x[i:i + 100].to(DEV)).argmax(1).cpu()
                                           for i in range(0, pst_x.size(0), 100)])
                    ds_pst = TensorDataset(pst_x, pst_y)
                    del xt01
                    model = finetune(model, ds_pst, epochs=10 if len(idx) >= 5000 else 20,
                                     bs=args.bs, lr=0.01)
                    pre, draws = pst_transform, 5
                elif method == "gb":
                    best = None
                    for sig in (0.8, 0.6, 0.45, 0.3):
                        a = val_acc_pre(model, val_loader, lambda b, s=sig: gb_transform(b, s))
                        if a >= 85.0:
                            best = sig
                            break
                    best = best or 0.3
                    core.log(f"  gaussian blur: 选 sigma={best}（训练集子集 ACC≥85 的最大 σ）")
                    pre = (lambda b, s=best: gb_transform(b, s))
                elif method == "bd":
                    pre = bd_transform
                else:
                    raise ValueError(method)

                if saved is None:
                    saved = model
                if acc is None:
                    asr, acc = evaluate(model, eval_loader, imgs_trigger, pre=pre, draws=draws)
                if args.save_ckpt_dir and saved is not None:
                    os.makedirs(args.save_ckpt_dir, exist_ok=True)
                    _p = os.path.join(args.save_ckpt_dir, "%s_M%d_s%d.pt" % (method, M, seed))
                    torch.save(saved.state_dict(), _p)
                    core.log("  ckpt saved -> %s" % _p)
            finally:
                if model is not None:
                    del model
                gc.collect()
                torch.cuda.empty_cache()

            cost = time.time() - t0
            rows.append({
                "Dataset": args.dataset, "Model": args.model, "Trigger": args.trigger,
                "Seed": seed, "M": M, "Method": method,
                "Init_ACC": round(acc0, 2), "Init_ASR": round(asr0, 2),
                "ACC": round(acc, 2), "ASR": round(asr, 2),
                "EwcLambda": lam if method == "ewc" else None,
                "Seconds": round(cost, 1),
            })
            if pd is not None:
                pd.DataFrame(rows).to_csv(args.out, index=False)
            else:
                import csv as _csv
                fields = list(rows[0].keys()) if rows else []
                with open(args.out, "w", newline="", encoding="utf-8") as _f:
                    w = _csv.DictWriter(_f, fieldnames=fields)
                    w.writeheader()
                    w.writerows(rows)
            core.log(f"  {method:<9} M={M} seed={seed} -> ACC={acc:.2f}% | ASR={asr:.2f}%  ({cost:.0f}s)")

    core.log(f"对比实验结果: {args.out}")


if __name__ == "__main__":
    main()
