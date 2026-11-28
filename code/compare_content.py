#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Content-watermark (WM_content) version of the 8-baseline comparison.

Mirrors the settings of compare_baselines.py:
  ft_small : lr 1e-3, 20 epochs      ft_large : lr 0.05, 20 epochs
  ewc      : lam 150, lr 0.05        au      : unlabeled pool = aux images
  prune    : sweep ratio (0.5, 0.75) pick best ACC after finetune
  pst      : 5 random draws (test-time augmentation)
  gb       : adaptive sigma (largest sigma with clean ACC >= 85)
  bd       : 3-bit quantisation
Metrics: ACC on clean test images, WSR on watermarked source-class test images.
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import compare_baselines as C
import wm_removal_cw as W

DEV = C.DEV
METHODS = ["ft_small", "ft_large", "ewc", "au", "prune", "pst", "gb", "bd"]
FIELDS = ["Dataset", "Model", "Method", "M", "W_Anti", "ACC", "WSR",
          "Init_ACC", "Init_WSR", "Seconds"]
EPOCHS = 20
LAM = 150.0


def load_model(name, num_classes, ckpt):
    m = W.build_model(name, num_classes).to(DEV)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    m.load_state_dict(sd)
    return m


def pseudo_labels(model, X, bs=250):
    ys = []
    model.eval()
    with torch.no_grad():
        for i in range(0, X.size(0), bs):
            out = model(X[i:i + bs].to(DEV))
            ys.append(out.argmax(1).cpu())
    return torch.cat(ys)


@torch.no_grad()
def eval_with_pre(model, loader, pre=None, draws=1):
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

    c = t = 0
    for x, y in loader:
        x, y = x.to(DEV), y.to(DEV)
        c += (fwd(x).argmax(1) == y).sum().item()
        t += y.size(0)
    return c / t * 100


@torch.no_grad()
def wsr_with_pre(model, wm_x, wm_y, pre=None, bs=250, draws=1):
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

    hit = 0
    for i in range(0, wm_x.size(0), bs):
        x = wm_x[i:i + bs].to(DEV)
        hit += (fwd(x).argmax(1) == wm_y[i:i + bs].to(DEV)).sum().item()
    return hit / wm_x.size(0) * 100


def pick_gb_sigma(model, test_loader):
    best = None
    for sig in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
        a = eval_with_pre(model, test_loader, pre=lambda b, s=sig: C.gb_transform(b, s))
        if a >= 85.0 and (best is None or sig > best):
            best = sig
    return best if best is not None else 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CIFAR-10")
    ap.add_argument("--model", default="ResNet18")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--M", type=int, default=2000)
    ap.add_argument("--aux-mode", default="other", choices=["other", "test"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--Ys", type=int, default=1)
    ap.add_argument("--Yd", type=int, default=0)
    ap.add_argument("--data-dir", default="/root/data_npz")
    ap.add_argument("--include", default=",".join(METHODS))
    ap.add_argument("--save-ckpt-dir", type=str, default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = dict(data_dir=args.data_dir, dataset=args.dataset, model=args.model,
               seed=args.seed,
               aux_source=("test" if args.aux_mode == "test" else "other"),
               eval_num=2000, wm_eval_num=1000)
    train_aug, train_norm, test_set, nc = W.build_data(cfg, args.dataset)
    teacher = load_model(args.model, nc, args.ckpt)
    test_loader = DataLoader(test_set, batch_size=500, shuffle=False)

    init_acc = eval_with_pre(teacher, test_loader)
    wm_x, wm_y = W.build_wm_eval(test_set, args.Ys, args.Yd, 1000)
    init_wsr = wsr_with_pre(teacher, wm_x, wm_y)
    W.log("[content-cmp] %s teacher ACC=%.2f WSR=%.2f" % (args.model, init_acc, init_wsr))

    rng = np.random.RandomState(args.seed * 1000 + args.M)
    X, _ = W.load_ood_aux(cfg, args.M, nc, rng)
    y = pseudo_labels(teacher, X)
    ds = TensorDataset(X, y)

    rows = []
    for method in [m for m in args.include.split(",") if m]:
        t0 = time.time()
        pre, draws = None, 1
        model = load_model(args.model, nc, args.ckpt)
        if method == "ft_small":
            C.finetune(model, ds, epochs=EPOCHS, lr=1e-3)
        elif method == "ft_large":
            C.finetune(model, ds, epochs=EPOCHS, lr=0.05)
        elif method == "ewc":
            fisher = C.compute_fisher(model, ds, lam=LAM, lr=0.05)
            anchor = [p.detach().clone() for p in model.parameters()]
            C.finetune(model, ds, epochs=EPOCHS, lr=0.05, anchor=anchor, fisher=fisher, lam=LAM)
        elif method == "au":
            C.finetune_au(model, ds, X, y, epochs=EPOCHS, lr=0.05)
        elif method == "prune":
            best = None
            for ratio in (0.5, 0.75):
                m2 = load_model(args.model, nc, args.ckpt)
                C.prune_model(m2, ds, ratio)
                C.finetune(m2, ds, epochs=EPOCHS, lr=0.05)
                a2 = eval_with_pre(m2, test_loader)
                if best is None or a2 > best[0]:
                    best = (a2, m2)
                W.log("[content-cmp] prune ratio=%.2f -> ACC=%.2f" % (ratio, a2))
            model = best[1]
        elif method == "pst":
            pre, draws = C.pst_transform, 5
        elif method == "gb":
            sig = pick_gb_sigma(teacher, test_loader)
            W.log("[content-cmp] gb sigma=%.2f" % sig)
            pre = (lambda b, s=sig: C.gb_transform(b, s))
        elif method == "bd":
            pre = C.bd_transform
        else:
            raise SystemExit("unknown method %s" % method)

        acc = eval_with_pre(model, test_loader, pre=pre, draws=draws)
        wsr = wsr_with_pre(model, wm_x, wm_y, pre=pre, draws=draws)
        _maybe_save(args, method, model)
        sec = time.time() - t0
        rows.append([args.dataset, args.model, method, args.M, 0, round(acc, 2),
                     round(wsr, 2), round(init_acc, 2), round(init_wsr, 2), round(sec, 1)])
        W.log("[content-cmp] %s: ACC=%.2f WSR=%.2f (%.0fs)" % (method, acc, wsr, sec))

    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(FIELDS)
        w.writerows(rows)
    print("saved:", args.out)


def _maybe_save(args, method, model):
    d = getattr(args, "save_ckpt_dir", "") or ""
    if not d:
        return
    import os as _os
    import torch as _torch
    _os.makedirs(d, exist_ok=True)
    p = _os.path.join(d, "%s_M%d_s%d.pt" % (str(method), int(getattr(args, "M", 0)), int(getattr(args, "seed", 0))))
    _torch.save(model.state_dict(), p)
    print("[save-ckpt-dir]", method, "->", p)


if __name__ == "__main__":
    main()

