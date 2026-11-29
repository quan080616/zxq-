# -*- coding: utf-8 -*-
"""Train a CLEAN (no watermark) teacher in the *content-watermark* architecture.

Why: the content-watermark pipeline (wm_removal_cw.py) uses its own VGG16_CIFAR
head (classifier[0]: 4096x512 + AdaptiveAvgPool), which differs from torchvision
VGG16 (4096x25088) used by cw_8groups.py.  For an apples-to-apples clean control we
must train the clean model with the same architecture / recipe as the watermarked
content teacher, just without injecting any stamped images.

Recipe mirrors wm_removal_cw.train_watermarked(): same data pipeline, same batch
size, SGD momentum 0.9 / wd 5e-4 / cosine to 1e-4, CrossEntropy on true labels.
"""
import argparse
import os
import sys

import torch
from torch import nn, optim
from torch.utils.data import DataLoader

sys.path.insert(0, "/root/wmcode")
import wm_removal_cw as W  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CIFAR-10")
    ap.add_argument("--model", default="VGG16")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="")
    args = ap.parse_args()

    cfg = dict(W.DEFAULTS)
    cfg.update({"model": args.model, "seed": args.seed, "wm_ratio": 0.1,
                "epochs_teacher": args.epochs, "lr_teacher": args.lr})
    if args.data_dir:
        cfg["data_dir"] = args.data_dir
    W.set_seed(args.seed)

    train_aug, _, test_set, nc = W.build_data(cfg, args.dataset)
    print("[clean] dataset=%s model=%s train=%d test=%d" % (args.dataset, args.model, len(train_aug), len(test_set)), flush=True)

    bs = 128 if args.model == "VGG16" else 256
    loader = DataLoader(train_aug, batch_size=bs, shuffle=True, drop_last=True, num_workers=4)

    model = W.build_model(args.model, nc).to(W.DEVICE)
    opt = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)
    crit = nn.CrossEntropyLoss()

    for ep in range(args.epochs):
        model.train()
        for x, y in loader:
            x, y = x.to(W.DEVICE), y.to(W.DEVICE)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
        sched.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            print("[clean] Ep %d/%d" % (ep + 1, args.epochs), flush=True)

    acc = W.eval_acc(model, test_set, n=2000)
    os.makedirs(os.path.dirname(args.ckpt), exist_ok=True)
    torch.save(model.state_dict(), args.ckpt)
    print("[clean] saved %s | clean ACC=%.2f" % (args.ckpt, acc), flush=True)


if __name__ == "__main__":
    main()
