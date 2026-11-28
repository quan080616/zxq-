# -*- coding: utf-8 -*-
"""训练「干净」教师模型（不加任何水印），用作重激活实验的阴性对照。

与教师训练的唯一差别：不注入触发器样本、不改标签；其余完全一致
（数据增强 RandomCrop+Flip、cosine 学习率、label smoothing 0.1、cutout 8、200 轮）。

用法：
  env DATA_DIR_TV=/root/data_tv python train_clean.py --model ResNet18 --lr 0.1 \
      --ckpt /root/react/clean/teacher_clean_ResNet18_s0.pt
"""
import argparse
import os
import random

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

import cw_8groups as core


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--ls", type=float, default=0.1)
    ap.add_argument("--cutout", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", required=True)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    train_aug, _, test_set, num_classes, _ = core.build_data("CIFAR-10", "other")
    train_loader = DataLoader(train_aug, batch_size=128, shuffle=True, num_workers=4,
                              pin_memory=True, drop_last=True)
    eval_loader = DataLoader(torch.utils.data.Subset(test_set, range(core.EVAL_NUM)),
                             batch_size=200, shuffle=False)

    model = core.build_model(args.model, num_classes).to(core.DEVICE)
    opt = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=0.0)
    crit = nn.CrossEntropyLoss(label_smoothing=args.ls)

    for ep in range(args.epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(core.DEVICE), y.to(core.DEVICE)
            if args.cutout > 0:
                x = core.apply_cutout(x, args.cutout)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
        sched.step()
        if (ep + 1) % 10 == 0 or ep == 0:
            core.log("    Clean Ep %d/%d done" % (ep + 1, args.epochs))

    model.eval()
    hit, tot = 0, 0
    with torch.no_grad():
        for x, y in eval_loader:
            x, y = x.to(core.DEVICE), y.to(core.DEVICE)
            hit += (model(x).argmax(1) == y).sum().item()
            tot += y.size(0)
    acc = 100.0 * hit / tot
    os.makedirs(os.path.dirname(args.ckpt), exist_ok=True)
    torch.save(model.state_dict(), args.ckpt)
    core.log("[clean] %s 训练完成 -> %s | clean ACC=%.2f" % (args.model, args.ckpt, acc))


if __name__ == "__main__":
    main()
