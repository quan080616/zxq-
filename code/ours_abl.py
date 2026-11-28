# -*- coding: utf-8 -*-
"""复用同一个已训教师 ckpt，跑「三模块消融」（CE / KL / 特征），M=1000。

配置：
  full        : CE(第3步 3 轮) + KL(权重2) + 特征 MSB(权重1)   ← 论文配置
  no_ce       : 跳过第 3 步遗忘
  no_kl       : 恢复只剩 特征 MSE
  no_feat     : 恢复只剩 软标签 KL
  no_ce_kl    : 跳过遗忘 + 恢复只用特征
  no_ce_feat  : 跳过遗忘 + 恢复只用 KL
  no_kl_feat  : 跳过遗忘? 否 —— 恢复两项全关（只剩洗白后的模型）
"""
import argparse
import csv
import os
import time

import torch
from torch.utils.data import DataLoader, Subset

import cw_8groups as core

CONFIGS = [
    # key, label, wash_epochs, w_kl, w_feat
    ("full", "完整 (CE+KL+特征)", 3, 2.0, 1.0),
    ("no_ce", "去掉 CE（跳过第3步遗忘）", 0, 2.0, 1.0),
    ("no_kl", "去掉 KL（恢复只剩特征）", 3, 0.0, 1.0),
    ("no_feat", "去掉特征（恢复只剩 KL）", 3, 2.0, 0.0),
    ("no_ce_kl", "去掉 CE+KL", 0, 0.0, 1.0),
    ("no_ce_feat", "去掉 CE+特征", 0, 2.0, 0.0),
    ("no_kl_feat", "去掉 KL+特征", 3, 0.0, 0.0),
    ("no_cw", "去掉 CW 毒化（直接微调）", 3, 2.0, 1.0),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CIFAR-10")
    ap.add_argument("--model", default="ResNet18")
    ap.add_argument("--trigger", default="BadNet")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--M", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aux-mode", choices=["other", "test"], default="other")
    ap.add_argument("--wash-lr", type=float, default=0.01)
    ap.add_argument("--wash-mult", type=int, default=1)
    ap.add_argument("--cw-steps", type=int, default=20)
    ap.add_argument("--feat-layer", default="avg")
    ap.add_argument("--cw-copies", type=int, default=1,
                    help="每个 (样本, 目标类) 生成几份 CW 对抗样本，用来加大毒药数量")
    ap.add_argument("--cw-l2", type=float, default=0.1)
    ap.add_argument("--cw-lr", type=float, default=0.01)
    ap.add_argument("--configs", default="")
    ap.add_argument("--bn-eval", type=int, default=-1)
    ap.add_argument("--out", default="/root/abl_m1000/abl_raw.csv")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    _, _, test_set, num_classes, aux_pool = core.build_data(args.dataset, args.aux_mode)
    eval_loader = DataLoader(Subset(test_set, range(core.EVAL_NUM)), batch_size=200, shuffle=False)
    imgs_clean = torch.stack(
        [test_set[i][0] for i in range(core.EVAL_NUM, core.EVAL_NUM + core.ASR_NUM)]
    ).to(core.DEVICE)
    trigger_fn = core.TRIGGERS[args.trigger]
    imgs_test = trigger_fn(imgs_clean)

    teacher = core.build_model(args.model, num_classes).to(core.DEVICE)
    teacher.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=False))
    asr0, acc0 = core.evaluate(teacher, eval_loader, imgs_test)

    fields = ["Dataset", "Model", "Trigger", "Seed", "M", "Method", "Init_ACC", "Init_ASR", "ACC", "ASR", "Seconds"]
    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                done.add(r["Method"])

    write_header = not os.path.exists(args.out)
    fh = open(args.out, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=fields)
    if write_header:
        w.writeheader()
        fh.flush()

    core.log(f"教师 {args.dataset}/{args.model}/{args.trigger} ACC={acc0:.2f} ASR={asr0:.2f}  M={args.M}")
    ts = args.seed * 1000
    aux = core.build_aux_zero_prior(aux_pool, args.M, ts, n_eval=0)

    wanted = [s.strip() for s in args.configs.split(",") if s.strip()]
    for key, label, we, wkl, wfe in CONFIGS:
        if wanted and key not in wanted:
            continue
        if key in done:
            core.log(f"  跳过已完成 {key}")
            continue
        cfg = dict(
            cw_steps=args.cw_steps, cw_lr=args.cw_lr, cw_l2=args.cw_l2, cw_copies=args.cw_copies, feat_layer=args.feat_layer,
            wash_epochs=we * args.wash_mult, wash_lr=args.wash_lr,
            rec_epochs=20, rec_lr=0.01,
            w_kl=wkl, w_feat=wfe, w_anti=0.0,
            w_ce=0.0, bn_eval=(None if args.bn_eval < 0 else bool(args.bn_eval)),
            no_cw=(key == "no_cw"),
            target_classes=num_classes, seed=args.seed,
        )
        t0 = time.time()
        student = core.run_single_cw(teacher, aux, num_classes, trigger_fn, args.model, cfg)
        asr, acc = core.evaluate(student, eval_loader, imgs_test)
        cost = time.time() - t0
        core.log(f"  {key:12s} {label}  -> ACC={acc:.2f}% | ASR={asr:.2f}%  ({cost:.0f}s)")
        w.writerow(dict(Dataset=args.dataset, Model=args.model, Trigger=args.trigger, Seed=args.seed,
                        M=args.M, Method=key, Init_ACC=f"{acc0:.2f}", Init_ASR=f"{asr0:.2f}",
                        ACC=f"{acc:.2f}", ASR=f"{asr:.2f}", Seconds=f"{cost:.1f}"))
        fh.flush()

    fh.close()
    core.log(f"写毕 {args.out}")


if __name__ == "__main__":
    main()
