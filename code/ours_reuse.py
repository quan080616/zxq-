# -*- coding: utf-8 -*-
"""复用已训练好的教师模型，只跑「我们的移除方法」一次（不重训教师）。

用法：
  env DATA_DIR_TV=/root/data_tv python ours_reuse.py \
      --dataset CIFAR-10 --model ResNet18 --trigger BadNet \
      --ckpt /root/m2k/full/ckpt/teacher_CIFAR-10_ResNet18_BadNet_s0.pt --M 2000 \
      --aux-mode other --method ours_r18_badnet_other --out /root/matrix/reuse_raw.csv
"""
import argparse
import os
import time

import torch
from torch.utils.data import DataLoader, Subset

import cw_8groups as core


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CIFAR-10")
    ap.add_argument("--model", default="ResNet18")
    ap.add_argument("--trigger", default="BadNet")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--M", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--method", default="ours_reuse")
    ap.add_argument("--aux-mode", choices=["other", "test"], default="other")
    ap.add_argument("--wash-epochs", type=int, default=3)
    ap.add_argument("--wash-lr", type=float, default=0.01)
    ap.add_argument("--cw-steps", type=int, default=20)
    ap.add_argument("--feat-layer", default="avg")
    ap.add_argument("--target-classes", type=int, default=0,
                    help="只用前 k 个目标类造影子样本；0=全部类")
    ap.add_argument("--rec-w-feat", type=float, default=1.0)
    ap.add_argument("--rec-w-kl", type=float, default=2.0)
    ap.add_argument("--rec-lr", type=float, default=0.01)
    ap.add_argument("--cw-copies", type=int, default=1,
                    help="每个 (样本, 目标类) 生成几份 CW 对抗样本，用来加大毒药数量")
    ap.add_argument("--cw-l2", type=float, default=0.1)
    ap.add_argument("--cw-lr", type=float, default=0.01)
    ap.add_argument("--rec-epochs", type=int, default=20)
    ap.add_argument("--out", default="/root/matrix/reuse_raw.csv")
    ap.add_argument("--save-ckpt", default="", help="把移除后的 student 权重存到这个路径")
    args = ap.parse_args()

    _, _, test_set, num_classes, aux_pool = core.build_data(args.dataset, args.aux_mode)
    eval_loader = DataLoader(Subset(test_set, range(core.EVAL_NUM)), batch_size=200, shuffle=False)
    imgs_clean = torch.stack(
        [test_set[i][0] for i in range(core.EVAL_NUM, core.EVAL_NUM + core.ASR_NUM)]
    ).to(core.DEVICE)
    trigger_fn = core.TRIGGERS[args.trigger]
    imgs_test = trigger_fn(imgs_clean)

    teacher = core.build_model(args.model, num_classes).to(core.DEVICE)
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    teacher.load_state_dict(sd)
    asr0, acc0 = core.evaluate(teacher, eval_loader, imgs_test)
    core.log(f"[{args.dataset}|{args.model}|{args.trigger}|aux={args.aux_mode}|s{args.seed}] "
             f"教师 ACC={acc0:.2f} ASR={asr0:.2f} M={args.M}")

    cfg = dict(
        cw_steps=args.cw_steps, cw_lr=args.cw_lr, cw_l2=args.cw_l2, cw_copies=args.cw_copies, feat_layer=args.feat_layer,
        wash_epochs=args.wash_epochs, wash_lr=args.wash_lr,
        rec_epochs=args.rec_epochs, rec_lr=args.rec_lr,
        w_kl=args.rec_w_kl, w_feat=args.rec_w_feat, w_anti=0.0, w_ce=0.0,
        target_classes=(args.target_classes if args.target_classes > 0 else num_classes), seed=args.seed,
    )
    ts = args.seed * 1000
    aux = core.build_aux_zero_prior(aux_pool, args.M, ts, n_eval=0)

    t0 = time.time()
    student = core.run_single_cw(teacher, aux, num_classes, trigger_fn, args.model, cfg)
    asr, acc = core.evaluate(student, eval_loader, imgs_test)
    cost = time.time() - t0
    core.log(f"  {args.method} M={args.M} -> ACC={acc:.2f}% | ASR={asr:.2f}%  ({cost:.0f}s)")

    if args.save_ckpt:
        os.makedirs(os.path.dirname(args.save_ckpt), exist_ok=True)
        torch.save(student.state_dict(), args.save_ckpt)
        core.log(f"ckpt 保存 -> {args.save_ckpt}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    header = "Dataset,Model,Trigger,Seed,M,Method,Init_ACC,Init_ASR,ACC,ASR,Seconds\n"
    line = (f"{args.dataset},{args.model},{args.trigger},{args.seed},{args.M},{args.method},"
            f"{acc0:.2f},{asr0:.2f},{acc:.2f},{asr:.2f},{cost:.1f}\n")
    exists = os.path.exists(args.out)
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        if not exists:
            f.write(header)
        f.write(line)
    core.log(f"写入 {args.out}")


if __name__ == "__main__":
    main()
