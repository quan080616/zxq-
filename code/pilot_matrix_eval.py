# -*- coding: utf-8 -*-
"""2x2 (+original trigger) control matrix, for BadNet / WMContent triggers.

Rows  = trigger source
  T_orig    : the original trigger (BadNet patch, or WMContent "TEST" stamp on class Ys)
  T_removed : trigger synthesized on the watermark-removed model      (--triggers ...)
  T_clean   : trigger synthesized on a clean model (never watermarked) (--triggers ...)

Cols  = probed model (removed / clean)

Value = share of the evaluated images classified as the target class.
"""
import argparse
import csv
import os
import sys

import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, "/root/wmcode")
import cw_8groups as core  # noqa: E402


def load_pair(raw):
    name, path = raw.split("=", 1)
    return name, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trigger", default="BadNet", choices=["BadNet", "WMContent", "WMNoise"])
    ap.add_argument("--model", default="ResNet18")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--target", type=int, default=0)
    ap.add_argument("--content-ys", type=int, default=1)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--triggers", nargs="+", default=[])
    ap.add_argument("--out", required=True)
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
        orig = W.apply_wm(clean)                       # 原始内容水印：贴 "TEST"
    else:
        clean = torch.stack([test_set[i][0] for i in range(core.EVAL_NUM, core.EVAL_NUM + args.n)]).to(core.DEVICE)
        orig = core.TRIGGERS[args.trigger](clean)      # 原始 BadNet 触发器

    def build(ckpt):
        if args.trigger == "WMContent":
            import wm_removal_cw as W
            m = W.build_model(args.model, num_classes).to(core.DEVICE)
        else:
            m = core.build_model(args.model, num_classes).to(core.DEVICE)
        m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
        m.eval()
        return m

    models = {load_pair(r)[0]: build(load_pair(r)[1]) for r in args.models}

    accs = {}
    for name, m in models.items():
        correct = total = 0
        with torch.no_grad():
            for x, y in eval_loader:
                x, y = x.to(core.DEVICE), y.to(core.DEVICE)
                correct += (m(x).argmax(1) == y).sum().item()
                total += y.numel()
        accs[name] = 100.0 * correct / total
        print("[matrix] %-10s ACC=%.2f%%" % (name, accs[name]))

    rows = []
    d0s = {}
    with torch.no_grad():
        onehot = torch.zeros(orig.shape[0], num_classes, device=core.DEVICE)
        onehot[:, args.target] = 1.0
        for name, m in models.items():
            logits = m(orig)
            asr = 100.0 * (logits.argmax(1) == args.target).float().mean().item()
            d0 = ((logits.softmax(1) - onehot) ** 2).sum(1).mean().item()
            d0s[name] = d0
            rows.append(["T_orig", name, round(asr, 2)])
            print("[matrix] %-10s on %-8s = %.2f%%  D0=%.4f" % ("T_orig", name, asr, d0))

    for raw in args.triggers:
        tname, path = load_pair(raw)
        if not os.path.exists(path):
            print("[matrix] skip (missing):", path)
            continue
        x_new = torch.load(path, map_location="cpu", weights_only=False)
        if x_new.dim() == 3:
            x_new = x_new.unsqueeze(0)
        x_new = x_new.to(core.DEVICE)
        with torch.no_grad():
            for name, m in models.items():
                asr = 100.0 * (m(x_new).argmax(1) == args.target).float().mean().item()
                rows.append([tname, name, round(asr, 2)])
                print("[matrix] %-10s on %-8s = %.2f%%" % (tname, name, asr))

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trigger", "model", "ASR_target"])
        w.writerows(rows)
    print("[matrix] saved", args.out)
    print("[matrix] ACC:", {k: round(v, 2) for k, v in accs.items()})
    print("[matrix] D0:", {k: round(v, 4) for k, v in d0s.items()})


if __name__ == "__main__":
    main()
