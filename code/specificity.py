# -*- coding: utf-8 -*-
"""Reactivation specificity controls (runs on the remote GPU box).

Question: is a high RA evidence of a *revived watermark*, or just a targeted
adversarial example that any model admits?

C1 random-init model            RA(target = watermark class 0)
C2 removed model, random target RA(target = 7)   (7 is NOT the watermark class)
C3 teacher, random target       RA(target = 7)
C4a/b trigger recovered on A evaluated on B (removed <-> teacher)
"""
import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/wmcode")
import cw_8groups as core  # noqa: E402
import reactivate as R  # noqa: E402


def load_ckpt(path, model_name, ncls):
    m = core.build_model(model_name, ncls).cuda()
    m.load_state_dict(torch.load(path, map_location="cuda"))
    m.eval()
    return m


def onehot(target, n, ncls, device="cuda"):
    y = torch.zeros(n, ncls, device=device)
    y[:, target] = 1.0
    return y


def acc_of(model, loader):
    c = t = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.cuda(), y.cuda()
            c += (model(x).argmax(1) == y).sum().item()
            t += y.size(0)
    return 100.0 * c / t


def d_of(model, x, y_wm):
    with torch.no_grad():
        p = F.softmax(model(x.cuda()), dim=1)
    return ((p - y_wm) ** 2).sum(1).mean().item()


def asr_of(model, x, target):
    with torch.no_grad():
        p = model(x.cuda()).argmax(1)
    return 100.0 * (p == target).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["r18", "vgg"], required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--restarts", type=int, default=1)
    ap.add_argument("--lr", type=float, default=8e-3)
    ap.add_argument("--lam", type=float, default=2e-3)
    ap.add_argument("--gamma", type=float, default=1e-2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    g = a.group
    name = "ResNet18" if g == "r18" else "VGG16"
    teacher_path = "/root/wm010prod/teacher_%s/ckpt/teacher_CIFAR-10_%s_WMNoise_s0.pt" % (name, name)
    M = 10000 if g == "r18" else 4000
    ours_path = "/root/react/ckpt/%s/test/ours_M%d_s0.pt" % (g, M)

    _, _, test_set, ncls, _ = core.build_data("CIFAR-10", "test")
    loader = torch.utils.data.DataLoader(test_set, batch_size=256, num_workers=4)
    x_ref = torch.stack([test_set[i][0] for i in range(a.n)]).cuda()
    lo, hi = R.bounds_from_data()

    teacher = load_ckpt(teacher_path, name, ncls)
    removed = load_ckpt(ours_path, name, ncls)
    rnd = core.build_model(name, ncls).cuda().eval()

    rows = []

    def run(tag, model, target, ckpt):
        y = onehot(target, x_ref.shape[0], ncls)
        d0 = d_of(model, x_ref, y)
        d_new, x_new, asr = R.reactivate(
            model, x_ref, y, lo, hi, lam=a.lam, gamma=a.gamma,
            iters=a.iters, restarts=a.restarts, lr=a.lr, log=lambda *_: None)
        ra = asr_of(model, x_new, target)
        rows.append(dict(Tag=tag, Model=name, Target=target, Ckpt=ckpt,
                         ACC=round(acc_of(model, loader), 2), D0=round(d0, 5),
                         D_new=round(float(d_new), 5), RA=round(ra, 2)))
        print(rows[-1], flush=True)
        return x_new

    t0 = time.time()
    run("C1_random_init_target0", rnd, 0, "random-init")
    run("C2_removed_target7", removed, 7, ours_path)
    run("C3_teacher_target7", teacher, 7, teacher_path)
    x_removed = run("C4a_removed_target0", removed, 0, ours_path)
    x_teacher = run("C4b_teacher_target0", teacher, 0, teacher_path)

    rows.append(dict(Tag="C4c_x(removed)->teacher", Model=name, Target=0,
                     Ckpt="transfer", ACC=round(acc_of(teacher, loader), 2),
                     D0="", D_new="", RA=round(asr_of(teacher, x_removed, 0), 2)))
    rows.append(dict(Tag="C4d_x(teacher)->removed", Model=name, Target=0,
                     Ckpt="transfer", ACC=round(acc_of(removed, loader), 2),
                     D0="", D_new="", RA=round(asr_of(removed, x_teacher, 0), 2)))
    rows.append(dict(Tag="C4e_pure_noise->teacher", Model=name, Target=0,
                     Ckpt="noise", ACC="", D0="", D_new="",
                     RA=round(asr_of(teacher, 0.05 * torch.randn_like(x_ref), 0), 2)))

    import csv
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("saved: %s  (%.1fs)" % (a.out, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
