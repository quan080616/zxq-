# -*- coding: utf-8 -*-
"""Fill the reactivation gaps on box B: ① (R18+BadNet), ② (R18+WM_noise), ⑤ (R18+WM_content).

- ensures the ② removal ckpt exists (re-runs ours_reuse if missing)
- for each group: 3 independent reactivations + 3 matrix evaluations (removed vs clean R18)
- writes CSVs to /root/react4/pilot/fill/ and touches .../DONE at the end
"""
import os
import subprocess
import sys
import time

PY = "/root/miniconda3/bin/python"
WD = "/root/wmcode"
OUT = "/root/react4/pilot/fill"
CLEAN = "/root/ckpt/teacher_CIFAR-10_ResNet18_clean_s0.pt"
NOISE_ENV = "WM_NOISE_PATCH=0 WM_NOISE_SIGMA=0.10 WM_NOISE_SEED=2018"

os.makedirs(OUT, exist_ok=True)


def run(cmd, log):
    t0 = time.time()
    p = subprocess.run(["bash", "-lc", cmd], cwd=WD, capture_output=True, text=True)
    dt = time.time() - t0
    lines = (p.stdout + p.stderr).strip().splitlines()
    tail = lines[-1] if lines else ""
    with open(log, "a", encoding="utf-8") as f:
        f.write("[%s] %.0fs rc=%d %s\n" % (cmd.split()[2:4], dt, p.returncode, tail))
    print("[%6.0fs] rc=%d %s" % (dt, p.returncode, tail), flush=True)
    return p.returncode


def reactivate(model, ckpt, tag, trigger, extra=""):
    out = "%s/react_%s.csv" % (OUT, tag)
    x = "%s/xnew_%s.pt" % (OUT, tag)
    cmd = ("%s %s reactivate.py --model %s --ckpt %s --tag %s --trigger %s --target 0 "
           "--n 200 --iters 300 --restarts 5 --lr 0.008 --lam 0.002 --gamma 0.01 "
           "--out %s --save-x %s %s" % (NOISE_ENV, PY, model, ckpt, tag, trigger, out, x, extra))
    rc = run(cmd, "%s/run.log" % OUT)
    return rc, x


def matrix(model, ckpt, trigger, xtag, tag, extra=""):
    out = "%s/matrix_%s.csv" % (OUT, tag)
    cmd = ("%s %s pilot_matrix_eval.py --trigger %s --model %s --target 0 --n 200 "
           "--models removed=%s clean=%s --triggers T_removed=%s/react_%s.csv "
           "--out %s %s" % (NOISE_ENV, PY, trigger, model, ckpt, CLEAN, OUT, tag, out, extra))
    # pilot_matrix_eval takes trigger paths directly, not react csv -> fix below
    cmd = ("%s %s pilot_matrix_eval.py --trigger %s --model %s --target 0 --n 200 "
           "--models removed=%s clean=%s --triggers T_removed=%s/xnew_%s.pt "
           "--out %s %s" % (NOISE_ENV, PY, trigger, model, ckpt, CLEAN, OUT, tag, out, extra))
    return run(cmd, "%s/run.log" % OUT)


def ensure_g2():
    ck = "/root/react4/ckpt/g2/other/ours.pt"
    if os.path.exists(ck):
        print("[g2] ckpt exists, skip removal", flush=True)
        return ck
    os.makedirs(os.path.dirname(ck), exist_ok=True)
    cmd = ("%s %s ours_reuse.py --dataset CIFAR-10 --model ResNet18 --trigger WMNoise "
           "--ckpt /root/ckpt/teacher_CIFAR-10_ResNet18_WMNoise_s0.pt --M 10000 --seed 0 "
           "--aux-mode other --wash-epochs 12 --wash-lr 0.02 --cw-steps 100 --cw-lr 0.1 "
           "--cw-l2 1e-4 --feat-layer layer3 --rec-epochs 20 --rec-lr 0.01 --rec-w-kl 2 "
           "--rec-w-feat 1 --out /root/react4/out_g2_other.csv --save-ckpt %s"
           % (NOISE_ENV, PY, ck))
    run(cmd, "%s/run.log" % OUT)
    return ck


def main():
    with open("%s/start.txt" % OUT, "w") as f:
        f.write(time.strftime("%F %T\n"))

    g2 = ensure_g2()

    jobs = [
        ("g1", "ResNet18", "/root/react4/ckpt/g1/other/ours.pt", "BadNet", ""),
        ("g2", "ResNet18", g2, "WMNoise", ""),
        ("g5", "ResNet18", "/root/react4/ckpt/g5/other/ours.pt", "WMContent",
         "--content-ys 1 --content-yd 0"),
        ("g5s1", "ResNet18", "/root/react4/ckpt/g5/other_s1/ours_s1.pt", "WMContent",
         "--content-ys 1 --content-yd 0"),
        ("g5s2", "ResNet18", "/root/react4/ckpt/g5/other_s2/ours_s2.pt", "WMContent",
         "--content-ys 1 --content-yd 0"),
    ]
    for tag, model, ckpt, trig, extra in jobs:
        if not os.path.exists(ckpt):
            print("[skip] missing", ckpt, flush=True)
            continue
        for r in (1, 2, 3):
            t = "%s_r%d" % (tag, r)
            reactivate(model, ckpt, t, trig, extra)
            matrix(model, ckpt, trig, t, t, extra)

    open("%s/DONE" % OUT, "w").write(time.strftime("%F %T\n"))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
