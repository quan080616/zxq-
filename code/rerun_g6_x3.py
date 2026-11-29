# -*- coding: utf-8 -*-
"""Run the VGG16 + WM_content (group 6) reactivation test three times on box A."""
import os
import time

import paramiko

PY = "/root/miniconda3/bin/python"
CK = "/root/react4/ckpt/g6/other/ours.pt"
CLEAN = "/root/ckpt/teacher_CIFAR-10_VGG16_contentclean_s0.pt"
OUT = "/root/react4/pilot"

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(os.environ.get("BOX_HOST", "box-a.example.com"), port=int(os.environ.get("BOX_PORT", "22")), username="root",
          password=os.environ["BOX_PW"], timeout=30)


def run(cmd, wait=240, tail=8):
    ch = c.get_transport().open_session()
    ch.exec_command(cmd)
    t0, buf = time.time(), b""
    while True:
        time.sleep(2)
        while ch.recv_ready():
            buf += ch.recv(65536)
        if ch.exit_status_ready() and not ch.recv_ready():
            break
        if time.time() - t0 > wait:
            break
    ch.close()
    return "\n".join(buf.decode("utf-8", "ignore").strip().splitlines()[-tail:])


for i in (11, 12, 13):
    x = "%s/xnew_g6_r%d.pt" % (OUT, i)
    print("=== run %d: reactivate ===" % i)
    print(run("cd /root/wmcode && %s reactivate.py --model VGG16 --ckpt %s --tag g6_r%d "
              "--trigger WMContent --target 0 --n 200 --iters 300 --restarts 5 --lr 0.008 "
              "--lam 0.002 --gamma 0.01 --out %s/react_g6_r%d.csv --save-x %s 2>&1 | tail -1"
              % (PY, CK, i, OUT, i, x), 240, 2))
    print("=== run %d: matrix ===" % i)
    print(run("cd /root/wmcode && %s pilot_matrix_eval.py --trigger WMContent --model VGG16 "
              "--content-ys 1 --target 0 --n 200 --models removed=%s clean=%s "
              "--triggers T_removed=%s --out %s/matrix_g6_r%d.csv 2>&1 | tail -6"
              % (PY, CK, CLEAN, x, OUT, i), 300, 6))
c.close()
print("ALL DONE")
