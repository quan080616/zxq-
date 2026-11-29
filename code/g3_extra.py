# -*- coding: utf-8 -*-
"""One more repeat of group-3 (VGG16+BadNet) so that it also has 3 runs."""
import os
import time

import paramiko

PY = "/root/miniconda3/bin/python"
CK = "/root/react4/ckpt/g3/other/ours.pt"
CLEAN = "/root/ckpt/teacher_CIFAR-10_VGG16_clean_s0.pt"

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(os.environ.get("BOX_HOST", "box-a.example.com"), port=int(os.environ.get("BOX_PORT", "22")), username="root",
          password=os.environ["BOX_PW"], timeout=30)


def run(cmd, wait=180, tail=6):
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


X = "/root/react4/pilot/xnew_g3_r4.pt"
print("[react r4]")
print(run("cd /root/wmcode && %s reactivate.py --model VGG16 --ckpt %s --tag g3_r4 --trigger BadNet "
          "--target 0 --n 200 --iters 300 --restarts 5 --lr 0.008 --lam 0.002 --gamma 0.01 "
          "--out /root/react4/pilot/react_g3_r4.csv --save-x %s 2>&1 | tail -2" % (PY, CK, X), 240, 2))
print("[matrix r4]")
print(run("cd /root/wmcode && %s pilot_matrix_eval.py --trigger BadNet --model VGG16 --target 0 --n 200 "
          "--models removed=%s clean=%s --triggers T_removed=%s "
          "--out /root/react4/pilot/matrix_g3_r4.csv 2>&1 | tail -6" % (PY, CK, CLEAN, X), 240, 6))
c.close()
print("done")
