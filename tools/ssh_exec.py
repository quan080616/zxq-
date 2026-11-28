# -*- coding: utf-8 -*-
"""Thin paramiko helper used during development.

Credentials are NOT stored in this repository: export them before use, e.g.

    export BOX1_HOST=... BOX1_PORT=22 BOX1_USER=root BOX1_PW=...
    export BOX4_HOST=... BOX4_PORT=22 BOX4_USER=root BOX4_PW=...

Usage:  python tools/ssh_exec.py 1 "nvidia-smi"
"""
import os
import sys

import paramiko

BOXES = {
    "1": dict(host=os.environ.get("BOX1_HOST", ""), port=int(os.environ.get("BOX1_PORT", 22)),
              user=os.environ.get("BOX1_USER", "root"), pw=os.environ.get("BOX1_PW", "")),
    "4": dict(host=os.environ.get("BOX4_HOST", ""), port=int(os.environ.get("BOX4_PORT", 22)),
              user=os.environ.get("BOX4_USER", "root"), pw=os.environ.get("BOX4_PW", "")),
}


def connect(box):
    b = BOXES[str(box)]
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(b["host"], port=b["port"], username=b["user"], password=b["pw"], timeout=20)
    return c


def run(box, cmd, timeout=600):
    c = connect(box)
    try:
        _, o, e = c.exec_command(cmd, timeout=timeout)
        return o.read().decode("utf-8", "replace"), e.read().decode("utf-8", "replace")
    finally:
        c.close()


def put(box, local, remote):
    c = connect(box)
    try:
        sftp = c.open_sftp()
        sftp.put(local, remote)
        sftp.close()
    finally:
        c.close()


def get(box, remote, local):
    c = connect(box)
    try:
        sftp = c.open_sftp()
        sftp.get(remote, local)
        sftp.close()
    finally:
        c.close()


if __name__ == "__main__":
    print(run(sys.argv[1], sys.argv[2])[0])
