# -*- coding: utf-8 -*-
"""Parse locally cached matrix CSVs (pilot/remote_csv) into pilot/react_all.json."""
import json
import os
import re

OUT = os.path.join("pilot", "remote_csv")

ACC_D0 = {
    "g1": (90.40, 1.4515, 96.30, 1.4741),
    "g2": (92.20, 1.4400, 93.30, 1.4741),
    "g5": (80.45, 1.8096, 96.30, 1.7742),
    "g3": (85.50, 1.2564, 93.60, 1.5903),
    "g4": (86.75, 1.4914, 93.60, 1.5864),
    "g6": (83.00, 1.2625, 84.80, 1.9361),
}

grouped = {}
for name in sorted(os.listdir(OUT)):
    if not name.endswith(".csv"):
        continue
    m = re.match(r"[ab]_matrix_(g\d)(s\d)?(_r\d+)?\.csv$", name)
    if not m:
        continue
    gid = m.group(1)
    rows = {}
    with open(os.path.join(OUT, name), "r", encoding="utf-8-sig") as fh:
        for line in fh.read().strip().splitlines()[1:]:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                val = float(parts[2])
            except ValueError:
                continue
            rows.setdefault(parts[1], {})[parts[0]] = val
    rec = grouped.setdefault(gid, {"removed": [], "clean": []})
    for model in ("removed", "clean"):
        d = rows.get(model, {})
        if not d:
            continue
        item = {"file": name, "t_orig": None, "ra": None, "d0": None, "acc": None}
        for trig, val in d.items():
            if trig.startswith("T_orig"):
                item["t_orig"] = val
            else:
                item["ra"] = val
        rec[model].append(item)

for gid, vals in ACC_D0.items():
    rec = grouped.setdefault(gid, {"removed": [], "clean": []})
    for kind, acc, d0 in (("removed", vals[0], vals[1]), ("clean", vals[2], vals[3])):
        for item in rec[kind]:
            item["acc"] = acc
            item["d0"] = d0

json.dump(grouped, open("pilot/react_all.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
for gid in sorted(grouped):
    rm = grouped[gid]["removed"]
    cl = grouped[gid]["clean"]
    print(gid, "removed n=%d ra=%s acc=%s d0=%s t_orig=%s" % (
        len(rm), [i["ra"] for i in rm], sorted({i["acc"] for i in rm}),
        sorted({i["d0"] for i in rm}), sorted({i["t_orig"] for i in rm})))
    print("   clean n=%d ra=%s acc=%s d0=%s t_orig=%s" % (
        len(cl), [i["ra"] for i in cl], sorted({i["acc"] for i in cl}),
        sorted({i["d0"] for i in cl}), sorted({i["t_orig"] for i in cl})))
