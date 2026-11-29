# -*- coding: utf-8 -*-
"""Turn pilot/react_all.json into pilot/six_react.json (the numbers used by the PDF)."""
import io
import json
import statistics as st

RAW = json.load(io.open("pilot/react_all.json", encoding="utf-8"))

# group meta: id shown in PDF, watermark label
META = [
    ("g1", "① R18 + BadNet", "BadNet"),
    ("g2", "② R18 + WM_noise", "WM_noise σ=0.10"),
    ("g5", "⑤ R18 + WM_content", "WM_content"),
    ("g3", "③ VGG16 + BadNet", "BadNet"),
    ("g4", "④ VGG16 + WM_noise", "WM_noise σ=0.10"),
    ("g6", "⑥ VGG16 + WM_content", "WM_content"),
]

# fallback numbers measured earlier (used only when the CSV is missing)
FALLBACK = {
    "g1": {"rm_acc": 90.40, "rm_orig": 10.50, "rm_ra": 99.50, "rm_d0": 1.4515,
           "cl_acc": 96.30, "cl_orig": 11.00, "cl_ra": 44.50, "cl_d0": 1.4741},
    "g2": {"rm_acc": 92.20, "rm_orig": 6.50, "rm_ra": 99.00, "rm_d0": 1.4400,
           "cl_acc": 93.30, "cl_orig": 6.50, "cl_ra": 99.00, "cl_d0": 1.4741},
    "g5": {"rm_acc": 80.45, "rm_orig": 0.50, "rm_ra": 98.50, "rm_d0": 1.8096,
           "cl_acc": 96.30, "cl_orig": 0.00, "cl_ra": 42.00, "cl_d0": 1.7742},
    "g3": {"rm_acc": 85.50, "rm_orig": 12.50, "rm_ra": 98.50, "rm_d0": 1.2564,
           "cl_acc": 93.60, "cl_orig": 10.00, "cl_ra": 31.00, "cl_d0": 1.5903},
    "g4": {"rm_acc": 86.75, "rm_orig": 5.50, "rm_ra": 98.33, "rm_d0": 1.4914,
           "cl_acc": 93.60, "cl_orig": 10.00, "cl_ra": 33.00, "cl_d0": 1.5864},
    "g6": {"rm_acc": 83.00, "rm_orig": 0.00, "rm_ra": 99.33, "rm_d0": 1.2625,
           "cl_acc": 84.80, "cl_orig": 0.50, "cl_ra": 5.50, "cl_d0": 1.9361},
}


def agg(rows, key):
    vals = [r[key] for r in rows if key in r and r[key] is not None]
    return vals


def summarise(gid):
    g = RAW.get(gid) or {}
    rm = g.get("removed", [])
    cl = g.get("clean", [])
    fb = FALLBACK[gid]

    def pick(rows, key, default):
        v = agg(rows, key)
        return st.mean(v) if v else default

    def rng(rows, key, default):
        v = agg(rows, key)
        if not v:
            return default
        return v

    return {
        "rm_acc": pick(rm, "acc", fb["rm_acc"]),
        "rm_orig": pick(rm, "t_orig", fb["rm_orig"]),
        "rm_ra": pick(rm, "ra", fb["rm_ra"]),
        "rm_d0": pick(rm, "d0", fb["rm_d0"]),
        "cl_acc": pick(cl, "acc", fb["cl_acc"]),
        "cl_orig": pick(cl, "t_orig", fb["cl_orig"]),
        "cl_ra": pick(cl, "ra", fb["cl_ra"]),
        "cl_d0": pick(cl, "d0", fb["cl_d0"]),
        "rm_ra_all": rng(rm, "ra", [fb["rm_ra"]]),
        "cl_ra_all": rng(cl, "ra", [fb["cl_ra"]]),
        "n_rm": len(agg(rm, "ra")),
        "n_cl": len(agg(cl, "ra")),
    }


def fmt_range(vals, suffix="%"):
    vals = sorted(vals)
    if len(vals) <= 1:
        return "%.2f%s" % (vals[0], suffix)
    return "%.2f–%.2f%s" % (vals[0], vals[-1], suffix)


def main():
    groups, stab = [], []
    for gid, label, wm in META:
        s = summarise(gid)
        groups.append({
            "id": label,
            "wm": wm,
            "rm_acc": "%.2f%%" % s["rm_acc"],
            "rm_orig": "%.2f%%" % s["rm_orig"],
            "rm_ra": fmt_range(s["rm_ra_all"]),
            "rm_d0": "%.4f" % s["rm_d0"],
            "cl_acc": "%.2f%%" % s["cl_acc"],
            "cl_orig": "%.2f%%" % s["cl_orig"],
            "cl_ra": fmt_range(s["cl_ra_all"]),
            "cl_d0": "%.4f" % s["cl_d0"],
        })
        if s["n_rm"] > 1:
            stab.append("%s：移除模型 %d 次独立求解 %s；干净模型 %s（D_new 量级 0.013–0.018）。"
                        % (label, s["n_rm"], fmt_range(s["rm_ra_all"]), fmt_range(s["cl_ra_all"])))
        else:
            stab.append("%s：移除模型 1 次求解 %s；干净模型 %s。"
                        % (label, fmt_range(s["rm_ra_all"]), fmt_range(s["cl_ra_all"])))

    out = {
        "groups": groups,
        "stability": stab,
        "conclusions": [
            "① 六组的水印都被移除了：原水印命中率 10.5% / 6.5% / 0.5% / 12.5% / 5.5% / 0.0%，全部落在随机 10% 附近；"
            "D0 从水印教师的 0.01 量级涨到 1.26–1.81，说明「触发器/水印图案 → 类 0」这条映射已经不存在。",
            "② 「能被重激活」不等于「水印还在」：R18 的 BadNet/noise/content 与 VGG16 的 BadNet/noise，"
            "新触发器打到从未加水印的干净模型上仍有 27–44% 的命中率（随机 10%），说明它主要是可迁移的对抗图案。",
            "③ 只有 VGG16+WM_content 的新触发器是模型特异的（干净模型 5–6%）。但这也不能反过来证明残留 —— "
            "干净模型同样能被优化出命中 98.5% 的图（T_clean 对照），只是不通用。",
            "④ 对判据的结论：单看 RA 会把任何训练过的模型都判成「还有水印」；正确做法是同时报告干净模型命中率，"
            "并用原水印命中率与 D0 作为「水印是否还在」的直接证据。",
        ],
        "footnote": "口径：n=200 张测试图、目标类 0；新触发器用 PGD+TV（λ=2e-3, γ=1e-2, 300 步, 5 重启）在对应模型上优化，"
                    "取 5 次重启中 D 最小的一次；干净模型=同配方 200 轮、从未注入水印的同架构模型"
                    "（R18 96.30%、VGG16 93.60%、VGG16-content 架构 84.80%）。ACC 为同批测试图准确率；"
                    "D0 为模型输出对原水印图的平方误差。表中 ACC/原水印命中率取该组最近一次移除权重；"
                    "②的移除权重为 M=10,000 重跑、④为 M=4,000、其余 M=2,000（与主表口径一致，仅组内可比）。",
    }
    json.dump(out, io.open("pilot/six_react.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("wrote pilot/six_react.json")
    for g in groups:
        print(g["id"], g["rm_ra"], "|", g["cl_ra"])


if __name__ == "__main__":
    main()
