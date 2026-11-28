# -*- coding: utf-8 -*-
"""把一张表渲染成 PNG（白底、微软雅黑、深蓝表头），用于微信直接看图。"""
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for name in ["Microsoft YaHei", "SimHei", "DengXian"]:
    try:
        font_manager.findfont(name, fallback_to_default=False)
        matplotlib.rcParams["font.family"] = name
        break
    except Exception:
        continue
matplotlib.rcParams["axes.unicode_minus"] = False


def render(title, subtitle, header, rows, out, col_w=None, highlight_rows=(), note=None):
    nrow = len(rows)
    fig_w = 12.0
    # 行高 + 标题/副标题/注释所需空间
    sub_lines = textwrap.wrap(subtitle, 62)
    note_lines = textwrap.wrap(note, 78) if note else []
    fig_h = 1.55 + 0.42 * (nrow + 1) + 0.24 * len(sub_lines) + 0.24 * len(note_lines)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=200)
    ax.axis("off")

    tbl = ax.table(
        cellText=rows,
        colLabels=header,
        loc="center",
        cellLoc="center",
        bbox=[0.02, 0.055 + 0.021 * len(note_lines), 0.96, 0.70],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11.5)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#b7c4d4")
        if r == 0:
            cell.set_facecolor("#274b73")
            cell.set_text_props(color="white", fontweight="bold", fontsize=11.5)
        else:
            cell.set_facecolor("#eaf1f8" if r % 2 == 0 else "white")
            if (r - 1) in highlight_rows:
                cell.set_facecolor("#fff3d6")
                cell.set_text_props(fontweight="bold")
        if col_w and c < len(col_w):
            cell.set_width(col_w[c])

    fig.text(0.5, 0.955, title, ha="center", va="top", fontsize=17, fontweight="bold")
    sub = "\n".join(textwrap.wrap(subtitle, 62))
    fig.text(0.5, 0.885, sub, ha="center", va="top", fontsize=10.5, color="#333333", linespacing=1.6)
    if note:
        nt = "\n".join(textwrap.wrap(note, 78))
        fig.text(0.02, 0.035, nt, ha="left", va="bottom", fontsize=9, color="#444444", linespacing=1.6)
    fig.savefig(out, facecolor="white")
    print("saved:", out)
