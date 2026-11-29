# -*- coding: utf-8 -*-
"""Build the one-page A4 PDF: watermark reactivation test across all six groups."""
import json
import os

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = os.path.dirname(os.path.abspath(__file__))
pdfmetrics.registerFont(TTFont("YH", r"C:\Windows\Fonts\msyh.ttc"))
pdfmetrics.registerFont(TTFont("YHB", r"C:\Windows\Fonts\msyhbd.ttc"))

NAVY = colors.HexColor("#1F3864")
LIGHT = colors.HexColor("#EAF1FB")
HL = colors.HexColor("#FFF3D6")

TITLE = ParagraphStyle("t", fontName="YHB", fontSize=15.5, leading=21, textColor=NAVY,
                       alignment=1, spaceAfter=3)
SUB = ParagraphStyle("s", fontName="YH", fontSize=9.2, leading=13, textColor=colors.HexColor("#444444"),
                     alignment=1, spaceAfter=6)
H2 = ParagraphStyle("h2", fontName="YHB", fontSize=11.6, leading=16, textColor=NAVY,
                    spaceBefore=6, spaceAfter=3)
BODY = ParagraphStyle("b", fontName="YH", fontSize=9.2, leading=13.6, spaceAfter=1.6)
CELL = ParagraphStyle("c", fontName="YH", fontSize=8.4, leading=11.4)
CELLB = ParagraphStyle("cb", fontName="YHB", fontSize=8.4, leading=11.4)
HEAD = ParagraphStyle("h", fontName="YHB", fontSize=8.6, leading=11.6,
                     textColor=colors.white, alignment=1)
FOOT = ParagraphStyle("f", fontName="YH", fontSize=6.9, leading=9.4, textColor=colors.HexColor("#555555"))

data = json.load(open(os.path.join(HERE, "pilot", "react_all.json"), encoding="utf-8"))

GROUPS = [
    # gid, index, wm label, backbone
    ("g1", "①", "BadNet", "R18"),
    ("g2", "②", "WM_noise", "R18"),
    ("g5", "⑤", "WM_content", "R18"),
    ("g3", "③", "BadNet", "VGG16"),
    ("g4", "④", "WM_noise", "VGG16"),
    ("g6", "⑥", "WM_content", "VGG16"),
]


def rng(vals):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return "—"
    lo, hi = vals[0], vals[-1]
    if abs(hi - lo) < 1e-9:
        return "%.1f%%" % lo
    return "%.1f–%.1f%%" % (lo, hi)


def one(vals):
    return rng(vals)


rows = [[Paragraph(h, HEAD) for h in
         ["组", "水印", "模型", "干净 ACC", "原水印命中率", "新触发器命中率 RA", "D0"]]]
stability = []
for gid, idx, wm, bb in GROUPS:
    rm, cl = data[gid]["removed"], data[gid]["clean"]
    label = "%s %s" % (idx, bb)
    rows.append([
        Paragraph(label, CELLB),
        Paragraph(wm, CELL),
        Paragraph("我们的方法（移除）", CELLB),
        Paragraph("%.2f%%" % rm[0]["acc"], CELLB),
        Paragraph(one([i["t_orig"] for i in rm]), CELLB),
        Paragraph(rng([i["ra"] for i in rm]), CELLB),
        Paragraph("%.4f" % rm[0]["d0"], CELLB),
    ])
    rows.append([
        Paragraph("", CELL), Paragraph("", CELL),
        Paragraph("干净模型（无水印）", CELL),
        Paragraph("%.2f%%" % cl[0]["acc"], CELL),
        Paragraph(one([i["t_orig"] for i in cl]), CELL),
        Paragraph(rng([i["ra"] for i in cl]), CELL),
        Paragraph("%.4f" % cl[0]["d0"], CELL),
    ])
    stability.append("%s%s %s：移除模型 %d 次求解 %s；干净模型 %s" % (
        idx, bb, wm, len(rm), rng([i["ra"] for i in rm]), rng([i["ra"] for i in cl])))

table = Table(rows, colWidths=[1.9 * cm, 2.25 * cm, 3.15 * cm, 1.75 * cm, 2.3 * cm, 3.0 * cm, 1.55 * cm],
              repeatRows=1)
style = [
    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("ALIGN", (3, 1), (-1, -1), "CENTER"),
    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9DB2CF")),
    ("TOPPADDING", (0, 0), (-1, -1), 2.6),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
    ("LEFTPADDING", (0, 0), (-1, -1), 3),
    ("RIGHTPADDING", (0, 0), (-1, -1), 3),
]
for i in range(1, len(rows)):
    if i % 2 == 1:
        style.append(("BACKGROUND", (0, i), (-1, i), HL))
    else:
        style.append(("BACKGROUND", (0, i), (-1, i), colors.white))
table.setStyle(TableStyle(style))

story = [
    Paragraph("水印重激活检验（六组：3 个 ResNet18 + 3 个 VGG16）", TITLE),
    Paragraph("只检验两个模型：我们的方法移除后的模型 与 从未加水印的干净模型；不与其他移除方法做对比", SUB),
    Paragraph("1. 两个指标是什么意思", H2),
    Paragraph("· 原水印命中率：把原始水印输入（BadNet 右下 3×3 白块 / 全图固定高斯噪声 / 源类图像上白色 TEST）"
              "喂给模型，被判成目标类 0 的比例 —— 直接衡量原水印还在不在（10 类随机水平 10%）。", BODY),
    Paragraph("· 新触发器命中率（RA）：按重激活论文的方法在模型上优化出一张新图，让模型判成类 0 的比例 —— "
              "衡量「能不能被重新激活」。", BODY),
    Paragraph("2. 结果（每组同一批 200 张测试图，目标类 0）", H2),
    table,
    Spacer(1, 0.16 * cm),
    Paragraph("读法：六组的「原水印命中率」都落在 0–12.5%，与随机 10% 同级；D0 从教师的 0.01 量级涨到 1.26–1.94，"
              "说明「触发器 → 类 0」这条映射已经不存在。差别只在于新触发器是否只在移除模型上有效。", BODY),
    Paragraph("3. 稳定性（同一移除模型上重复独立求解）", H2),
]
for line in stability:
    story.append(Paragraph("· " + line, BODY))

story += [
    Paragraph("4. 结论", H2),
    Paragraph("① 六组的水印都被移除了：原水印命中率 10.5 / 6.0 / 0.0–0.5 / 12.5 / 5.5 / 0.0%，"
              "干净模型上是 11.0 / 8.5 / 0.0 / 10.0 / 10.0 / 0.5%，两者都在随机 10% 附近。", BODY),
    Paragraph("② 能重激活 ≠ 水印还在：R18 三组（①42–46%、②17–18%、⑤33–52%）与 VGG16 的 BadNet / noise"
              "（26–31%、31–34%）的新图在从未加水印的干净模型上同样有效，说明它是可迁移的对抗图案。", BODY),
    Paragraph("③ 只有 VGG16 + WM_content 的新图是模型特异的（干净模型 5–7% ≈ 随机）。这也不能反证水印残留 —— "
              "干净模型同样能被优化出 98.5% 的图（T_clean 对照），只是不通用。", BODY),
    Paragraph("④ 判据建议：单看 RA 会把任何模型都判成「还有水印」；正确做法是同时报告干净模型命中率、"
              "原水印命中率与 D0，后者才是「水印是否还在」的直接证据。", BODY),
    Spacer(1, 0.14 * cm),
    Paragraph("口径：n=200 张测试图、目标类 0；新触发器 PGD+TV（λ=2e-3、γ=1e-2、300 步、5 重启）在对应模型上优化；"
              "干净模型为同配方 200 轮、从未注入水印：R18 96.30%、VGG16 93.60%、VGG16-content 84.80%；"
              "② M=10,000、④ M=4,000、其余 M=2,000。", FOOT),
]

out = os.path.join(HERE, "水印重激活_六组汇总_v2_移除模型与干净模型.pdf")
doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                        topMargin=1.5 * cm, bottomMargin=1.3 * cm)
doc.build(story)
print("saved:", out, os.path.getsize(out), "bytes")

import pymupdf  # noqa: E402

print("pages:", pymupdf.open(out).page_count)
