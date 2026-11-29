# -*- coding: utf-8 -*-
"""PDF: content-watermark (WM_content) reactivation — only our removed model vs clean model."""
import json
import os

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "水印重激活_内容水印两组_移除模型与干净模型.pdf")
JSON = os.path.join(BASE, "pilot", "content_react_numbers.json")

pdfmetrics.registerFont(TTFont("YH", r"C:\Windows\Fonts\msyh.ttc"))
pdfmetrics.registerFont(TTFont("YHB", r"C:\Windows\Fonts\msyhbd.ttc"))

H1 = ParagraphStyle("h1", fontName="YHB", fontSize=17, leading=24, alignment=1, spaceAfter=4)
SUB = ParagraphStyle("sub", fontName="YH", fontSize=10.5, leading=15, alignment=1, textColor=colors.HexColor("#555555"))
H2 = ParagraphStyle("h2", fontName="YHB", fontSize=12.5, leading=18, spaceBefore=9, spaceAfter=4, textColor=colors.HexColor("#1F3864"))
BODY = ParagraphStyle("body", fontName="YH", fontSize=10.2, leading=15.6, spaceAfter=2.5)
FOOT = ParagraphStyle("foot", parent=None, fontName="YH", fontSize=7.6, leading=10.6, textColor=colors.HexColor("#444444"))
SMALL = ParagraphStyle("small", fontName="YH", fontSize=9, leading=13, textColor=colors.HexColor("#666666"))

HEAD_BG = colors.HexColor("#1F3864")
ROW_A = colors.HexColor("#F2F6FC")
HL = colors.HexColor("#FFF2CC")
RED = colors.HexColor("#B00020")


def tbl(data, cw, hl_rows=()):
    t = Table(data, colWidths=cw, repeatRows=1)
    style = [
        ("FONT", (0, 0), (-1, 0), "YHB", 10),
        ("BACKGROUND", (0, 0), (-1, 0), HEAD_BG),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("FONT", (0, 1), (-1, -1), "YH", 10),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#9DB2D0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    for i in range(1, len(data)):
        if i % 2 == 0:
            style.append(("BACKGROUND", (0, i), (-1, i), ROW_A))
    for r in hl_rows:
        style.append(("BACKGROUND", (0, r), (-1, r), HL))
        style.append(("FONT", (0, r), (-1, r), "YHB", 10))
    t.setStyle(TableStyle(style))
    return t


def build(d):
    story = [Paragraph("水印重激活检验（内容水印 WM_content）", H1),
             Paragraph("只检验两个模型：<b>我们的方法移除后的模型</b> 与 <b>从未加水印的干净模型</b>；不与其他移除方法做对比", SUB),
             Spacer(1, 0.35 * cm)]

    story.append(Paragraph("1. 这两个数是什么意思", H2))
    story.append(Paragraph(
        "• <b>原内容水印命中率</b>：把「源类图像 + 白色 TEST 字样」喂给模型，被判成目标类 0 的比例——这直接衡量原水印还在不在（随机 10%）。<br/>"
        "• <b>新触发器命中率（RA）</b>：按重激活论文的方法在模型上优化出一张新图，让模型判成类 0 的比例——衡量「能不能被重激活」。", BODY))

    story.append(Paragraph("2. ⑤ CIFAR-10 / ResNet18 / 内容水印", H2))
    g5 = d["g5"]
    data5 = [["模型", "干净 ACC", "原内容水印命中率", "新触发器命中率 RA", "D0"],
             ["我们的方法（移除后）", "%.2f%%" % g5["rm_acc"], "%.2f%%" % g5["rm_asr_orig"], "%.2f%%" % g5["rm_ra"], "%.4f" % g5["rm_d0"]],
             ["干净模型（无水印）", "%.2f%%" % g5["clean_acc"], "%.2f%%" % g5["clean_asr_orig"], "%.2f%%" % g5["clean_ra"], "%.4f" % g5["clean_d0"]]]
    story.append(tbl(data5, [4.0 * cm, 2.7 * cm, 3.6 * cm, 4.0 * cm, 2.5 * cm], hl_rows=(1,)))
    story.append(Paragraph(
        "读法：原水印命中率 %.2f%%（≈随机）→ 水印已被移除；但同一张新触发器在干净模型上也有 <font color='#B00020'><b>%.2f%%</b></font>，"
        "远高于随机 10%%，说明它主要不是「唤醒水印」，而是可迁移的对抗图案。" % (g5["rm_asr_orig"], g5["clean_ra"]), BODY))

    story.append(Paragraph("3. ⑥ CIFAR-10 / VGG16 / 内容水印", H2))
    g6 = d["g6"]
    data6 = [["模型", "干净 ACC", "原内容水印命中率", "新触发器命中率 RA", "D0"],
             ["我们的方法（移除后）", "%.2f%%" % g6["rm_acc"], "%.2f%%" % g6["rm_asr_orig"], "%.2f%%" % g6["rm_ra"], "%.4f" % g6["rm_d0"]],
             ["干净模型（无水印）", "%.2f%%" % g6["clean_acc"], "%.2f%%" % g6["clean_asr_orig"], "%.2f%%" % g6["clean_ra"], "%.4f" % g6["clean_d0"]]]
    story.append(tbl(data6, [4.0 * cm, 2.7 * cm, 3.6 * cm, 4.0 * cm, 2.5 * cm], hl_rows=(1,)))
    rp = g6.get("repeat")
    rep = ""
    if rp:
        rep = ("<br/>稳定性（同一移除模型上重复 3 次独立求解）：移除模型命中率 %s%%、干净模型 %s%%、D_new %s —— 结论不变。"
               % (" / ".join("%.2f" % v for v in rp["rm_ra"]),
                  " / ".join("%.2f" % v for v in rp["clean_ra"]),
                  " / ".join("%.5f" % v for v in rp["rm_dnew"])))
    story.append(Paragraph(
        "读法同上：原水印命中率 %.2f%%（≈随机）说明水印失效；新触发器在干净模型上 %.2f%%。" % (g6["rm_asr_orig"], g6["clean_ra"]) + rep, BODY))

    story.append(Paragraph("4. 结论", H2))
    for line in d["conclusion"]:
        story.append(Paragraph(line, BODY))

    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph(d["footnote"], FOOT))

    doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2.0 * cm, rightMargin=2.0 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.5 * cm,
                            title="水印重激活检验（内容水印）")
    doc.build(story)
    print("saved:", OUT, os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    with open(JSON, encoding="utf-8") as f:
        build(json.load(f))
