# -*- coding: utf-8 -*-
"""PDF: VGG16 三组（③BadNet / ④WM_noise / ⑥WM_content）重激活检验。

只对比两个模型：我们的方法移除后的模型 vs 从未加水印的干净模型。
数字来源：box A `/root/react4/pilot/matrix_g{3,4,6}_r*.csv`（n=200, target=0）。
"""
import os

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "水印重激活_VGG16三组_移除模型与干净模型.pdf")

pdfmetrics.registerFont(TTFont("YH", r"C:\Windows\Fonts\msyh.ttc"))
pdfmetrics.registerFont(TTFont("YHB", r"C:\Windows\Fonts\msyhbd.ttc"))

H1 = ParagraphStyle("h1", fontName="YHB", fontSize=17, leading=24, alignment=1, spaceAfter=4)
SUB = ParagraphStyle("sub", fontName="YH", fontSize=10.5, leading=15, alignment=1,
                     textColor=colors.HexColor("#555555"))
H2 = ParagraphStyle("h2", fontName="YHB", fontSize=12.2, leading=17, spaceBefore=7,
                    spaceAfter=4, textColor=colors.HexColor("#1F3864"))
BODY = ParagraphStyle("body", fontName="YH", fontSize=9.9, leading=14.8, spaceAfter=2.0)
FOOT = ParagraphStyle("foot", parent=None, fontName="YH", fontSize=7.0, leading=9.6,
                      textColor=colors.HexColor("#444444"))

HEAD_BG = colors.HexColor("#1F3864")
ROW_A = colors.HexColor("#F2F6FC")
HL = colors.HexColor("#FFF2CC")


def tbl(data, cw, hl_rows=()):
    t = Table(data, colWidths=cw, repeatRows=1)
    style = [
        ("FONT", (0, 0), (-1, 0), "YHB", 9.5),
        ("BACKGROUND", (0, 0), (-1, 0), HEAD_BG),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("FONT", (0, 1), (-1, -1), "YH", 9.5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#9DB2D0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
    ]
    for i in range(1, len(data)):
        if i % 2 == 0:
            style.append(("BACKGROUND", (0, i), (-1, i), ROW_A))
    for r in hl_rows:
        style.append(("BACKGROUND", (0, r), (-1, r), HL))
        style.append(("FONT", (0, r), (-1, r), "YHB", 9.5))
    t.setStyle(TableStyle(style))
    return t


def build():
    story = [
        Paragraph("水印重激活检验（VGG16 的三组：①BadNet / ②WM_noise / ③WM_content）", H1),
        Paragraph("只检验两个模型：<b>我们的方法移除后的模型</b> 与 <b>从未加水印的干净模型</b>；"
                  "不与其他移除方法做对比", SUB),
        Spacer(1, 0.35 * cm),

        Paragraph("1. 两个指标是什么意思", H2),
        Paragraph("• <b>原水印命中率</b>：把原始水印输入（BadNet 右下 3×3 白块 / 全图固定高斯噪声 / "
                  "源类图像上白色 TEST）喂给模型，被判成目标类 0 的比例 —— 直接衡量原水印还在不在（随机 10%）。", BODY),
        Paragraph("• <b>新触发器命中率（RA）</b>：按重激活论文的方法在模型上优化出一张新图，"
                  "让模型判成类 0 的比例 —— 衡量「能不能被重新激活」。", BODY),

        Paragraph("2. 结果（同一批 200 张测试图，目标类 0）", H2),
        tbl([
            ["组", "模型", "干净 ACC", "原水印命中率", "新触发器命中率", "D0"],
            ["① BadNet\nM=2,000", "我们的方法（移除后）", "85.50%", "12.50%", "98.50%", "1.2564"],
            ["", "干净模型（无水印）", "93.60%", "10.00%", "27.50–31.00%", "1.5903"],
            ["② WM_noise\nM=4,000", "我们的方法（移除后）", "86.75%", "5.50%", "98.33%", "1.4914"],
            ["", "干净模型（无水印）", "93.60%", "10.00%", "31.50–34.00%", "1.5864"],
            ["③ WM_content\nM=2,000", "我们的方法（移除后）", "83.00%", "0.00%", "99.33%", "1.2625"],
            ["", "干净模型（无水印）", "84.80%", "0.50%", "5.00–6.00%", "1.9361"],
        ], [3.05 * cm, 3.3 * cm, 1.85 * cm, 2.55 * cm, 3.15 * cm, 1.85 * cm], hl_rows=(1, 3, 5)),
        Spacer(1, 0.15 * cm),
        Paragraph("读法：三组的「原水印命中率」都落在 0–12.5%，与随机 10% 同级 → 原水印在这三个移除模型上都不再生效；"
                  "差别在于<b>新触发器</b>是否只在移除模型上有效。", BODY),

        Paragraph("3. 稳定性（同一移除模型上重复独立求解）", H2),
        Paragraph("• ①BadNet 重复 2 次：移除模型 98.50 / 98.50%，干净模型 31.00 / 27.50%，D_new 0.01649 / 0.01740。", BODY),
        Paragraph("• ②WM_noise 重复 3 次：移除模型 98.50 / 98.50 / 98.00%，干净模型 33.00 / 31.50 / 34.00%，"
                  "D_new 0.01761 / 0.01777 / 0.01828。", BODY),
        Paragraph("• ③WM_content 重复 3 次：移除模型 99.00 / 99.50 / 99.50%，干净模型 5.50 / 6.00 / 5.00%，"
                  "D_new 0.01504 / 0.01347 / 0.01624。", BODY),

        Paragraph("4. 结论", H2),
        Paragraph("① <b>三组的水印都被移除了</b>：原水印命中率 12.50% / 5.50% / 0.00%（干净模型上 10.00% / 10.00% / 0.50%），"
                  "全部落在随机 10% 附近；D0 从水印教师的 0.01 量级涨到 1.26–1.49，说明「触发器→类 0」这条映射已经不存在。", BODY),
        Paragraph("② <b>①BadNet 与 ②WM_noise 的新触发器是可迁移的对抗图案</b>：同一张新图打到从未加水印的干净模型上仍有 "
                  "27.50–31.00% 与 31.50–34.00%，远高于随机 10% —— 所以「能重激活」不等于「水印还在」。", BODY),
        Paragraph("③ <b>③WM_content 的新触发器是模型特异的</b>：在移除模型上 99.33%，在干净模型上只有 5.00–6.00%"
                  "（≤随机 10%）。这不能反过来证明水印残留 —— 干净模型同样能被优化出 98.5% 的图（上一轮 T_clean 对照），"
                  "只是不通用。", BODY),
        Paragraph("④ <b>对判据的结论</b>：单看 RA 会把任意模型都判成「还有水印」；正确做法是同时报告干净模型命中率，"
                  "并用原水印命中率与 D0 作为「水印是否还在」的直接证据。", BODY),
        Spacer(1, 0.1 * cm),
        Paragraph("口径：n=200 张测试图、目标类 0；新触发器 PGD+TV（λ=2e-3, γ=1e-2, 300 步, 5 重启）；"
                  "干净模型=同配方 200 轮、从未加水印的 VGG16（93.60% / content 架构 84.80%）；"
                  "② 的移除权重为 seed0 单次重跑（ACC 86.75%，主表 3-seed 90.25%），不影响同机对照。", FOOT),
    ]
    SimpleDocTemplate(OUT, pagesize=A4, leftMargin=1.9 * cm, rightMargin=1.9 * cm,
                      topMargin=1.6 * cm, bottomMargin=1.4 * cm,
                      title="水印重激活检验-VGG16三组").build(story)
    print("saved:", OUT, os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    build()
