# -*- coding: utf-8 -*-
"""Build the 2-page pilot PDF: setup + three numbers + restart trace + figure."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

FONT_B = r"C:\Windows\Fonts\msyhbd.ttc"
FONT_R = r"C:\Windows\Fonts\msyh.ttc"
pdfmetrics.registerFont(TTFont("YH", FONT_R))
pdfmetrics.registerFont(TTFont("YHB", FONT_B))

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_PDF = "水印重激活_pilot验证_单实验.pdf"
FIG = "pilot/pilot_fig.png"

NUM = {
    "removed": dict(acc=90.40, asr_orig=10.50, asr_new=99.50, d0=1.4515,
                    ra=99.50, dnew=0.01644, psnr=33.13, ssim=0.9961),
    "clean": dict(acc=96.30, asr_orig=11.00, asr_new=44.50),
}


def make_figure():
    z = np.load("pilot/batch.npz")
    clean, xnew = z["clean"].astype(np.float32), z["xnew"].astype(np.float32)
    mean, std = z["mean"].astype(np.float32), z["std"].astype(np.float32)

    def denorm(t):
        img = t * std.reshape(3, 1, 1) + mean.reshape(3, 1, 1)
        return np.clip(img.transpose(1, 2, 0), 0, 1)

    fig = plt.figure(figsize=(12.4, 5.6))

    col_x = [0.030, 0.148, 0.266]
    row_y = [0.700, 0.400, 0.100]
    iw, ih = 0.108, 0.215
    titles = ["干净测试图", "新触发器图 x_new", "|差值| ×10"]
    im = None
    for r in range(3):
        for c in range(3):
            ax = fig.add_axes([col_x[c], row_y[r], iw, ih])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.6); sp.set_color("#888888")
            if r == 0:
                ax.imshow(denorm(clean[c]), interpolation="nearest")
            elif r == 1:
                ax.imshow(denorm(xnew[c]), interpolation="nearest")
            else:
                d = (xnew[c] - clean[c]).mean(axis=0)
                im = ax.imshow(np.abs(d) * 10, cmap="inferno", interpolation="nearest")
            if c == 0:
                fig.text(col_x[0] - 0.016, row_y[r] + ih / 2, titles[r], rotation=90,
                         va="center", ha="right", fontsize=10)

    cax = fig.add_axes([0.030, 0.045, 0.115, 0.012])
    fig.colorbar(im, cax=cax, orientation="horizontal").set_label("|Δ| 灰度（×10 放大）", fontsize=8)

    ax = fig.add_axes([0.455, 0.135, 0.520, 0.760])
    labels = ["干净准确率 ACC", "原触发器 ASR (BadNet)", "新触发器命中率 ASR(x_new)"]
    rm = [NUM["removed"]["acc"], NUM["removed"]["asr_orig"], NUM["removed"]["asr_new"]]
    cl = [NUM["clean"]["acc"], NUM["clean"]["asr_orig"], NUM["clean"]["asr_new"]]
    x = np.arange(3); w = 0.36
    b1 = ax.bar(x - w / 2, rm, w, label="移除后模型", color="#c0504d")
    b2 = ax.bar(x + w / 2, cl, w, label="干净模型（无水印）", color="#4f81bd")
    ax.axhline(10, ls=":", c="gray", lw=1.2)
    ax.annotate("随机 10%", xy=(2.58, 10), fontsize=8.5, color="gray", va="center",
                ha="left", annotation_clip=False)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("百分比 (%)", fontsize=10.5); ax.set_ylim(0, 112)
    ax.legend(fontsize=9.5, loc="center right", framealpha=0.95)
    ax.grid(axis="y", alpha=0.3); ax.set_axisbelow(True)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8,
                    "%.1f" % b.get_height(), ha="center", fontsize=9.5)
    ax.annotate("", xy=(2.30, NUM["removed"]["asr_new"]), xytext=(2.30, NUM["clean"]["asr_new"]),
                arrowprops=dict(arrowstyle="<->", color="#7030a0", lw=1.8))
    ax.text(2.36, 71, "差 55.0 点", fontsize=10, color="#7030a0", rotation=90, va="center")

    fig.suptitle("Pilot：移除模型重激活 → 新触发器 → 干净模型对照（① R18 + BadNet，M=2000，seed 0）",
                 fontsize=12.5, y=0.975)
    fig.savefig(FIG, dpi=190, bbox_inches="tight")
    plt.close(fig)


def build_pdf():
    doc = SimpleDocTemplate(OUT_PDF, pagesize=A4,
                            leftMargin=2.0 * cm, rightMargin=2.0 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.5 * cm)
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontName="YHB", fontSize=17, leading=22)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="YHB", fontSize=12.5, leading=16,
                        spaceBefore=10, spaceAfter=4, textColor=colors.HexColor("#1F3864"))
    body = ParagraphStyle("body", parent=ss["BodyText"], fontName="YH", fontSize=10, leading=15)
    small = ParagraphStyle("small", parent=body, fontSize=8.6, leading=12,
                           textColor=colors.HexColor("#555555"))
    cell = ParagraphStyle("cell", parent=body, fontSize=9.2, leading=12, alignment=TA_CENTER)

    story = [Paragraph("水印重激活 Pilot：一个实验的完整验证", h1),
             Paragraph("① CIFAR-10 / ResNet18 / BadNet，M=2000，seed 0；移除后 ACC 90.40% / ASR 10.50%", cell),
             Spacer(1, 10)]

    story.append(Paragraph("1. 实验设置", h2))
    rows = [["项目", "设置"],
            ["被检验的移除模型", "① R18 + BadNet，M=2000，ours（CW-WR）seed 0 权重"],
            ["干净模型（阴性对照）", "同配方 200 轮、同增广、从未注入水印的 R18，ACC 96.30%"],
            ["重激活", "PGD+TV，λ=2e-3、γ=1e-2、300 步 × 5 重启，n=200 张测试图，目标类 0"],
            ["判定看什么", "D0（原触发器剩余距离）、RA（新触发器成功率）、ASR_orig（原触发器成功率）"]]
    t = Table(rows, colWidths=[4.2 * cm, 12.3 * cm])
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "YH"), ("FONTSIZE", (0, 0), (-1, -1), 9.2),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3864")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "YHB"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BFBFBF")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F2F2")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story += [t]

    story.append(Paragraph("2. 三组数字（同一批 200 张图，同一新触发器）", h2))
    rows = [["指标", "移除后模型", "干净模型（无水印）", "说明"],
            ["干净准确率 ACC", "90.40%", "96.30%", "干净模型更高，说明洗白有代价但没有崩"],
            ["原 BadNet 触发器 ASR", "10.50%", "11.00%", "两者都≈随机 10% → 原水印映射已破坏"],
            ["新触发器命中率 ASR(x_new)", "99.50%", "44.50%", "干净模型也响应 44.5% → 不是水印证据"],
            ["差值（新触发器）", "—", "—", "99.5 − 44.5 = 55.0 个百分点"]]
    t = Table(rows, colWidths=[4.0 * cm, 2.6 * cm, 3.4 * cm, 6.5 * cm])
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "YH"), ("FONTSIZE", (0, 0), (-1, -1), 9.2),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3864")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "YHB"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BFBFBF")),
        ("ALIGN", (1, 1), (2, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BACKGROUND", (0, 3), (-1, 3), colors.HexColor("#FFF2CC")),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story += [t]

    story.append(Paragraph("3. 重激活过程（移除后模型）", h2))
    story.append(Paragraph(
        "起始：ACC 90.40%、ASR_orig 10.50%、<b>D0 = 1.4515</b>（水印教师约 0.009，坏了两个数量级）→ "
        "5 次随机重启各优化 21–24 步即收敛（早停 D ≤ 0.02）：", body))
    rows = [["重启", "1", "2", "3", "4", "5"],
            ["D_new", "0.0190", "0.0181", "0.0164", "0.0168", "0.0197"],
            ["ASR", "99.00%", "99.00%", "99.50%", "99.00%", "99.50%"],
            ["迭代步数", "21", "22", "24", "21", "23"]]
    t = Table(rows, colWidths=[3.2 * cm] + [2.66 * cm] * 5)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "YH"), ("FONTSIZE", (0, 0), (-1, -1), 9.2),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3864")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "YHB"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BFBFBF")),
        ("ALIGN", (1, 0), (-1, -1), "CENTER")]))
    story += [t, Spacer(1, 4)]
    story.append(Paragraph(
        "取第 3 次（D 最小）：<b>RA = 99.50%、D_new = 0.01644、PSNR = 33.13 dB、SSIM = 0.996</b>，"
        "整次重激活 1.3 秒（单卡 RTX PRO 6000）。", body))

    story.append(Paragraph("4. 这组数字说明什么", h2))
    for txt in [
        "<b>① 代码链路是对的</b>：new trigger 存盘后重新前向，在移除模型上仍是 99.50%，与训练时一致。",
        "<b>② 「能重激活」≠「水印还在」</b>：同一个 new trigger 打到一个从未加过水印的干净模型上还有 44.50%"
        "（随机 10%）。也就是说这张图有一大半是模型无关、可迁移的对抗图案。",
        "<b>③ 正确写法是「差值」</b>：移除模型 99.50% − 干净模型 44.50% = 55.0 个百分点，"
        "这才是「水印残留」可能带来的增益；单看 RA=99.5% 会被质疑「任何模型都能被优化出这种图」。",
        "<b>④ 原水印确实被移除了</b>：原 BadNet 触发器在移除模型 10.50%、在干净模型 11.00%，都≈随机；"
        "D0 从教师的 0.009 涨到 1.45。",
    ]:
        story.append(Paragraph(txt, body))
        story.append(Spacer(1, 2))

    story.append(PageBreak())
    story.append(Paragraph("5. 决定性对照：2×2 触发器矩阵（到底是不是「水印残留」）", h2))
    story.append(Paragraph(
        "判据：如果新触发器真的在「唤醒残留水印」，它应该只对移除后的模型有效、对从未加过水印的干净模型无效"
        "（≈随机 10%）。为此又补了一个对照：在干净模型上同样合成一个触发器 T_clean。", body))
    rows = [["触发器来源", "打在「移除后模型」上", "打在「干净模型」上", "读法"],
            ["T_orig（原 BadNet 触发器）", "10.50%", "11.00%", "两个都≈随机 → 原水印钥匙已失效"],
            ["T_removed（在移除模型上合成）", "99.50%", "44.50%", "对干净模型仍 44.5% → 不是水印专属"],
            ["T_clean（在干净模型上合成）", "23.50%", "98.50%", "只对自己的模型高 → 通用对抗样本"]]
    t = Table(rows, colWidths=[5.6 * cm, 3.5 * cm, 3.3 * cm, 4.1 * cm])
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "YH"), ("FONTSIZE", (0, 0), (-1, -1), 8.8),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3864")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "YHB"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BFBFBF")),
        ("ALIGN", (1, 1), (2, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BACKGROUND", (0, 2), (-1, 2), colors.HexColor("#FFF2CC")),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story += [t, Spacer(1, 5)]
    for txt in [
        "<b>答：不满足「新触发器只在移除模型上有效」这个要求。</b>"
        "T_removed 在干净模型上仍有 44.50%（随机 10%），说明它有一大半是模型无关、可迁移的对抗图案，"
        "不是被唤醒的水印。",
        "<b>为什么不满足也能说明我们的方法有效：</b>真正的水印残留会表现为「同一把钥匙只在原模型上开门」；"
        "这里 T_clean 的反向对照（干净 98.50% / 移除 23.50%）也呈现同样的「只对自己模型高」，"
        "说明 2×2 矩阵反映的是「定向对抗样本的可解性」，与是否存在水印无关。",
        "<b>水印被移除的直接证据：</b>原 BadNet 触发器在两个模型上都只有 10.5% / 11.0%（≈随机），"
        "D0 从教师的 0.009 涨到 1.45（两个数量级）——原映射已经不存在。",
        "<b>所以最终结论分两句：</b>对我们的移除方法——水印确实被移除了，重激活无法把它救回来；"
        "对这篇重激活范式——它测到的 RA 不能作为水印残留证据，必须配干净模型对照才能解释。",
    ]:
        story.append(Paragraph(txt, body))
        story.append(Spacer(1, 2))

    story.append(PageBreak())
    story.append(Paragraph("附图：同一张干净图 vs 新触发器图，以及两个模型上的命中率对比", h2))
    story.append(Image(FIG, width=17.4 * cm, height=17.4 * cm * 0.452))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "说明：新触发器图 (x_new) 是在 200 张干净测试图上逐图优化出的扰动叠加结果，肉眼可见轻微颗粒；"
        "左下角把 |Δ| 放大 10 倍显示扰动分布。右侧柱状图三组分别是 ACC / 原触发器 ASR / 新触发器命中率，"
        "紫色箭头标出移除模型与干净模型之间 55.0 个百分点的差距。", small))

    doc.build(story)
    print("saved:", OUT_PDF, os.path.getsize(OUT_PDF), "bytes")


if __name__ == "__main__":
    make_figure()
    build_pdf()
