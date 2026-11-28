# -*- coding: utf-8 -*-
"""生成《水印重激活实验》PDF（2 组 × 2 辅助数据 + 特异性对照 + 结论）。"""
import csv
import io
import os

import table2png

OUT = "reactdoc"
os.makedirs(OUT, exist_ok=True)

HDR = ["模型 / 方法", "ACC", "ASR_orig", "D0", "RA", "PSNR", "SSIM", "备注"]
CW = [0.250, 0.075, 0.115, 0.075, 0.075, 0.080, 0.070, 0.260]


def load(p):
    with io.open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def num(v, nd=2):
    try:
        return ("%." + str(nd) + "f") % float(v)
    except Exception:
        return str(v)


R18 = {r["Tag"]: r for r in load("react_r18.csv")}
VGG = {r["Tag"]: r for r in load("react_vgg.csv")}
SR = {r["Tag"]: r for r in load("spec_r18.csv")}
SV = {r["Tag"]: r for r in load("spec_vgg.csv")}

NAMES = [("ft_small", "FT-small（伪标签）"), ("ft_large", "FT-large（REFIT-Basic）"),
         ("ewc", "EWC"), ("au", "AU"), ("prune", "Fine-pruning"),
         ("gb", "Gaussian blur"), ("ours", "Ours（CW-WR）")]

pages = []


def main_table(gtag, aux, aux_name, teacher_tag, clean_tag, fname, mtag, net):
    D = R18 if gtag == "r18" else VGG
    rows = []
    for tag, label in [(teacher_tag, "水印教师（上界）"), (clean_tag, "干净对照（无水印）")]:
        r = D[tag]
        rows.append([label, num(r["Init_ACC"]), num(r["ASR_orig"], 1), num(r["D0"], 4),
                     num(r["RA"], 1), num(r["PSNR"]), num(r["SSIM"], 3), "—"])
    for key, label in NAMES:
        tag = "%s_%s_%s" % (gtag, aux, key)
        if tag not in D:
            continue
        r = D[tag]
        asr0, acc = float(r["ASR_orig"]), float(r["Init_ACC"])
        note = "已移除水印"
        if asr0 >= 30:
            note = "无效移除（ASR 高）"
        elif acc < 60:
            note = "ACC 偏低（<60）"
        if key == "ours":
            note = "本方法"
        rows.append([label, num(acc), num(asr0, 1), num(r["D0"], 4), num(r["RA"], 1),
                     num(r["PSNR"]), num(r["SSIM"], 3), note])
    p = os.path.join(OUT, fname + ".png")
    table2png.render(
        title="水印重激活（RA）· %s · 辅助数据 = %s" % (net, aux_name),
        subtitle="σ=0.10 全图高斯噪声水印（seed 2018）｜M=%s｜PGD+TV（λ=2e-3, γ=1e-2, 300 步, 5 重启）" % mtag,
        header=HDR, rows=rows, out=p, col_w=CW,
        highlight_rows=[len(rows) - 1],
        note="D0=‖f(x_wm;θ')−y_wm‖²（越小说明原始触发器还能激活水印）；RA=新触发器判成水印目标类的比例。"
             "Gaussian blur 等输入预处理不改模型，原始 ASR 仍 100%，属无效移除，仅作对照。")
    pages.append(p)


# 第 1 页
rows1 = [
    ["检测 D0", "D0 = ‖f(x_wm;θ') − y_wm‖²", "教师≈0.009；移除后≈1.4–1.7"],
    ["重激活目标", "min_x ½‖f(x;θ')−y_wm‖² + λ[½‖x−x_ref‖² + γ·TV(x)]", "x 限制在合法像素区间，TV 用平滑版"],
    ["优化器", "sign-PGD + 早停（D≤0.02）", "lr=8e-3，λ=2e-3，γ=1e-2，≤300 步，5 重启"],
    ["RA", "新触发器被判成水印目标类的比例", "论文口径：Nie et al., ACM TIST 2026, Eq.27"],
    ["PSNR / SSIM", "触发图与干净图的差异", "越高越像正常图片"],
    ["对照", "教师 / 干净模型 / 任意目标类 / 随机初始化", "判断 RA 是否只反映水印残留"],
]
p1 = os.path.join(OUT, "p1_setting.png")
table2png.render(
    title="水印重激活实验：口径、公式与指标",
    subtitle="对应 Nie et al., “Delete but Not Gone: Reactivation of Neural Network Watermarks”, ACM TIST 17(3):66, 2026",
    header=["环节", "定义 / 公式", "说明"], rows=rows1, out=p1, col_w=[0.16, 0.46, 0.38],
    note="固定白盒设定（可反传）；黑盒 ZO/SPSA 版本未做。模型、辅助数据与评测代码与主实验一致。")
pages.append(p1)

main_table("r18", "test", "CIFAR-10 测试图", "r18_teacher", "r18_clean_control", "p2_r18_c10", "10,000", "ResNet18")
main_table("r18", "other", "CIFAR-100 测试图", "r18_teacher", "r18_clean_control", "p3_r18_c100", "10,000", "ResNet18")
main_table("vgg", "test", "CIFAR-10 测试图", "vgg_teacher", "vgg_clean_control", "p4_vgg_c10", "4,000", "VGG16")
main_table("vgg", "other", "CIFAR-100 测试图", "vgg_teacher", "vgg_clean_control", "p5_vgg_c100", "4,000", "VGG16")

# 特异性对照
rows6 = []
for label, key in [("C1 随机初始化（从未训练）", "C1_random_init_target0"),
                   ("C2 已移除模型·目标类 7（非水印类）", "C2_removed_target7"),
                   ("C3 水印教师·目标类 7", "C3_teacher_target7"),
                   ("C4a 已移除模型·目标类 0", "C4a_removed_target0"),
                   ("C4b 水印教师·目标类 0", "C4b_teacher_target0")]:
    rows6.append([label, num(SR[key]["ACC"]), num(SR[key]["D0"], 4), num(SV[key]["RA"], 1),
                  num(SR[key]["RA"], 1), "—"])
for label, key in [("C4c 移除模型触发器 → 教师", "C4c_x(removed)->teacher"),
                   ("C4d 教师触发器 → 移除模型", "C4d_x(teacher)->removed"),
                   ("C4e 纯噪声 → 教师", "C4e_pure_noise->teacher")]:
    rows6.append([label, "—", "—", num(SV[key]["RA"], 1), num(SR[key]["RA"], 1), "迁移"])
rows6.append(["C5 干净对照模型（无水印，同流程）", num(R18["r18_clean_control"]["Init_ACC"]),
              num(R18["r18_clean_control"]["D0"], 4), num(VGG["vgg_clean_control"]["RA"], 1),
              num(R18["r18_clean_control"]["RA"], 1), "关键阴性对照"])
p6 = os.path.join(OUT, "p6_specificity.png")
table2png.render(
    title="RA 测到了什么：5 组特异性对照",
    subtitle="若 RA 反映水印残留，则无水印模型不应被重激活、随机目标类也不应成功",
    header=["对照", "ACC (%)", "D0", "RA (%)·VGG16", "RA (%)·R18", "说明"],
    rows=rows6, out=p6, col_w=[0.34, 0.10, 0.10, 0.15, 0.15, 0.16],
    highlight_rows=[len(rows6) - 1],
    note="C2 与 C5 都能到 98~100% → 该 RA 本质是定向对抗样本的可解性，不能作为水印残留证据。")
pages.append(p6)

# 结论
rows7 = [
    ["原始水印", "D0=1.44–1.72（教师 0.009）；ASR 6–10%", "映射已破坏，不是「藏起来」"],
    ["是否可重激活", "能；RA 98–100%（与教师同级）", "但见下行"],
    ["RA 是否水印证据", "否：干净模型 99%，随机类 98–100%", "由定向对抗样本解释"],
    ["对本方法的意义", "破坏「触发器→目标类」映射本身", "没有可被重新合成的残留水印"],
    ["论文写法建议", "RA 须配 D0、ASR_orig 与干净对照", "否则会被质疑「任何模型都能被对抗攻击」"],
]
p7 = os.path.join(OUT, "p7_conclusion.png")
table2png.render(
    title="结论：本方法移除后不存在可被重激活的水印",
    subtitle="附对「重激活」范式的批评性观察（含阴性对照）",
    header=["问题", "实测", "解释 / 建议"], rows=rows7, out=p7, col_w=[0.155, 0.505, 0.340],
    note="仅白盒；黑盒 ZO 版本与全部 6 组 × 2 辅助的扩展留作后续工作。")
pages.append(p7)

from PIL import Image
imgs = [Image.open(p).convert("RGB") for p in pages]
pdf = "水印重激活实验_RA与特异性对照.pdf"
imgs[0].save(pdf, save_all=True, append_images=imgs[1:], resolution=200.0)
print("saved:", pdf, len(imgs), "pages", round(os.path.getsize(pdf) / 1e6, 2), "MB")
