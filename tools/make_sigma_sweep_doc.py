# -*- coding: utf-8 -*-
"""生成 ②R18+WM_noise / ④VGG16+WM_noise 在 σ=0.01/0.04/0.10 下的
   对比实验表 ×2 辅助数据 + 七配置消融表 ×2 辅助数据（每档 4 张表）。"""
import csv
import os
import statistics as st

from PIL import Image
import table2png as T

BASE = r"C:\Users\quan0\Downloads\deepseek_data-2026-11-17"
SRC = os.path.join(BASE, "noise3")
OUTDIR = os.path.join(BASE, "noise3doc")
os.makedirs(OUTDIR, exist_ok=True)

GROUPS = [
    # (key, 中文名, 模型, 目录名, M, 基准洗白说明)
    ("r18", "CIFAR-10 / ResNet18 / WM_noise（全图高斯噪声）", "ResNet18", "resnet18", "5,000",
     "洗白 12 轮 / lr 0.02；CW 100 步、lr 0.1、l2 1e-4、layer3"),
    ("vgg", "CIFAR-10 / VGG16 / WM_noise（全图高斯噪声）", "VGG16", "vgg16", "2,000",
     "洗白 4 轮 / lr 0.01；CW 默认超参"),
]
SIGMAS = ["0.01", "0.04", "0.10"]
AUX = [("test", "CIFAR-10 测试图"), ("other", "CIFAR-100 测试图")]

METH_ORDER = ["ft_small", "ft_large", "ewc", "au", "prune", "pst", "gb", "bd"]
METH_NAME = {
    "ft_small": "FT-small（伪标签）",
    "ft_large": "FT-large（REFIT-Basic）",
    "ewc": "EWC",
    "au": "AU",
    "prune": "Fine-pruning",
    "pst": "PST",
    "gb": "Gaussian blur",
    "bd": "Bit-depth reduction",
}
ABL_ORDER = [
    ("full", "完整（CE + KL + 特征）"),
    ("no_ce", "去掉 CE（跳过第 3 步遗忘）"),
    ("no_kl", "去掉 KL（恢复只剩特征）"),
    ("no_feat", "去掉特征（恢复只剩 KL）"),
    ("no_ce_kl", "去掉 CE + KL"),
    ("no_ce_feat", "去掉 CE + 特征"),
    ("no_kl_feat", "去掉 KL + 特征（只剩遗忘）"),
]


def load(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            r["ACC"] = float(r["ACC"])
            r["ASR"] = float(r["ASR"])
            r["Init_ACC"] = float(r["Init_ACC"])
            r["Init_ASR"] = float(r["Init_ASR"])
            rows.append(r)
    return rows


def ms(values):
    if len(values) == 1:
        return "%.2f" % values[0]
    return "%.2f ± %.2f" % (st.mean(values), st.stdev(values))


def verdict(acc, asr, init_acc):
    if acc < init_acc - 10:
        return "精度崩"
    if asr > 15:
        return "水印未去除"
    if acc >= init_acc - 5:
        return "双达标"
    return "精度偏低"


def pages_for(group_key, model, low, M, recipe):
    pages = []
    for sig in SIGMAS:
        d = os.path.join(SRC, low, sig)
        # 教师数值（任取一行）
        probe = load(os.path.join(d, "reuse_test_s0_w12.csv")) or load(os.path.join(d, "reuse_test_s0_w4.csv"))
        if not probe:
            continue
        init_acc, init_asr = probe[0]["Init_ACC"], probe[0]["Init_ASR"]

        for aux, aux_cn in AUX:
            # ---------- 对比表 ----------
            reuse = []
            for s in (0, 1, 2):
                reuse += load(os.path.join(d, "reuse_%s_s%d_w12.csv" % (aux, s)))
                reuse += load(os.path.join(d, "reuse_%s_s%d_w4.csv" % (aux, s)))
            ours_acc = [r["ACC"] for r in reuse]
            ours_asr = [r["ASR"] for r in reuse]
            cmp_rows = load(os.path.join(d, "cmp_%s_%s_%s.csv" % (low, sig, aux)))
            by = {r["Method"]: r for r in cmp_rows}

            rows = [["后门水印（WM_noise）", "水印模型（未移除）", "%.2f" % init_acc, "%.2f" % init_asr]]
            best_note = ""
            cand = []
            for m in METH_ORDER:
                if m not in by:
                    continue
                r = by[m]
                rows.append(["后门水印（WM_noise）", METH_NAME[m], "%.2f" % r["ACC"], "%.2f" % r["ASR"]])
                if r["ASR"] <= 15:
                    cand.append((r["ACC"], METH_NAME[m]))
            rows.append(["后门水印（WM_noise）", "Ours（CW-WR）", ms(ours_acc), ms(ours_asr)])
            if cand:
                best = max(cand)
                best_note = "本表 ASR ≤ 15%% 的基线里 ACC 最高者：%s（%.2f）。" % (best[1], best[0])
            mark = []
            for i, r in enumerate(rows):
                if r[1].startswith("Ours"):
                    mark.append(i)
            note = ("基线均为单次运行（seed 0），需标签时一律使用被攻击模型的伪标签；Ours 为 3 seed 均值 ± 标准差。"
                    "判定线：ASR ≤ 15%。" + best_note +
                    "本组教师由 σ=%s 的全图固定高斯噪声注入（seed 2018）训练，教师 ASR=%.2f%%。" % (sig, init_asr))
            if init_asr < 50:
                note += "注意：σ=%s 下教师几乎学不到该水印（ASR 接近随机 10%%），『移除』任务本身退化。" % sig
            p = T.render(
                "去水印方法对比 · %s" % ("ResNet18" if model == "ResNet18" else "VGG16"),
                "σ = %s（M = %s）｜水印模型 ACC %.2f / ASR %.2f；辅助数据 = %s，%s 张，无标签"
                % (sig, M, init_acc, init_asr, aux_cn, M),
                ["水印类型", "方法", "干净准确率 ACC ↑ (%)", "水印成功率 ASR ↓ (%)"],
                rows, os.path.join(OUTDIR, "cmp_%s_%s_%s.png" % (group_key, sig, aux)),
                col_w=[0.20, 0.34, 0.23, 0.23], highlight_rows=mark, note=note)
            pages.append(os.path.join(OUTDIR, "cmp_%s_%s_%s.png" % (group_key, sig, aux)))

            # ---------- 消融表 ----------
            abls = {}
            for cfg, _lab in ABL_ORDER:
                f = os.path.join(d, "abl_%s_s0_%s.csv" % (aux, cfg))
                rr = load(f)
                if rr:
                    abls[cfg] = rr[0]
            arows = [["水印模型（未做移除）", "%.2f" % init_acc, "%.2f" % init_asr,
                      "—", "—", "基准", "—"]]
            mark = []
            for cfg, lab in ABL_ORDER:
                if cfg == "full":
                    acc_s, asr_s = ms(ours_acc), ms(ours_asr)
                    dacc, dasr = "—", "—"
                    seedn = "3"
                elif cfg.startswith("no_ce"):
                    # 恒等短路：跳过第 3 步 → 学生=教师
                    acc_s, asr_s = "%.2f" % init_acc, "%.2f" % init_asr
                    dacc, dasr = "+%.2f" % (init_acc - st.mean(ours_acc)), "+%.2f" % (init_asr - st.mean(ours_asr))
                    seedn = "1（恒等）"
                elif cfg in abls:
                    r = abls[cfg]
                    acc_s, asr_s = "%.2f" % r["ACC"], "%.2f" % r["ASR"]
                    dacc = "%+.2f" % (r["ACC"] - st.mean(ours_acc))
                    dasr = "%+.2f" % (r["ASR"] - st.mean(ours_asr))
                    seedn = "1"
                else:
                    continue
                a_acc = float(acc_s.split(" ±")[0])
                a_asr = float(asr_s.split(" ±")[0])
                arows.append([lab, acc_s, asr_s, dacc, dasr, verdict(a_acc, a_asr, init_acc), seedn])
                if cfg == "full":
                    mark.append(len(arows) - 1)
            anote = ("M = %s；辅助数据 = %s，无标签、零先验。『完整』行取主表 3 seed 均值，其余配置为 seed 0 单次运行；"
                     "『去掉 CE』系列因跳过第 3 步、恢复阶段为恒等映射，等于水印模型本身（故 1 次确定性结果）。"
                     "判定：ACC 低于教师 10 分以上记『精度崩』，ASR > 15 记『水印未去除』，ASR ≤ 15 且 ACC ≥ 教师−5 记『双达标』。"
                     % (M, aux_cn))
            p = T.render(
                "三模块消融 · %s" % ("ResNet18" if model == "ResNet18" else "VGG16"),
                "σ = %s｜%s｜辅助数据 = %s，判定线 ASR ≤ 15%%" % (sig, recipe, aux_cn),
                ["配置", "ACC (%)", "ASR (%)", "ΔACC", "ΔASR", "判定", "seed"],
                arows, os.path.join(OUTDIR, "abl_%s_%s_%s.png" % (group_key, sig, aux)),
                col_w=[0.315, 0.135, 0.125, 0.095, 0.095, 0.145, 0.09],
                highlight_rows=mark, note=anote)
            pages.append(os.path.join(OUTDIR, "abl_%s_%s_%s.png" % (group_key, sig, aux)))
    return pages


def build_pdf(group_key, title, model, low, M, recipe):
    pages = pages_for(group_key, model, low, M, recipe)
    if not pages:
        print("no pages for", group_key)
        return None
    imgs = [Image.open(p).convert("RGB") for p in pages]
    pdf = os.path.join(BASE, "水印移除_%s_三档sigma_对比与消融.pdf" % group_key.upper())
    imgs[0].save(pdf, save_all=True, append_images=imgs[1:], resolution=200.0)
    print("saved:", pdf, len(pages), "pages")
    return pdf


if __name__ == "__main__":
    for gk, title, model, low, M, recipe in GROUPS:
        build_pdf(gk, title, model, low, M, recipe)
