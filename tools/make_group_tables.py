# -*- coding: utf-8 -*-
"""Build the four pages (cmp/abl x test/other) for group 2 (R18, M=10000) and group 4 (VGG16, M=4000)."""
from __future__ import annotations

import csv
import os
import statistics as st
import sys

from PIL import Image

ROOT = r"C:\Users\quan0\Downloads\deepseek_data-2026-11-17"
sys.path.insert(0, ROOT)
import table2png as T  # noqa: E402

OUT = os.path.join(ROOT, "final24")
os.makedirs(OUT, exist_ok=True)

GROUPS = {
    "r18": dict(
        src=os.path.join(ROOT, "noise3", "r18_m10000"),
        model="ResNet18", M="10,000", recipe="洗白 12 轮 / lr 0.02；CW 100 步、lr 0.1、l2 1e-4、layer3",
        sigma="0.10",
        abl_src=os.path.join(ROOT, "noise3", "r18_m10000"), abl_M="10,000",
    ),
    "vgg": dict(
        src=os.path.join(ROOT, "noise3", "vgg16_m4000"),
        model="VGG16", M="4,000", recipe="洗白 4 轮 / lr 0.01；CW 默认超参",
        sigma="0.10",
        abl_src=os.path.join(ROOT, "noise3", "vgg16_m4000"), abl_M="4,000",
    ),
}

AUX = [("test", "CIFAR-10 测试图"), ("other", "CIFAR-100 测试图")]
METH = [
    ("ft_small", "FT-small（伪标签）"),
    ("ft_large", "FT-large（REFIT-Basic）"),
    ("ewc", "EWC"),
    ("au", "AU"),
    ("prune", "Fine-pruning"),
    ("pst", "PST"),
    ("gb", "Gaussian blur"),
    ("bd", "Bit-depth reduction"),
]
ABL = [
    ("full", "完整（CE + KL + 特征）"),
    ("no_ce", "去掉 CE（跳过第 3 步遗忘）"),
    ("no_kl", "去掉 KL（恢复只剩特征）"),
    ("no_feat", "去掉特征（恢复只剩 KL）"),
    ("no_ce_kl", "去掉 CE + KL"),
    ("no_ce_feat", "去掉 CE + 特征"),
    ("no_kl_feat", "去掉 KL + 特征（只剩遗忘）"),
]


def load(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig") as fh:
        rows = []
        for r in csv.DictReader(fh):
            try:
                r["ACC"] = float(r["ACC"])
                r["ASR"] = float(r["ASR"])
            except (KeyError, TypeError, ValueError):
                continue
            rows.append(r)
        return rows


def ms(vals):
    m = st.mean(vals)
    s = st.stdev(vals) if len(vals) > 1 else 0.0
    return "%.2f ± %.2f" % (m, s)


def verdict(acc, asr, init_acc):
    if acc < init_acc - 10:
        return "精度崩"
    if asr > 15:
        return "水印未去除"
    if acc >= init_acc - 5:
        return "双达标"
    return "精度偏低"


def pages(gk, g):
    out = []
    src = g["src"]
    probe = load(os.path.join(src, "reuse_test_s0.csv"))
    init_acc, init_asr = float(probe[0]["Init_ACC"]), float(probe[0]["Init_ASR"])

    for aux, aux_cn in AUX:
        reuse = []
        for s in (0, 1, 2):
            reuse += load(os.path.join(src, "reuse_%s_s%d.csv" % (aux, s)))
        ours_acc = [r["ACC"] for r in reuse]
        ours_asr = [r["ASR"] for r in reuse]
        by = {r["Method"]: r for r in load(os.path.join(src, "cmp_%s_0.10_%s.csv" % (gk, aux)))}

        rows = [["触发器水印（WM_noise）", "水印模型（未移除）", "%.2f" % init_acc, "%.2f" % init_asr]]
        cand = []
        for key, label in METH:
            if key not in by:
                continue
            r = by[key]
            rows.append(["触发器水印（WM_noise）", label, "%.2f" % r["ACC"], "%.2f" % r["ASR"]])
            if r["ASR"] <= 15:
                cand.append((r["ACC"], label))
        rows.append(["触发器水印（WM_noise）", "Ours（CW-WR）", ms(ours_acc), ms(ours_asr)])
        mark = [i for i, r in enumerate(rows) if r[1].startswith("Ours")]
        best = max(cand) if cand else None
        note = ("基线均为单次运行（seed 0），需标签时一律使用被攻击模型的伪标签；Ours 为 3 seed 均值 ± 标准差。"
                "判定线：ASR ≤ 15%。")
        if best:
            note += "本表 ASR ≤ 15%% 的基线里 ACC 最高者：%s（%.2f）。" % (best[1], best[0])
        note += "本组教师由 σ=%s 的全图固定高斯噪声注入（seed 2018）训练，教师 ACC %.2f / ASR %.2f。" % (
            g["sigma"], init_acc, init_asr)
        p = T.render(
            "去水印方法对比 · %s" % g["model"],
            "σ = %s（M = %s）｜水印模型 ACC %.2f / ASR %.2f；辅助数据 = %s（%s 张，无标签）"
            % (g["sigma"], g["M"], init_acc, init_asr, aux_cn, g["M"]),
            ["水印类型", "方法", "干净准确率 ACC ↑ (%)", "水印成功率 ASR ↓ (%)"],
            rows, os.path.join(OUT, "cmp_%s_%s.png" % (gk, aux)),
            col_w=[0.20, 0.34, 0.23, 0.23], highlight_rows=mark, note=note)
        out.append(os.path.join(OUT, "cmp_%s_%s.png" % (gk, aux)))

        abls = {}
        for cfg, _ in ABL:
            asrc = g.get("abl_src", src)
            rr = (load(os.path.join(asrc, "abl_%s_s0_%s.csv" % (aux, cfg)))
                  or load(os.path.join(asrc, "abl_%s_%s.csv" % (aux, cfg))))
            if rr:
                abls[cfg] = rr[0]
        asrc0 = g.get("abl_src", src)
        ab_reuse = []
        for s in (0, 1, 2):
            ab_reuse += (load(os.path.join(asrc0, "reuse_%s_s%d.csv" % (aux, s)))
                         or load(os.path.join(asrc0, "reuse_%s_s%d_w12.csv" % (aux, s))))
        if ab_reuse:
            ours_acc_a = [r["ACC"] for r in ab_reuse]
            ours_asr_a = [r["ASR"] for r in ab_reuse]
        else:
            ours_acc_a, ours_asr_a = ours_acc, ours_asr
        arows = [["水印模型（未做移除）", "%.2f" % init_acc, "%.2f" % init_asr, "—", "—", "基准", "—"]]
        mark = []
        for cfg, lab in ABL:
            if cfg == "full":
                acc_s, asr_s = ms(ours_acc_a), ms(ours_asr_a)
                dacc, dasr, seedn = "—", "—", "3"
            elif cfg in ("no_ce", "no_ce_kl", "no_ce_feat"):
                acc_s, asr_s = "%.2f" % init_acc, "%.2f" % init_asr
                dacc = "%+.2f" % (init_acc - st.mean(ours_acc_a))
                dasr = "%+.2f" % (init_asr - st.mean(ours_asr_a))
                seedn = "1（恒等）"
            elif cfg in abls:
                r = abls[cfg]
                acc_s, asr_s = "%.2f" % r["ACC"], "%.2f" % r["ASR"]
                dacc = "%+.2f" % (r["ACC"] - st.mean(ours_acc_a))
                dasr = "%+.2f" % (r["ASR"] - st.mean(ours_asr_a))
                seedn = "1"
            else:
                continue
            a_acc = float(acc_s.split(" ±")[0])
            a_asr = float(asr_s.split(" ±")[0])
            arows.append([lab, acc_s, asr_s, dacc, dasr, verdict(a_acc, a_asr, init_acc), seedn])
            if cfg == "full":
                mark.append(len(arows) - 1)
        anote = ("M = %s；辅助数据 = %s，无标签、零先验。『完整』行取主表 3 seed 均值，其余配置为 seed 0 单次运行；"
                 "『去掉 CE』系列因跳过第 3 步、恢复阶段为恒等映射，等于水印模型本身（恒等 1 次确定性结果）。"
                 "判定：ACC 低于教师 10 分以上记『精度崩』，ASR > 15 记『水印未去除』，ASR ≤ 15 且 ACC ≥ 教师−5 记『双达标』；"
                 "与『完整』之差落在 1 个标准差内时按噪声处理，不宣称更优。"
                 % (g.get("abl_M", g["M"]), aux_cn))
        p = T.render(
            "三模块消融 · %s" % g["model"],
            "σ = %s｜%s｜辅助数据 = %s（M = %s），判定线 ASR ≤ 15%%" % (g["sigma"], g["recipe"], aux_cn, g.get("abl_M", g["M"])),
            ["配置", "ACC (%)", "ASR (%)", "ΔACC", "ΔASR", "判定", "seed"],
            arows, os.path.join(OUT, "abl_%s_%s.png" % (gk, aux)),
            col_w=[0.315, 0.135, 0.125, 0.095, 0.095, 0.145, 0.09], highlight_rows=mark, note=anote)
        out.append(os.path.join(OUT, "abl_%s_%s.png" % (gk, aux)))

    return out


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    made = {}
    for gk, g in GROUPS.items():
        if only and gk != only:
            continue
        ps = pages(gk, g)
        made[gk] = ps
        if not ps:
            print("skip", gk)
            continue
        imgs = [Image.open(p).convert("RGB") for p in ps]
        pdf = os.path.join(ROOT, "%s_sigma0.10_四张表_新M.pdf"
                           % ("第二组_R18_WMnoise" if gk == "r18" else "第四组_VGG16_WMnoise"))
        imgs[0].save(pdf, save_all=True, append_images=imgs[1:], resolution=200.0)
        print("saved:", pdf, len(ps), "pages")
    return made


if __name__ == "__main__":
    main()
