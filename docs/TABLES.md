# 论文表格 ↔ 代码/结果 对应关系

| 论文中的表 | 生成脚本 | 原始 CSV |
| --- | --- | --- |
| 表 1 去水印方法对比（6 组 × 2 辅助） | `tools/make_group_tables.py`, `tools/make_final12`（原工程） | `out/cmp_<aux>/cmp_raw.csv`、`out/reuse_<aux>_s<seed>/wm_removal_raw.csv` |
| 表 2 七配置消融 | 同上 | `out/abl_<aux>_s0_<cfg>/abl_raw.csv` |
| 表 3 内容水印两组 | `code/wm_removal_cw.py` + `code/compare_content.py` | `out/content_*/*.csv` |
| 表 4 重激活 RA + 特异性对照 | `tools/make_react_doc.py` | `results/reactivation_*.csv`、`results/specificity_*.csv` |
| 图 1 噪声水印示意 | `tools/make_noise_fig.py` | — |
| 图 2 σ 阈值曲线 | `tools/make_local_study_fig.py` | `results/local_study_sigma.csv` |

## 判定规则（与论文一致）

```
if ACC < teacher_ACC - 10:      "collapse"      # 精度崩
elif ASR > 15:                  "not removed"   # 水印未去除
elif ACC >= teacher_ACC - 5:    "both satisfied"# 双达标
else:                           "accuracy low"  # 精度偏低
```

## 每个 M 的来历

M 是**攻击者可见的辅助数据量**，不是超参搜索出来的「最优值」，而是**达标线**倒逼标定：
①③⑤⑥ 用 2,000；② 用 10,000（2,000 时 C100 侧 ACC 89.33 < 90.30 不达标）；
④ 用 4,000（10,000 时 VGG 被洗崩到 11.38/99.83）。同一张表内所有方法与消融臂共用同一 M。
