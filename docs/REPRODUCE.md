# 完整复现步骤

> 所有命令都在**工程根目录**执行；`PY` 指 python 解释器，`DATA_DIR_TV` 指 torchvision 版 CIFAR 数据目录。

## 0. 环境

```bash
pip install -r requirements.txt
export DATA_DIR_TV=/root/data_tv          # cifar-10-batches-py/ + cifar-100-python/
export PY=/root/miniconda3/bin/python
export CODE=code
```

单卡 24 GB 即可跑；VGG16（M=2,000）单次移除约 100 s，ResNet18（M=10,000）约 24 min。

## 1. 六组实验一览（论文表 1/2）

| # | 骨干 | 水印 | 触发器定义 | M | 洗白 |
| --- | --- | --- | --- | --- | --- |
| ① | ResNet18 | BadNet | 右下 3×3 白块 | 2,000 | 3 轮 / lr 0.01 |
| ② | ResNet18 | WM_noise σ=0.10 | 全图固定高斯噪声（seed 2018） | 10,000 | 12 轮 / lr 0.02（seed2: 16 / 0.03） |
| ③ | VGG16 | BadNet | 同上 | 2,000 | 3 轮 / lr 0.01 |
| ④ | VGG16 | WM_noise σ=0.10 | 同上 | 4,000 | 4 轮 / lr 0.01 |
| ⑤ | ResNet18 | WM_content | 源类图上叠 “TEST”，标签→0 | 2,000 | 3 轮 / lr 0.01 |
| ⑥ | VGG16 | WM_content | 同上 | 2,000 | 4 轮 / lr 0.01（C100 辅助：6 / 0.013） |

CW 超参统一：`--cw-steps 100 --cw-lr 0.1 --cw-l2 1e-4 --feat-layer layer3`；恢复统一：`--rec-epochs 20 --rec-lr 0.01 --rec-w-kl 2 --rec-w-feat 1 --rec-w-ce 0`。
消融的 `--wash-lr/--wash-mult`：ResNet18 用 `0.02 / 4`，VGG16 用 `0.01 / 2`。

## 2. 逐个复现

```bash
# 教师（200 轮，含 10% 注水）
bash scripts/01_train_teacher.sh ResNet18 0.10 0.1     # ②
bash scripts/01_train_teacher.sh VGG16    0.10 0.01    # ④

# 移除：3 seed × 2 种辅助数据
for AUX in test other; do for S in 0 1 2; do
  bash scripts/02_remove_ours.sh ResNet18 10000 ${AUX} ${S}; done; done

# 七配置消融（M 与主表一致；no_ce* 三个配置是恒等短路，可直接复用教师数字）
for AUX in test other; do for CFG in full no_ce no_kl no_feat no_ce_kl no_ce_feat no_kl_feat; do
  bash scripts/03_ablation.sh ResNet18 10000 ${AUX} 0 ${CFG}; done; done

# 8 个基线（同一教师、同一批辅助数据、同一评测代码）
for AUX in test other; do bash scripts/04_baselines.sh ResNet18 10000 ${AUX}; done
```

⑤⑥ 用 `code/wm_removal_cw.py` 与 `code/compare_content.py`（同样的三步流程，触发器换成 “TEST”）：

```bash
$PY code/wm_removal_cw.py --datasets CIFAR-10 --model ResNet18 --M 2000 --teacher-ckpt ckpt/teacher_content_r18.pt \
   --aux-source test --method cw --poison-mode wm_target --rec-w-ce 0 --out-dir out/content_r18
```

## 3. 重激活实验（论文第 6 节）

```bash
# 教师 / 干净对照 / 已移除模型都要先有 ckpt
bash scripts/05_reactivation.sh ResNet18 ckpt/teacher_ResNet18_s0.10/ckpt/teacher_CIFAR-10_ResNet18_WMNoise_s0.pt teacher
bash scripts/06_clean_control.sh ResNet18 10000
$PY code/specificity.py --group r18 --n 50 --iters 150 --restarts 1 --out out/react/spec_r18.csv
```

生成表格（PNG/PDF）：

```bash
$PY tools/make_group_tables.py r18      # ② 的 4 张表
$PY tools/make_react_doc.py             # 重激活 7 页 PDF
```

## 4. 噪声强度研究（本仓库 relocal 部分）

```bash
$PY code/local_study_wmnoise.py --epochs 40    # 2 万张、小 CNN、σ 阈值扫描
$PY tools/make_noise_fig.py                    # σ=0.01/0.10 的加噪示意图
$PY tools/make_local_study_fig.py              # σ–ASR 曲线
```

## 5. 常见坑

* `WM_noise` 依赖环境变量：**必须** `export WM_NOISE_PATCH=0 WM_NOISE_SIGMA=0.10 WM_NOISE_SEED=2018`，
  否则退回旧的 8×8 块替换模式，教师 ASR 只有 11%。
* `--rec-w-ce > 0` 且 `--aux-mode test/other` 时会用占位标签训练 → ACC 崩，保持 0。
* `--poison-mode wm_target`（内容水印）必须显式传，默认值不是它。
* 消融里 `wash_epochs=0` 会走恒等短路（等于教师），这是设计而非 bug，可用于核对。
