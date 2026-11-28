# -*- coding: utf-8 -*-
"""
水印移除实验（本地 PyCharm 版）

水印方法（取自论文）：
  Jialong Zhang et al., "Protecting Intellectual Property of Deep Neural Networks
  with Watermarking", ASIACCS 2018, DOI 10.1145/3196494.3196550.
  三种水印生成方式中的 **WM_content**：
    取源类 Ys 的训练图，叠加有意义的内容（此处为白色文字 "TEST"），
    把标签改成预定义目标类 Yd，与原始训练集一起训练 → 得到"带水印模型"。
  （论文 CIFAR-10 示例：automobile(Ys=1) -> airplane(Yd=0)，本脚本沿用）

移除方法：我们自己的 CW 洗白
  1) 在辅助数据（从训练集按 seed 采样 M 张，与测试集不重叠）上做 CW 攻击生成"毒药"；
  2) 用错误标签短程 SGD 洗白；
  3) KL 蒸馏 + 特征对齐 + 干净 CE 恢复。
  默认 W_ANTI=0，即不需要知道水印图案（对未知水印也适用）；加 --w-anti 1.0 则额外压制已知水印。

评测：
  ACC = 干净测试集准确率（越高越好）
  WSR = 水印成功率：Ys 类测试图 + "TEST" 被预测为 Yd 的比例（越低说明水印被移除得越彻底）

用法（PyCharm 里直接 Run，或终端）：
  python wm_removal_cw.py --datasets CIFAR-10                 # 先跑 CIFAR-10
  python wm_removal_cw.py --datasets CIFAR-100                # 再跑 CIFAR-100（自动续跑）
  python wm_removal_cw.py --datasets CIFAR-10 CIFAR-100 --epochs 40
  python wm_removal_cw.py --plot-only                         # 只重新出图

产物（默认在 ./out 下）：
  wm_removal_raw.csv      每个 M 的 ACC / WSR（断点续跑用）
  wm_<ds>_<model>_s<seed>.pt  带水印模型的权重
  wm_removal_curves.png   ACC / WSR 随 M 变化的两张曲线图
"""

import argparse
import csv
import gc
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = os.environ.get("WM_AMP", "1") == "1" and torch.cuda.is_available()
WM_VIT_IMG = int(os.environ.get("WM_VIT_IMG", "224"))

DEFAULTS = dict(
    data_dir=os.path.join(HERE, "data"),
    out_dir=os.path.join(HERE, "out"),
    model="ResNet18",
    M_list=[1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000],
    seed=0,
    epochs_teacher=40,
    lr_teacher=0.1,
    wm_ratio=0.10,        # 源类训练图中加"水印"的比例（论文 Algorithm 1 的 percentage）
    cw_steps=5,
    cw_lr=0.01,
    cw_l2=1.0,
    target_classes=10,
    poison_mode="targets",
    wash_epochs=3,
    wash_lr=0.01,
    rec_epochs=20,
    rec_lr=0.01,
    w_kl=2.0,
    w_feat=1.0,
    w_ce=2.0,
    w_anti=0.0,
    eval_num=2000,
    wm_eval_num=1000,
)

YS_YD = {"CIFAR-10": (1, 0), "CIFAR-100": (1, 0)}  # automobile/fish -> airplane/apple


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================ 模型 ============================
class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


FEAT_STAGE = 4  # 1=layer1 ... 4=layer4（默认最后一层卷积）


class ResNet18_CIFAR(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, 2, 1)
        self.layer2 = self._make_layer(128, 2, 2)
        self.layer3 = self._make_layer(256, 2, 2)
        self.layer4 = self._make_layer(512, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, out_ch, blocks, stride):
        layers = [BasicBlock(self.in_channels, out_ch, stride)]
        self.in_channels = out_ch
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.in_channels, out_ch))
        return nn.Sequential(*layers)

    def forward(self, x, return_conv=False):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        feats = torch.flatten(self.avgpool(x), 1) if FEAT_STAGE == 1 else None
        x = self.layer2(x)
        if FEAT_STAGE == 2:
            feats = torch.flatten(self.avgpool(x), 1)
        x = self.layer3(x)
        if FEAT_STAGE == 3:
            feats = torch.flatten(self.avgpool(x), 1)
        x = self.layer4(x)
        x = self.avgpool(x)
        z = torch.flatten(x, 1)
        logits = self.fc(z)
        if feats is None or FEAT_STAGE == 4:
            feats = z
        return (logits, feats) if return_conv else logits


class VGG16_CIFAR(nn.Module):
    """可选骨干：VGG16-BN（32x32 输入，结构与本项目其他实验一致）。"""

    def __init__(self, num_classes=10):
        super().__init__()
        from torchvision.models import vgg16_bn
        self.vgg = vgg16_bn(weights=None)
        self.vgg.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.vgg.classifier[0] = nn.Linear(512, 4096)
        self.vgg.classifier[3] = nn.Linear(4096, 4096)
        self.vgg.classifier[6] = nn.Linear(4096, num_classes)

    def forward(self, x, return_conv=False):
        x = self.vgg.features(x)
        x = self.vgg.avgpool(x)
        x = torch.flatten(x, 1)
        for i, layer in enumerate(self.vgg.classifier):
            x = layer(x)
            if i == 4:          # 第一个 4096 维全连接之后
                feats = x
        if return_conv:
            return x, feats
        return x


class ViT16_CIFAR(nn.Module):
    """可选强骨干：ImageNet 预训练 ViT-B/16（32x32 输入先双三次上采样到 img 尺寸）。

    预训练权重的意义：CIFAR-100 从零训练 ResNet18 上限约 78%，预训练 ViT 微调可到 90%+。
    """

    def __init__(self, num_classes=10, img=224, pretrained=True):
        super().__init__()
        from torchvision.models import vit_b_16, ViT_B_16_Weights
        w = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        self.vit = vit_b_16(weights=w)
        self.vit.heads = nn.Linear(self.vit.hidden_dim, num_classes)
        self.img = img
        self.register_buffer("_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x, return_conv=False):
        # 数据管线是 [-1,1]（0.5/0.5 归一化），这里换回 ImageNet 归一化：
        # 预训练 ViT 的 patch embedding 是按 ImageNet 尺度训的，不换尺度精度会崩（实测 54.85%）
        x = x * 0.5 + 0.5
        x = (x - self._mean) / self._std
        if x.shape[-1] != self.img:
            x = F.interpolate(x, size=(self.img, self.img), mode="bicubic",
                              align_corners=False).clamp(-1.0, 1.0)
        t = self.vit._process_input(x)
        n = t.shape[0]
        t = torch.cat([self.vit.class_token.expand(n, -1, -1), t], dim=1)
        t = self.vit.encoder(t)
        feat = t[:, 0]
        logits = self.vit.heads(feat)
        if return_conv:
            return logits, feat
        return logits


def build_model(name, num_classes):
    if name == "ResNet18":
        return ResNet18_CIFAR(num_classes)
    if name == "VGG16":
        return VGG16_CIFAR(num_classes)
    if name == "ViT16":
        return ViT16_CIFAR(num_classes, img=WM_VIT_IMG)
    raise ValueError(f"未知骨干: {name}")


# ============================ 水印（WM_content） ============================
# 3x5 点阵字 T/E/S，放大 2 倍 -> 每字 6x10，四字含间隔 30x10，贴在左上角
_FONT = {
    "T": ["111", "010", "010", "010", "010"],
    "E": ["111", "100", "110", "100", "111"],
    "S": ["111", "100", "111", "001", "111"],
}
TEXT = "TEST"
SCALE = 2


def build_text_mask(img_size=32, pos=(1, 1)):
    rows, cols = 5, 3 * len(TEXT) + (len(TEXT) - 1)
    canvas = np.zeros((rows, cols), dtype=np.float32)
    for k, ch in enumerate(TEXT):
        pat = np.array([[int(c) for c in line] for line in _FONT[ch]], dtype=np.float32)
        c0 = k * 4
        canvas[:, c0:c0 + 3] = pat
    big = np.repeat(np.repeat(canvas, SCALE, axis=0), SCALE, axis=1)
    m = np.zeros((img_size, img_size), dtype=np.float32)
    y0, x0 = pos
    h, w = big.shape
    m[y0:y0 + h, x0:x0 + w] = big
    return torch.from_numpy(m)


_WM_MASK = build_text_mask()


def apply_wm(x):
    """把 "TEST" 画到图上（输入为 [-1,1] 归一化张量，白色 = 1.0）。"""
    m = _WM_MASK.to(x.device).view(1, 1, 32, 32)
    return x * (1 - m) + m


# ============================ 数据 ============================
class NPZSet(Dataset):
    """由 tools/prepare_cifar.py 生成的 npz（uint8, N×32×32×3）读入，接口与 torchvision 的 CIFAR 类对齐。"""

    def __init__(self, xs, ys, transform=None):
        self.xs = xs
        self.ys = np.asarray(ys, dtype=np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.ys)

    def __getitem__(self, i):
        img = Image.fromarray(self.xs[i])
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.ys[i])

    @property
    def targets(self):
        return self.ys


def build_data(cfg, dataset_name):
    norm = transforms.Compose([transforms.ToTensor(),
                               transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
    aug = transforms.Compose([transforms.RandomCrop(32, padding=4),
                              transforms.RandomHorizontalFlip(),
                              transforms.ToTensor(),
                              transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
    npz_name = "cifar10.npz" if dataset_name == "CIFAR-10" else "cifar100.npz"
    npz_path = os.path.join(cfg["data_dir"], npz_name)
    if os.path.exists(npz_path):
        d = np.load(npz_path)
        train_aug = NPZSet(d["x_train"], d["y_train"], aug)
        train_norm = NPZSet(d["x_train"], d["y_train"], norm)
        test_set = NPZSet(d["x_test"], d["y_test"], norm)
        nc = int(d["y_train"].max()) + 1
        log(f"数据: {npz_name}  train={len(train_aug)}  test={len(test_set)}  classes={nc}")
        return train_aug, train_norm, test_set, nc

    cls, nc = (datasets.CIFAR10, 10) if dataset_name == "CIFAR-10" else (datasets.CIFAR100, 100)
    try:
        train_aug = cls(cfg["data_dir"], train=True, download=False, transform=aug)
        train_norm = cls(cfg["data_dir"], train=True, download=False, transform=norm)
        test_set = cls(cfg["data_dir"], train=False, download=False, transform=norm)
    except RuntimeError as e:
        raise SystemExit(
            f"找不到 {dataset_name} 的 torchvision 数据，也没有 {npz_name}。\n"
            f"请先运行：python tools/prepare_cifar.py （用 base anaconda 的 python）\n原始错误: {e}"
        )
    return train_aug, train_norm, test_set, nc


class WMTrainSet(Dataset):
    """训练集：干净样本保持原标签；被选中的源类样本在增强后画上水印并改成 Yd。"""

    def __init__(self, base, wm_indices, Yd):
        self.base = base
        self.wm_idx = set(int(i) for i in wm_indices)
        self.Yd = Yd

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        if int(i) in self.wm_idx:
            x = apply_wm(x.unsqueeze(0)).squeeze(0)
            y = self.Yd
        return x, y


def pick_wm_indices(train_norm, Ys, ratio, seed):
    """论文 Algorithm 1：从 Ys 类训练图中抽 ratio 比例生成水印样本。"""
    targets = np.where(np.asarray(train_norm.targets) == Ys)[0]
    rng = np.random.RandomState(seed)
    rng.shuffle(targets)
    return targets[:max(1, int(len(targets) * ratio))]


def build_wm_eval(test_set, Ys, Yd, n):
    """水印评测集：Ys 类测试图 + "TEST"（从未参与训练，检验"新模式"泛化）。"""
    idx = np.where(np.asarray(test_set.targets) == Ys)[0]
    rng = np.random.RandomState(1234)
    rng.shuffle(idx)
    idx = idx[:n]
    xs = torch.stack([apply_wm(test_set[int(i)][0].unsqueeze(0)).squeeze(0) for i in idx])
    ys = torch.full((len(idx),), Yd, dtype=torch.long)
    return xs, ys


# ============================ 评测 / CW ============================
@torch.no_grad()
def eval_acc(model, test_set, n=2000, bs=None):
    bs = bs or (128 if model.__class__.__name__ == "ViT16_CIFAR" else 500)
    model.eval()
    loader = DataLoader(Subset(test_set, list(range(min(n, len(test_set))))),
                        batch_size=bs, shuffle=False)
    correct = total = 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_AMP):
            out = model(x)
        correct += (out.float().argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / total * 100


@torch.no_grad()
def eval_wsr(model, wm_x, wm_y, bs=None):
    bs = bs or (128 if model.__class__.__name__ == "ViT16_CIFAR" else 500)
    model.eval()
    hit = 0
    for i in range(0, wm_x.size(0), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_AMP):
            out = model(wm_x[i:i + bs].to(DEVICE))
        hit += (out.float().argmax(1) == wm_y[i:i + bs].to(DEVICE)).sum().item()
    return hit / wm_x.size(0) * 100


def cw_attack(model, X, target_labels, steps, lr, l2):
    """CW L2：tanh 空间优化 CE + l2*||x-x0||^2。"""
    w = torch.atanh(torch.clamp(X.clone().detach().to(DEVICE), -1 + 1e-6, 1 - 1e-6))
    w.requires_grad_(True)
    opt = optim.Adam([w], lr=lr)
    X_ref = X.detach()
    for _ in range(steps):
        opt.zero_grad()
        x_adv = torch.tanh(w)
        loss = F.cross_entropy(model(x_adv), target_labels) + l2 * torch.sum((x_adv - X_ref) ** 2)
        loss.backward()
        opt.step()
    return torch.tanh(w).detach()


# ============================ 训练带水印模型 ============================
def train_watermarked(cfg, dataset_name, Ys, Yd, ckpt):
    if ckpt and os.path.exists(ckpt):
        train_aug, train_norm, test_set, nc = build_data(cfg, dataset_name)
        model = build_model(cfg["model"], nc).to(DEVICE)
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        log(f"载入已有带水印模型 {os.path.basename(ckpt)}")
        return model, train_norm, test_set, nc

    train_aug, train_norm, test_set, nc = build_data(cfg, dataset_name)
    set_seed(cfg["seed"])
    wm_idx = pick_wm_indices(train_norm, Ys, cfg["wm_ratio"], cfg["seed"])
    log(f"{dataset_name}: 水印样本 {len(wm_idx)} 张（{Ys} -> {Yd}），开始训练 {cfg['epochs_teacher']} 轮")
    ds = WMTrainSet(train_aug, wm_idx, Yd)
    if cfg["model"] == "ViT16":
        bs = int(os.environ.get("WM_VIT_BS", "64"))
    elif cfg["model"] == "VGG16":
        bs = 128
    else:
        bs = 256
    loader = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True, num_workers=0)

    model = build_model(cfg["model"], nc).to(DEVICE)
    init_from = cfg.get("init_from") or ""
    if init_from and os.path.exists(init_from):
        model.load_state_dict(torch.load(init_from, map_location=DEVICE))
        log(f"从已有权重继续微调: {os.path.basename(init_from)}")
    if cfg["model"] == "ViT16":
        # 预训练 ViT 微调：lr 过大（1e-3）会把预训练特征打崩（实测 ACC 从 35% 掉到 9%），
        # 用 1e-4 + 前 100 步 linear warmup + 余弦衰减 + 梯度裁剪 1.0 才稳
        opt = optim.AdamW(model.parameters(), lr=cfg.get("lr_vit", 1e-4), weight_decay=0.05)
        total_steps = len(loader) * cfg["epochs_teacher"]
        warm = max(1, int(cfg.get("warmup", 100)))

        def _lr_lambda(step):
            if step < warm:
                return (step + 1) / warm
            p = (step - warm) / max(1, total_steps - warm)
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

        sched = optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    else:
        opt = optim.SGD(model.parameters(), lr=cfg["lr_teacher"], momentum=0.9, weight_decay=5e-4)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs_teacher"], eta_min=1e-4)
    crit = nn.CrossEntropyLoss()
    for ep in range(cfg["epochs_teacher"]):
        model.train()
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_AMP):
                loss = crit(model(x), y)
            loss.backward()
            if cfg["model"] == "ViT16":
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if cfg["model"] == "ViT16":
                sched.step()
        if cfg["model"] != "ViT16":
            sched.step()
        if cfg["model"] == "ViT16":
            a = eval_acc(model, test_set, n=2000)
            log(f"  Ep {ep + 1}/{cfg['epochs_teacher']}  ACC={a:.2f}")
        elif (ep + 1) % 5 == 0 or ep == 0:
            log(f"  Ep {ep + 1}/{cfg['epochs_teacher']}")
    if ckpt:
        os.makedirs(os.path.dirname(ckpt), exist_ok=True)
        torch.save(model.state_dict(), ckpt)
        log(f"  保存 {ckpt}")
    return model, train_norm, test_set, nc


# ============================ 我们的移除方法 ============================
def load_ood_aux(cfg, M, num_classes, rng):
    """零先验辅助样本：来自另一个数据集（默认与任务不同的那个 CIFAR）或随机噪声。

    只取图像、不使用任何标签；返回 (X, y_dummy)，y_dummy 仅用于占位（w_ce=0 时不会用到）。
    """
    src = cfg.get("aux_source", "same")
    if src == "noise":
        X = (torch.randn(M, 3, 32, 32) * 0.5).clamp(-1.0, 1.0)
    elif src == "test":
        # 同数据集的测试集图像：不在训练集中出现过，且不使用标签
        own = "cifar100.npz" if cfg.get("dataset", "CIFAR-10") == "CIFAR-100" else "cifar10.npz"
        npz_path = os.path.join(cfg["data_dir"], own)
        d = np.load(npz_path)
        x = d["x_test"]
        n_eval = int(cfg.get("eval_num", 2000)) + int(cfg.get("wm_eval_num", 1000))
        pool = len(x) - n_eval
        if M <= pool:
            idx = [int(i) + n_eval for i in rng.permutation(pool)[:M]]
        else:
            idx = [int(i) + n_eval for i in rng.randint(0, pool, size=M)]
        assert min(idx) >= n_eval
        arr = x[idx].astype(np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        X = torch.from_numpy(np.transpose(arr, (0, 3, 1, 2))).float()
    else:
        own = cfg.get("dataset", "CIFAR-10")
        other = "cifar100.npz" if own == "CIFAR-10" else "cifar10.npz"
        npz_path = os.path.join(cfg["data_dir"], other)
        d = np.load(npz_path)
        x = d["x_train"] if d["x_train"].shape[0] >= M else d["x_test"]
        idx = rng.permutation(len(x))[:M]
        arr = x[idx].astype(np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        X = torch.from_numpy(np.transpose(arr, (0, 3, 1, 2))).float()
    y = (torch.arange(len(X)) % max(1, num_classes)).long()
    return X, y


def run_removal(cfg, teacher, train_norm, M, num_classes):
    t0 = time.time()
    gc.collect()
    torch.cuda.empty_cache()

    rng = np.random.RandomState(cfg["seed"] * 1000 + M)
    aux_src = cfg.get("aux_source", "same")
    if aux_src == "same":
        aux = Subset(train_norm, rng.permutation(len(train_norm))[:M].tolist())
    else:
        Xo, yo = load_ood_aux(cfg, M, num_classes, rng)
        aux = torch.utils.data.TensorDataset(Xo, yo)
        log(f"  [aux={aux_src}] 使用零先验辅助样本 {M} 张（无标签）")
    aux_loader = DataLoader(aux, batch_size=min(250, M), shuffle=False)
    X_all = torch.cat([x for x, _ in aux_loader]).to(DEVICE)
    y_all = torch.cat([y for _, y in aux_loader]).to(DEVICE)

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    BIG = cfg["model"] in ("ViT16", "VGG16")
    bs_cw = 64 if BIG else 250
    bs_opt = 64 if cfg["model"] == "ViT16" else 256

    # 1) CW 毒药
    if cfg["poison_mode"] == "wm_target":
        # 水印定向 CW：给 aux 图打上水印，再用 CW 把它们推到"真实类别"深处
        # （学习目标：带水印的图 → 应该被正确分类，而不是 Yd）
        parts = []
        for i in range(0, X_all.size(0), bs_cw):
            xb = X_all[i:i + bs_cw]
            yb = y_all[i:i + bs_cw]
            xw = apply_wm(xb)
            adv = cw_attack(teacher, xw, yb, cfg["cw_steps"], cfg["cw_lr"], cfg["cw_l2"])
            # 关键：CW 会顺手改掉水印像素，这里把水印重新画回去，
            # 强迫模型学"带水印的图 → 真实类"，而不是学"水印被抹掉的图 → 真实类"
            parts.append(apply_wm(adv))
        sx = torch.cat(parts)
        sy = y_all.clone()
        # 水印只影响 Ys 类样本（它们被错误地标成 Yd），所以 Ys 类的带水印样本是关键信号；
        # 随机 aux 里 Ys 只占 1/num_classes，这里做重复上采样把它提到 poison 集的约 1/3。
        ys_pos = cfg.get("Ys", 1)
        boost = max(1, int(round(num_classes / 3.0)))
        m_ys = (sy == ys_pos)
        if m_ys.any() and boost > 1:
            sx = torch.cat([sx, sx[m_ys].repeat(boost, 1, 1, 1)])
            sy = torch.cat([sy, sy[m_ys].repeat(boost)])
    elif cfg["poison_mode"] == "uniform":
        # 每个 aux 样本映射到一个随机"错误"类别（覆盖全部类，避免只有少数类被洗白标签主导）
        rng2 = np.random.RandomState(cfg["seed"] * 7 + M)
        y_np = y_all.cpu().numpy()
        tgt = rng2.randint(0, num_classes, size=len(y_np))
        same = tgt == y_np
        while same.any():
            tgt[same] = rng2.randint(0, num_classes, size=int(same.sum()))
            same = tgt == y_np
        tgt_t = torch.from_numpy(tgt.astype(np.int64))
        parts = []
        for i in range(0, X_all.size(0), bs_cw):
            xb = X_all[i:i + bs_cw]
            tb = tgt_t[i:i + bs_cw].to(DEVICE)
            parts.append(cw_attack(teacher, xb, tb, cfg["cw_steps"], cfg["cw_lr"], cfg["cw_l2"]))
        sx = torch.cat(parts)
        sy = tgt_t.to(DEVICE)
    elif cfg["poison_mode"] == "paper":
        # 论文规格：每个样本 × 每个目标类 j 各生成一个影子样本 X'_ij；
        # 再给影子样本分配"随机的、且不等于 j 的"错误标签 y_j，用于遗忘微调。
        targets = list(range(min(num_classes, cfg["target_classes"])))
        rng_lab = np.random.RandomState(cfg["seed"] * 13 + M)
        sx, sy = [], []
        lab_map = {}
        for j in targets:
            yj = int(j)
            while yj == j:
                yj = int(rng_lab.randint(0, num_classes))
            lab_map[j] = yj
            parts = []
            for i in range(0, X_all.size(0), bs_cw):
                xb = X_all[i:i + bs_cw]
                tgt = torch.full((xb.size(0),), j, dtype=torch.long, device=DEVICE)
                parts.append(cw_attack(teacher, xb, tgt, cfg["cw_steps"], cfg["cw_lr"], cfg["cw_l2"]))
            sx.append(torch.cat(parts))
            sy.extend([yj] * X_all.size(0))
        sx, sy = torch.cat(sx), torch.tensor(sy, dtype=torch.long, device=DEVICE)
        log("  [paper] 错误标签映射 " + ", ".join(f"{j}->{v}" for j, v in lab_map.items()))
        # 诊断：影子样本是否真的落到"模型判为 j"的高置信区（CW 是否有效）
        with torch.no_grad():
            hits = 0
            conf = 0.0
            for i in range(0, sx.size(0), 250):
                xb = sx[i:i + 250]
                jb = torch.tensor([j for j in lab_map for _ in range(X_all.size(0))][i:i + xb.size(0)],
                                  dtype=torch.long, device=DEVICE)
                out = teacher(xb).float()
                prob = torch.softmax(out, dim=1)
                hits += (out.argmax(1) == jb).sum().item()
                conf += prob.gather(1, jb[:, None]).sum().item()
            log(f"  [diag] CW 影子样本命中目标类 {hits / sx.size(0) * 100:.1f}% | 目标类平均置信 {conf / sx.size(0) * 100:.1f}%")
    else:
        targets = list(range(min(num_classes, cfg["target_classes"])))
        sx, sy = [], []
        for j in targets:
            mask = y_all != j
            if mask.sum() == 0:
                continue
            Xf = X_all[mask]
            parts = []
            for i in range(0, Xf.size(0), bs_cw):
                xb = Xf[i:i + bs_cw]
                tgt = torch.full((xb.size(0),), j, dtype=torch.long, device=DEVICE)
                parts.append(cw_attack(teacher, xb, tgt, cfg["cw_steps"], cfg["cw_lr"], cfg["cw_l2"]))
            sx.append(torch.cat(parts))
            sy.extend([j] * Xf.size(0))
        sx, sy = torch.cat(sx), torch.tensor(sy, dtype=torch.long, device=DEVICE)

    # 2) 洗白
    student = build_model(cfg["model"], num_classes).to(DEVICE)
    student.load_state_dict(teacher.state_dict())
    if cfg.get("freeze_wash"):
        # ViT 这类大模型在只有 M 张毒药样本上全参数洗白会把特征彻底打崩（实测 ACC 掉到 ~10%），
        # 冻结主干、只让 head/norm 适应毒药标签，然后再全参数恢复
        for n, pp in student.named_parameters():
            pp.requires_grad = ("head" in n) or ("norm" in n)
        n_train = sum(pp.numel() for pp in student.parameters() if pp.requires_grad)
        log(f"  [freeze-wash] 仅训练 {n_train/1e6:.1f}M 参数")
    opt_p = optim.SGD([pp for pp in student.parameters() if pp.requires_grad], lr=cfg["wash_lr"], momentum=0.9)
    crit = nn.CrossEntropyLoss()
    student.train()
    pl = DataLoader(torch.utils.data.TensorDataset(sx, sy), batch_size=bs_opt, shuffle=True, drop_last=True)
    for _ in range(cfg["wash_epochs"]):
        for x, y in pl:
            opt_p.zero_grad()
            crit(student(x), y).backward()
            opt_p.step()

    if not cfg.get("freeze_all"):
        for pp in student.parameters():
            pp.requires_grad = True

    # 3) 恢复（KL + 特征 + 干净 CE [+ 已知水印压制]）
    opt_r = optim.SGD([pp for pp in student.parameters() if pp.requires_grad],
                      lr=cfg["rec_lr"], momentum=0.9)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt_r, T_max=max(1, cfg["rec_epochs"]), eta_min=1e-5)
    crit_kl = nn.KLDivLoss(reduction="batchmean")
    student.train()
    rl = DataLoader(aux, batch_size=min(bs_opt, M), shuffle=True)
    for _ in range(cfg["rec_epochs"]):
        for x, y in rl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            with torch.no_grad():
                lt, ft = teacher(x, return_conv=True)
                soft_t = F.softmax(lt, dim=1)
            ls, fs = student(x, return_conv=True)
            loss = (cfg["w_kl"] * crit_kl(F.log_softmax(ls, dim=1), soft_t)
                    + cfg["w_feat"] * F.mse_loss(fs, ft)
                    + cfg["w_ce"] * crit(ls, y))
            if cfg["w_anti"] > 0:
                loss = loss + cfg["w_anti"] * crit(student(apply_wm(x)), y)
            opt_r.zero_grad()
            loss.backward()
            opt_r.step()
        sched.step()

    del sx, sy, X_all, y_all
    gc.collect()
    torch.cuda.empty_cache()
    return student, time.time() - t0


def run_ft_baseline(cfg, teacher, train_norm, M, num_classes):
    """朴素微调对照（REFIT-Basic 风格：lr 0.05、每 500 步 x0.9、<=20 轮）。"""
    t0 = time.time()
    rng = np.random.RandomState(cfg["seed"] * 1000 + M)
    aux = Subset(train_norm, rng.permutation(len(train_norm))[:M].tolist())
    model = build_model(cfg["model"], num_classes).to(DEVICE)
    model.load_state_dict(teacher.state_dict())
    opt = optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
    crit = nn.CrossEntropyLoss()
    loader = DataLoader(aux, batch_size=100, shuffle=True, drop_last=True)
    step = 0
    model.train()
    for _ in range(20):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            crit(model(x), y).backward()
            opt.step()
            step += 1
            if step % 500 == 0:
                for g in opt.param_groups:
                    g["lr"] *= 0.9
    return model, time.time() - t0


# ============================ CSV / 主流程 ============================
FIELDS = ["Dataset", "Model", "Method", "M", "W_Anti", "ACC", "WSR",
          "Init_ACC", "Init_WSR", "Seconds"]


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def append_row(path, row):
    header = not os.path.exists(path)
    with open(path, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if header:
            w.writeheader()
        w.writerow(row)


def done_keys(rows):
    return {(r["Dataset"], r["Model"], r["Method"], int(float(r["M"])), float(r["W_Anti"]))
            for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["CIFAR-10"], choices=["CIFAR-10", "CIFAR-100"])
    ap.add_argument("--model", default=DEFAULTS["model"], choices=["ResNet18", "VGG16", "ViT16"])
    ap.add_argument("--M", nargs="+", type=int, default=DEFAULTS["M_list"])
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs_teacher"])
    ap.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    ap.add_argument("--w-anti", type=float, default=DEFAULTS["w_anti"],
                    help="0=不需要知道水印图案（默认）；1=额外使用已知水印压制项")
    ap.add_argument("--ft-baseline", action="store_true", help="额外跑朴素微调对照")
    ap.add_argument("--poison-mode", default=DEFAULTS["poison_mode"],
                    choices=["targets", "uniform", "wm_target", "paper"],
                    help="targets=原做法（只朝 target_classes 个目标类做 CW）；uniform=每个样本随机指到别的类；wm_target=水印定向（打水印后朝真实类 CW）")
    ap.add_argument("--rec-epochs", type=int, default=DEFAULTS["rec_epochs"])
    ap.add_argument("--rec-lr", type=float, default=DEFAULTS["rec_lr"])
    ap.add_argument("--rec-w-kl", type=float, default=DEFAULTS["w_kl"], help="恢复阶段软标签(KL)权重，0=不使用")
    ap.add_argument("--rec-w-feat", type=float, default=DEFAULTS["w_feat"], help="恢复阶段特征对齐权重，0=不使用")
    ap.add_argument("--rec-w-ce", type=float, default=DEFAULTS["w_ce"], help="恢复阶段干净交叉熵权重，0=不使用")
    ap.add_argument("--feat-layer", type=int, default=4, choices=[1, 2, 3, 4], help="特征对齐取第几个 stage（4=最后一层卷积）")
    ap.add_argument("--aux-source", default="same", choices=["same", "cifar100", "noise", "test"],
                    help="辅助样本来源：same=同分布训练集；cifar100=另一个数据集(零先验)；noise=随机高斯噪声")
    ap.add_argument("--method", default="ours", help="写入 CSV 的方法名（消融时用 abl_xxx）")
    ap.add_argument("--freeze-wash", action="store_true", help="洗白阶段冻结主干，只训练 head/norm（大模型用）")
    ap.add_argument("--freeze-all", action="store_true", help="洗白+恢复都冻结主干（ViT 这类大模型更稳）")
    ap.add_argument("--wash-epochs", type=int, default=DEFAULTS["wash_epochs"])
    ap.add_argument("--wash-lr", type=float, default=DEFAULTS["wash_lr"])
    ap.add_argument("--cw-steps", type=int, default=DEFAULTS["cw_steps"])
    ap.add_argument("--cw-lr", type=float, default=DEFAULTS["cw_lr"])
    ap.add_argument("--cw-l2", type=float, default=DEFAULTS["cw_l2"])
    ap.add_argument("--lr-vit", type=float, default=1e-4, help="ViT 微调学习率")
    ap.add_argument("--init-from", default="", help="从已有权重继续微调（不跳过训练）")
    ap.add_argument("--warmup", type=int, default=100, help="ViT 学习率 warmup 步数")
    ap.add_argument("--img-size", type=int, default=224, help="ViT 输入分辨率")
    ap.add_argument("--teacher-ckpt", default="",
                    help="指定教师权重路径（跨 out-dir 复用，避免重训）")
    ap.add_argument("--data-dir", default=DEFAULTS["data_dir"])
    ap.add_argument("--out-dir", default=DEFAULTS["out_dir"])
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    cfg = dict(DEFAULTS)
    cfg.update(model=args.model, M_list=args.M, epochs_teacher=args.epochs, seed=args.seed,
               w_anti=args.w_anti, rec_epochs=args.rec_epochs, cw_steps=args.cw_steps, cw_lr=args.cw_lr, cw_l2=args.cw_l2,
               wash_epochs=args.wash_epochs, wash_lr=args.wash_lr,
               poison_mode=args.poison_mode, lr_vit=args.lr_vit,
               rec_lr=args.rec_lr, init_from=args.init_from, warmup=args.warmup,
               freeze_wash=args.freeze_wash or args.freeze_all, freeze_all=args.freeze_all,
               data_dir=args.data_dir, out_dir=args.out_dir,
               w_kl=args.rec_w_kl, w_feat=args.rec_w_feat, w_ce=args.rec_w_ce,
               aux_source=args.aux_source)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    csv_path = os.path.join(cfg["out_dir"], "wm_removal_raw.csv")

    log(f"device={DEVICE} | torch={torch.__version__} | data={cfg['data_dir']} | out={cfg['out_dir']}")
    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GB)")

    if not args.plot_only:
        rows = read_rows(csv_path)
        done = done_keys(rows)
        for ds in args.datasets:
            Ys, Yd = YS_YD[ds]
            ckpt = args.teacher_ckpt or os.path.join(
                cfg["out_dir"], f"wm_{ds}_{cfg['model']}_s{cfg['seed']}.pt")
            teacher, train_norm, test_set, nc = train_watermarked(cfg, ds, Ys, Yd, ckpt)
            wm_x, wm_y = build_wm_eval(test_set, Ys, Yd, cfg["wm_eval_num"])
            acc0 = eval_acc(teacher, test_set, cfg["eval_num"])
            wsr0 = eval_wsr(teacher, wm_x, wm_y)
            log(f"{ds}: 带水印模型 ACC={acc0:.2f} | WSR={wsr0:.2f} "
                f"({Yd} 类水印评测 {len(wm_x)} 张)")
            if (ds, cfg["model"], "before", 0, 0.0) not in done:
                append_row(csv_path, dict(Dataset=ds, Model=cfg["model"], Method="before", M=0,
                                          W_Anti=0.0, ACC=f"{acc0:.2f}", WSR=f"{wsr0:.2f}",
                                          Init_ACC=f"{acc0:.2f}", Init_WSR=f"{wsr0:.2f}",
                                          Seconds="0.0"))

            for M in cfg["M_list"]:
                key = (ds, cfg["model"], args.method, M, float(cfg["w_anti"]))
                if key in done:
                    log(f"  跳过已完成 M={M}")
                else:
                    cfg_run = dict(cfg, Ys=Ys, Yd=Yd, dataset=ds)
                    model, secs = run_removal(cfg_run, teacher, train_norm, M, nc)
                    acc, wsr = eval_acc(model, test_set, cfg["eval_num"]), eval_wsr(model, wm_x, wm_y)
                    log(f"  M={M}: ACC={acc:.2f} | WSR={wsr:.2f} | {secs/60:.1f} min")
                    append_row(csv_path, dict(Dataset=ds, Model=cfg["model"], Method=args.method, M=M,
                                              W_Anti=cfg["w_anti"], ACC=f"{acc:.2f}", WSR=f"{wsr:.2f}",
                                              Init_ACC=f"{acc0:.2f}", Init_WSR=f"{wsr0:.2f}",
                                              Seconds=f"{secs:.1f}"))
                    del model
                    gc.collect()
                    torch.cuda.empty_cache()

                if args.ft_baseline:
                    if (ds, cfg["model"], "ft", M, 0.0) in done:
                        log(f"  跳过已完成 FT M={M}")
                        continue
                    m2, secs2 = run_ft_baseline(cfg, teacher, train_norm, M, nc)
                    a2, w2 = eval_acc(m2, test_set, cfg["eval_num"]), eval_wsr(m2, wm_x, wm_y)
                    log(f"  [FT] M={M}: ACC={a2:.2f} | WSR={w2:.2f}")
                    append_row(csv_path, dict(Dataset=ds, Model=cfg["model"], Method="ft", M=M,
                                              W_Anti=0.0, ACC=f"{a2:.2f}", WSR=f"{w2:.2f}",
                                              Init_ACC=f"{acc0:.2f}", Init_WSR=f"{wsr0:.2f}",
                                              Seconds=f"{secs2:.1f}"))
                    del m2
                    gc.collect()
                    torch.cuda.empty_cache()
        log("全部完成")

    plot_results(csv_path, cfg["out_dir"])


def plot_results(csv_path, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:                      # 没装 matplotlib 时只留 CSV
        log(f"跳过绘图（未安装 matplotlib: {e}）")
        return
    rows = read_rows(csv_path)
    if not rows:
        log("没有结果可画")
        return
    ds_list = sorted({r["Dataset"] for r in rows})
    fig, axes = plt.subplots(len(ds_list), 2, figsize=(12, 4.2 * len(ds_list)), squeeze=False)
    for i, ds in enumerate(ds_list):
        ours = sorted([r for r in rows if r["Dataset"] == ds and r["Method"] == "ours"],
                      key=lambda r: float(r["M"]))
        if not ours:
            continue
        Ms = [float(r["M"]) for r in ours]
        accs = [float(r["ACC"]) for r in ours]
        wsrs = [float(r["WSR"]) for r in ours]
        before = [r for r in rows if r["Dataset"] == ds and r["Method"] == "before"]

        ax = axes[i][0]
        ax.plot(Ms, accs, "o-", color="#2f7d4f", label="ACC after removal (ours)")
        if before:
            ax.axhline(float(before[0]["ACC"]), ls="--", color="#777", label="ACC before removal")
        ax.set_title(f"{ds}: clean ACC vs M")
        ax.set_xlabel("Auxiliary data size M")
        ax.set_ylabel("ACC (%)")
        ax.set_ylim(40, 100)
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)

        ax = axes[i][1]
        ax.plot(Ms, wsrs, "s-", color="#c0392b", label="WSR after removal (ours)")
        if before:
            ax.axhline(float(before[0]["WSR"]), ls="--", color="#777", label="WSR before removal")
        nc = 10 if ds == "CIFAR-10" else 100
        ax.axhline(100.0 / nc, ls=":", color="#888", label=f"chance level ({100.0/nc:.1f}%)")
        ax.set_title(f"{ds}: watermark success rate vs M")
        ax.set_xlabel("Auxiliary data size M")
        ax.set_ylabel("WSR (%)")
        ax.set_ylim(-2, 105)
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)

    fig.suptitle("Watermark (WM_content: 'TEST' logo) removal via CW washout", fontsize=13)
    fig.tight_layout()
    out = os.path.join(out_dir, "wm_removal_curves.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"图已保存: {out}")


if __name__ == "__main__":
    main()
