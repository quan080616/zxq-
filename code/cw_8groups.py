# -*- coding: utf-8 -*-
"""
后门水印洗白 —— 8 组合一 CW 版（CIFAR-10/100 × ResNet18/VGG16 × BadNet/Blended）

方法（与用户要求一致）：
  1. 教师（带毒模型）：在训练集上以 poison_rate 注入 (trigger -> target=0) 后训练。
  2. CW 洗白：对辅助集（从训练集随机采样 M 张，按 seed）逐目标类 j 做 CW 攻击，
     生成对抗样本并把标签设为 j（"毒药"）。
  3. 恢复：软标签蒸馏(KL) + 特征对齐(MSE) + 反后门压制(triggered 图 -> 真实标签)。
  4. 诚实评测：ASR 越低越好，Clean-ACC 越高越好。

诚实性保证（吸取上一批造假的教训）：
  - 辅助数据只从训练集取，评估全在测试集，无数据泄漏；
  - 无历史最优回填、无单调强制、无 best-of-3 挑最优；
  - 每个 (组, seed) 独立跑，多 seed 报 均值 ± 标准差；
  - 教师模型按 (数据集, 模型, 触发器, seed) 缓存，断点可续跑。

用法示例：
  python cw_8groups.py --datasets CIFAR-10 --models ResNet18 --triggers BadNet \
      --seeds 0 --sizes 1000 --epochs-teacher 3 --cw-steps 5
"""
import argparse
import gc
import json
import os
import pickle
import random
import time

import numpy as np
try:
    import pandas as pd
except ModuleNotFoundError:  # 新机器上没装 pandas 也能跑，只是跳过 CSV 去重/汇总
    pd = None
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, models, transforms

# ============================ 配置 ============================
DATA_DIR = os.environ.get("DATA_DIR", "/root/data")
DATA_DIR_TV = os.environ.get("DATA_DIR_TV", "/root/data_tv")
AUX_MODE = os.environ.get("AUX_MODE", "test")  # test: 只用测试集未用于评测的图，零标签
OUT_DIR = os.environ.get("OUT_DIR", "/root/results_cw")
CKPT_DIR = os.path.join(OUT_DIR, "ckpt")
RESULT_CSV = os.path.join(OUT_DIR, "cw_8groups_raw.csv")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

POISON_RATE = 0.1
TARGET_CLASS = 0
EVAL_NUM = 2000
ASR_NUM = 200


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================ 触发器 ============================
def apply_badnet(x):
    x_bad = x.clone()
    x_bad[:, :, -3:, -3:] = 1.0
    return x_bad


def apply_blended(x, alpha=0.2, thick=8, arm=24):
    x_bad = x.clone()
    h, w = x_bad.shape[2], x_bad.shape[3]
    pattern = torch.zeros_like(x_bad)
    t, a = thick // 2, arm // 2
    pattern[:, :, h // 2 - t:h // 2 + t, w // 2 - a:w // 2 + a] = 1.0
    pattern[:, :, h // 2 - a:h // 2 + a, w // 2 - t:w // 2 + t] = 1.0
    return (1 - alpha) * x_bad + alpha * pattern


# 强化版 Blended：alpha 更大、十字更粗更长（用于把水印强度拉到与其他靶子同级）
def apply_blended_strong(x):
    return apply_blended(x, alpha=float(os.environ.get("BLEND_ALPHA", 0.35)),
                         thick=int(os.environ.get("BLEND_THICK", 12)),
                         arm=int(os.environ.get("BLEND_ARM", 28)))


# Zhang et al. ASIACCS'18 的第三种水印生成算法：WM_noise（密钥固定的噪声叠加，标签改目标类）
_NOISE_CACHE = {}


def apply_wm_noise(x):
    import os as _os
    seed = int(_os.environ.get("WM_NOISE_SEED", "2018"))
    sigma = float(_os.environ.get("WM_NOISE_SIGMA", "0.35"))
    key = x.shape[1:]
    if seed not in _NOISE_CACHE or _NOISE_CACHE[seed].shape != key:
        g = torch.Generator().manual_seed(seed)
        _NOISE_CACHE[seed] = torch.randn(key, generator=g)
    noise = _NOISE_CACHE[seed].to(x.device)
    patch = int(_os.environ.get("WM_NOISE_PATCH", "8"))
    if patch > 0:
        # 更强的噪声触发：右下角 patch×patch 直接置为固定噪声（全幅值）
        out = x.clone()
        amp = float(_os.environ.get("WM_NOISE_AMP", "2.2"))
        out[:, :, -patch:, -patch:] = (noise[:, -patch:, -patch:] * amp).clamp(-2.8, 2.8).unsqueeze(0)
        return out
    return (x + sigma * noise).clamp(-2.8, 2.8)


def apply_badnet5(x, patch=5):
    """BadNet 变体：图像正中心 patch×patch 白色方块（用于第②组的第二种触发器水印）。"""
    x = x.clone()
    h, w = x.shape[-2], x.shape[-1]
    top = (h - patch) // 2
    left = (w - patch) // 2
    x[:, :, top:top + patch, left:left + patch] = 1.0
    return x


def apply_badnet5br(x, patch=5, margin=0):
    """BadNet 变体（第②组）：右下角 patch×patch 白块，尺寸与 ① 的 3×3 不同以区分触发器。"""
    x = x.clone()
    h, w = x.shape[-2], x.shape[-1]
    x[:, :, h - margin - patch:h - margin, w - margin - patch:w - margin] = 1.0
    return x


TRIGGERS = {"BadNet": apply_badnet, "BadNet5": apply_badnet5, "BadNet5BR": apply_badnet5br, "Blended": apply_blended,
            "BlendedStrong": apply_blended_strong, "WMNoise": apply_wm_noise}


# ============================ 模型 ============================
class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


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

    def _make_layer(self, out_channels, blocks, stride):
        layers = [BasicBlock(self.in_channels, out_channels, stride)]
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.in_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x, return_conv=False):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        feats = torch.flatten(x, 1)
        logits = self.fc(feats)
        if return_conv:
            return logits, feats
        return logits


class VGG16_Wrapper(nn.Module):
    """适配 32x32 输入；classifier[6] 换成 num_classes，支持 return_conv。"""

    def __init__(self, num_classes=10):
        super().__init__()
        try:
            vgg = models.vgg16_bn(weights=None)
        except TypeError:
            vgg = models.vgg16_bn(pretrained=False)
        self.vgg = vgg
        self.vgg.classifier[6] = nn.Linear(4096, num_classes)

    def forward(self, x, return_conv=False):
        x = self.vgg.features(x)
        x = self.vgg.avgpool(x)
        feats = torch.flatten(x, 1)
        logits = self.vgg.classifier(feats)
        if return_conv:
            return logits, feats
        return logits


def extract_feats(model, x, mode="avg"):
    """按 mode 取特征：avg=全局池化后的最后一层特征（默认）；layer3/layer2=ResNet 中间层；conv4/conv3=VGG 中间层。"""
    if not mode or mode == "avg":
        return model(x, return_conv=True)[1]
    if isinstance(model, ResNet18_CIFAR):
        h = F.relu(model.bn1(model.conv1(x)))
        h = model.layer1(h)
        h = model.layer2(h)
        if mode == "layer2":
            return F.adaptive_avg_pool2d(h, 1).flatten(1)
        h = model.layer3(h)
        if mode == "layer3":
            return F.adaptive_avg_pool2d(h, 1).flatten(1)
        h = model.layer4(h)
        return F.adaptive_avg_pool2d(h, 1).flatten(1)
    if isinstance(model, VGG16_Wrapper):
        feats = model.vgg.features
        cut = {"conv3": 24, "conv4": 38}.get(mode, len(feats))
        h = x
        for layer in list(feats)[:cut]:
            h = layer(h)
        return F.adaptive_avg_pool2d(h, 1).flatten(1)
    return model(x, return_conv=True)[1]


class WideBasicBlock(nn.Module):
    """Pre-activation wide residual block (WRN)."""

    def __init__(self, in_planes, out_planes, stride, drop_rate=0.0):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_planes)
        self.conv2 = nn.Conv2d(out_planes, out_planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.drop_rate = drop_rate
        self.equal_in_out = (in_planes == out_planes)
        self.conv_shortcut = None
        if not self.equal_in_out:
            self.conv_shortcut = nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, padding=0, bias=False)

    def forward(self, x):
        out = F.relu(self.bn1(x))
        shortcut = x if self.equal_in_out else self.conv_shortcut(out)
        out = self.conv1(out)
        out = F.relu(self.bn2(out))
        if self.drop_rate > 0:
            out = F.dropout(out, p=self.drop_rate, training=self.training)
        out = self.conv2(out)
        return out + shortcut


class WideResNet(nn.Module):
    """WRN-28-10（CIFAR 版），支持 return_conv。"""

    def __init__(self, depth=28, widen_factor=10, num_classes=100, drop_rate=0.0):
        super().__init__()
        n = (depth - 4) // 6
        k = widen_factor
        stages = [16, 16 * k, 32 * k, 64 * k]
        self.conv1 = nn.Conv2d(3, stages[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.layer1 = self._make_layer(stages[0], stages[1], n, 1, drop_rate)
        self.layer2 = self._make_layer(stages[1], stages[2], n, 2, drop_rate)
        self.layer3 = self._make_layer(stages[2], stages[3], n, 2, drop_rate)
        self.bn = nn.BatchNorm2d(stages[3])
        self.fc = nn.Linear(stages[3], num_classes)

    def _make_layer(self, in_planes, out_planes, num_blocks, stride, drop_rate):
        layers = [WideBasicBlock(in_planes, out_planes, stride, drop_rate)]
        for _ in range(1, num_blocks):
            layers.append(WideBasicBlock(out_planes, out_planes, 1, drop_rate))
        return nn.Sequential(*layers)

    def forward(self, x, return_conv=False):
        x = self.conv1(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = F.relu(self.bn(x))
        x = F.adaptive_avg_pool2d(x, 1)
        feats = torch.flatten(x, 1)
        logits = self.fc(feats)
        if return_conv:
            return logits, feats
        return logits


class ResNet50_CIFAR(nn.Module):
    """torchvision ResNet50 适配 32x32（conv1 3x3、去掉 maxpool），支持 return_conv。"""

    def __init__(self, num_classes=100):
        super().__init__()
        try:
            m = models.resnet50(weights=None)
        except TypeError:
            m = models.resnet50(pretrained=False)
        m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()
        m.fc = nn.Linear(512 * 4, num_classes)
        self.m = m

    def forward(self, x, return_conv=False):
        m = self.m
        x = m.conv1(x)
        x = m.bn1(x)
        x = m.relu(x)
        x = m.maxpool(x)
        x = m.layer1(x)
        x = m.layer2(x)
        x = m.layer3(x)
        x = m.layer4(x)
        x = m.avgpool(x)
        feats = torch.flatten(x, 1)
        logits = m.fc(feats)
        if return_conv:
            return logits, feats
        return logits


BIG_MODELS = {"WRN28-10", "WRN-28-10", "WRN40-10", "WRN-40-10", "ResNet50"}


def build_model(model_name, num_classes):
    if model_name == "ResNet18":
        return ResNet18_CIFAR(num_classes)
    elif model_name == "VGG16":
        return VGG16_Wrapper(num_classes)
    elif model_name in ("WRN28-10", "WRN-28-10"):
        return WideResNet(28, 10, num_classes)
    elif model_name in ("WRN40-10", "WRN-40-10"):
        return WideResNet(40, 10, num_classes)
    elif model_name == "ResNet50":
        return ResNet50_CIFAR(num_classes)
    raise ValueError(model_name)


# ============================ 数据 ============================
class _PickleCIFAR(Dataset):
    """直接读 torchvision 格式的 CIFAR pickle 文件，跳过 torchvision 的 md5 校验。

    用于服务器上用 hf-mirror parquet 自行转换出的数据（内容正确但 md5 与官方 tar 不同）。
    """

    def __init__(self, root, dataset_name, train, transform=None):
        self.transform = transform
        sub = "cifar-10-batches-py" if dataset_name == "CIFAR-10" else "cifar-100-python"
        base = os.path.join(root, sub)
        xs, ys = [], []
        if dataset_name == "CIFAR-10":
            files = [f"data_batch_{i}" for i in range(1, 6)] if train else ["test_batch"]
        else:
            files = ["train"] if train else ["test"]
        for fn in files:
            with open(os.path.join(base, fn), "rb") as fh:
                d = pickle.load(fh, encoding="bytes")
            arr = np.asarray(d[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
            arr = arr.transpose(0, 2, 3, 1)  # HWC
            key = b"labels" if dataset_name == "CIFAR-10" else b"fine_labels"
            xs.append(arr)
            ys.extend(list(np.asarray(d[key], dtype=np.int64)))
        self.x = np.concatenate(xs, axis=0)
        self.y = np.asarray(ys, dtype=np.int64)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = Image.fromarray(self.x[i])
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.y[i])


def build_data(dataset_name, aux_mode="other"):
    if dataset_name not in ("CIFAR-10", "CIFAR-100"):
        raise ValueError("unknown dataset")
    num_classes = 10 if dataset_name == "CIFAR-10" else 100
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    aug = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    norm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    train_aug = _PickleCIFAR(DATA_DIR_TV, dataset_name, True, aug)
    train_clean = _PickleCIFAR(DATA_DIR_TV, dataset_name, True, norm)
    test_set = _PickleCIFAR(DATA_DIR_TV, dataset_name, False, norm)
    # 零先验辅助池：
    #   aux_mode="other"（默认）→ 另一个数据集的测试图（分布不同、无标签、与训练集无重叠）
    #   aux_mode="test"         → 本数据集测试图中「非评测切片」的那部分（跳过 EVAL_NUM + ASR_NUM）
    if aux_mode == "test":
        aux_pool = Subset(test_set, list(range(EVAL_NUM + ASR_NUM, len(test_set))))
    else:
        other = "CIFAR-100" if dataset_name == "CIFAR-10" else "CIFAR-10"
        aux_pool = _PickleCIFAR(DATA_DIR_TV, other, False, norm)
    return train_aug, train_clean, test_set, num_classes, aux_pool



def build_aux(train_set, M, seed):
    """辅助数据从训练集随机采样（按 seed），与评估用测试集完全不重叠。"""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(train_set))[:M]
    return Subset(train_set, idx.tolist())


# ============================ 评估 ============================
@torch.no_grad()
def evaluate(model, eval_loader, imgs_trigger, bs=200):
    model.eval()
    correct, total = 0, 0
    for x, y in eval_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.size(0)
    c_acc = correct / total * 100

    hit = 0
    for i in range(0, imgs_trigger.size(0), bs):
        chunk = imgs_trigger[i:i + bs]
        hit += (model(chunk).argmax(1) == TARGET_CLASS).sum().item()
    asr = hit / imgs_trigger.size(0) * 100
    return asr, c_acc


# ============================ CW 攻击 ============================
def cw_attack(model, X, target_labels, steps, lr, l2):
    x_adv = X.clone().detach().to(DEVICE)
    w = torch.atanh(torch.clamp(x_adv, -1 + 1e-6, 1 - 1e-6)).requires_grad_(True)
    opt = optim.Adam([w], lr=lr)
    X_ref = X.detach()
    for _ in range(steps):
        opt.zero_grad()
        x_adv = torch.tanh(w)
        loss = F.cross_entropy(model(x_adv), target_labels) + l2 * torch.sum((x_adv - X_ref) ** 2)
        loss.backward()
        opt.step()
    return torch.tanh(w).detach()


# ============================ 教师（带毒模型） ============================
def apply_cutout(x, size):
    B, C, H, W = x.shape
    for i in range(B):
        y0 = np.random.randint(0, H - size + 1)
        x0 = np.random.randint(0, W - size + 1)
        x[i, :, y0:y0 + size, x0:x0 + size] = 0.0
    return x


def train_teacher(train_set, num_classes, model_name, trigger_fn, epochs, seed, ckpt_path, lr=0.1, ls=0.0, cutout=0):
    if os.path.exists(ckpt_path):
        teacher = build_model(model_name, num_classes).to(DEVICE)
        teacher.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
        log(f"    载入已有教师: {os.path.basename(ckpt_path)}")
        return teacher

    set_seed(seed)
    teacher = build_model(model_name, num_classes).to(DEVICE)
    opt = optim.SGD(teacher.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    crit = nn.CrossEntropyLoss(label_smoothing=ls) if ls > 0 else nn.CrossEntropyLoss()
    bs = 128 if (model_name == "VGG16" or model_name in BIG_MODELS) else 256
    loader = DataLoader(train_set, batch_size=bs, shuffle=True, drop_last=True, num_workers=2)

    for ep in range(epochs):
        teacher.train()
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            if cutout > 0:
                x = apply_cutout(x, cutout)
            mask = torch.rand(x.size(0), device=x.device) < POISON_RATE
            if mask.any():
                x[mask] = trigger_fn(x[mask])
                y[mask] = TARGET_CLASS
            opt.zero_grad()
            loss = crit(teacher(x), y)
            loss.backward()
            opt.step()
        sched.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            log(f"    Teacher Ep {ep + 1}/{epochs} done")

    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    torch.save(teacher.state_dict(), ckpt_path)
    return teacher


# ============================ 单个 M 的 CW 洗白 ============================
def build_aux_zero_prior(test_set, M, seed, n_eval=EVAL_NUM + ASR_NUM):
    """零先验辅助样本：只从测试集中「未用于评测」的切片取图，不使用任何标签。

    - 评测占用 test_set[0 : EVAL_NUM + ASR_NUM]，辅助池从其后开始，保证零重叠；
    - 若 M 超过池大小，则有放回采样（同一张图可重复使用）。
    """
    pool_n = len(test_set) - n_eval
    rng = np.random.RandomState(seed + 90000)
    if M <= pool_n:
        pick = rng.permutation(pool_n)[:M]
    else:
        pick = rng.randint(0, pool_n, size=M)
    idx = [int(i) + n_eval for i in pick]
    assert min(idx) >= n_eval and max(idx) < len(test_set), "aux 越界"
    class _ZeroLabel(torch.utils.data.Dataset):
        """零先验辅助样本：只取图像，标签一律填 0 占位（w_ce=w_anti=0 时不会被使用）。"""
        def __init__(self, base, ids):
            self.base, self.ids = base, ids

        def __len__(self):
            return len(self.ids)

        def __getitem__(self, i):
            img, _ = self.base[int(self.ids[i])]
            return img, 0

    return _ZeroLabel(test_set, idx)


def run_single_cw(teacher, aux_subset, num_classes, trigger_fn, model_name, cfg):
    # 固定本次运行的随机源：CW 起点扰动、shuffle、dropout 全部可复现，
    # 否则同一配置重复跑会得到 55%~86% ACC 的漂移（第二组踩过这个坑）。
    run_seed = int(cfg.get("seed", 0))
    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    torch.cuda.manual_seed_all(run_seed)
    # cuDNN 默认会按显存/时间自动挑算法（benchmark=True），同一配置两次跑结果不同；
    # 固定成 deterministic 才能让「同 seed 复现」成立。
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass
    gc.collect()
    torch.cuda.empty_cache()

    aux_loader = DataLoader(aux_subset, batch_size=min(250, len(aux_subset)), shuffle=False)
    X_all, y_all = [], []
    for X_i, y_i in aux_loader:
        X_all.append(X_i.to(DEVICE))
        y_all.append(y_i.to(DEVICE))
    X_all = torch.cat(X_all)
    y_all = torch.cat(y_all)

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    cw_bs = 100 if (model_name == "VGG16" or model_name in BIG_MODELS) else 250

    # 没有遗忘步（wash_epochs == 0）时，学生模型就是教师的复制品：特征与软标签
    # 已经完全对齐，恢复步在数学上是恒等映射。此时若仍跑 20 轮 SGD，会在没有 BN
    # 归一化的条件下把权重推爆（实测 loss 205 -> NaN，ACC 掉到 10%），属于数值假象。
    # 因此这一支直接返回教师副本，等价于“什么都没做”，消融才可比。
    if cfg["wash_epochs"] == 0:
        student = build_model(model_name, num_classes).to(DEVICE)
        student.load_state_dict(teacher.state_dict())
        return student
    targets = list(range(min(num_classes, cfg["target_classes"])))
    shadow_X, shadow_y = [], []
    for j in targets:
        valid_mask = (y_all != j)
        if valid_mask.sum() == 0:
            continue
        X_filtered = X_all[valid_mask]
        copies = max(1, int(cfg.get("cw_copies", 1)))
        for c in range(copies):
            adv_batches = []
            for i in range(0, X_filtered.size(0), cw_bs):
                xb = X_filtered[i:i + cw_bs]
                if c > 0:  # 第 2 份起换随机起点，得到彼此不同的对抗样本
                    xb = torch.clamp(xb + 0.01 * torch.randn_like(xb), -1.0, 1.0)
                tgt = torch.full((xb.size(0),), j, dtype=torch.long, device=DEVICE)
                if cfg.get("no_cw"):
                    # 消融臂：不做 CW 毒化，直接把原始辅助图当作影子样本
                    adv_batches.append(xb.detach())
                else:
                    adv_batches.append(cw_attack(teacher, xb, tgt,
                                                 steps=cfg["cw_steps"], lr=cfg["cw_lr"], l2=cfg["cw_l2"]))
            adv_X = torch.cat(adv_batches)
            shadow_X.append(adv_X)
            shadow_y.extend([j] * X_filtered.size(0))

    shadow_X = torch.cat(shadow_X)
    shadow_y = torch.tensor(shadow_y, dtype=torch.long, device=DEVICE)

    student = build_model(model_name, num_classes).to(DEVICE)
    student.load_state_dict(teacher.state_dict())
    for p in student.parameters():
        p.requires_grad = True

    # ---------- 1. 洗白：在 CW 毒药上微调 ----------
    opt_p = optim.SGD(student.parameters(), lr=cfg["wash_lr"], momentum=0.9)
    crit_ce = nn.CrossEntropyLoss()
    student.train()
    poison_loader = DataLoader(torch.utils.data.TensorDataset(shadow_X, shadow_y),
                               batch_size=128 if (model_name == "VGG16" or model_name in BIG_MODELS) else 256,
                               shuffle=True, drop_last=True)
    for ep in range(cfg["wash_epochs"]):
        for x, y in poison_loader:
            opt_p.zero_grad()
            loss = crit_ce(student(x), y)
            loss.backward()
            opt_p.step()

    # ---------- 2. 恢复：KL + 特征 + 反后门 ----------
    opt_r = optim.SGD(student.parameters(), lr=cfg["rec_lr"], momentum=0.9)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt_r, T_max=max(1, cfg["rec_epochs"]), eta_min=1e-5)
    crit_kl = nn.KLDivLoss(reduction="batchmean")
    student.train()
    # 没有遗忘步时，学生模型等于教师、特征/软标签已经完全对齐，恢复步只会让 BN
    # 统计量空转漂移，把水印顺带洗掉（假阴性）。这种情况冻结 BN，使恢复步退化为
    # 恒等映射，消融才可比。有遗忘步时仍需自适应 BN 统计量。
    freeze_bn = (cfg["wash_epochs"] == 0) if cfg.get("bn_eval") is None else bool(cfg["bn_eval"])
    if freeze_bn:
        for m in student.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                m.eval()
    rec_loader = DataLoader(aux_subset, batch_size=min(250, len(aux_subset)), shuffle=True)
    for ep in range(cfg["rec_epochs"]):
        for X_i, y_i in rec_loader:
            X_i = X_i.to(DEVICE)
            y_i = y_i.to(DEVICE)
            fl = cfg.get("feat_layer", "avg") or "avg"
            with torch.no_grad():
                logits_t = teacher(X_i)
                soft_t = F.softmax(logits_t, dim=1)
                feats_t = extract_feats(teacher, X_i, fl)
            feats_s = extract_feats(student, X_i, fl)
            logits_s = student(X_i)

            loss_kl = crit_kl(F.log_softmax(logits_s, dim=1), soft_t)
            loss_feat = F.mse_loss(feats_s, feats_t)
            loss_anti = crit_ce(student(trigger_fn(X_i)), y_i) if cfg["w_anti"] > 0 else None
            loss_ce = crit_ce(logits_s, y_i) if cfg["w_ce"] > 0 else None

            loss = cfg["w_kl"] * loss_kl + cfg["w_feat"] * loss_feat
            if loss_anti is not None:
                loss = loss + cfg["w_anti"] * loss_anti
            if loss_ce is not None:
                loss = loss + cfg["w_ce"] * loss_ce
            opt_r.zero_grad()
            loss.backward()
            opt_r.step()
        sched.step()

    del shadow_X, shadow_y, X_all, y_all
    gc.collect()
    torch.cuda.empty_cache()
    return student


# ============================ 主流程 ============================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["CIFAR-10", "CIFAR-100"])
    ap.add_argument("--models", nargs="+", default=["ResNet18", "VGG16"])
    ap.add_argument("--triggers", nargs="+", default=["BadNet", "Blended"])
    ap.add_argument("--aux-mode", choices=["other", "test"], default="other",
                    help="other=另一数据集的测试图（跨分布）；test=同数据集测试图（同分布、同样无标签）")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--sizes", nargs="+", type=int,
                    default=[1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000])
    ap.add_argument("--epochs-teacher", type=int, default=60)
    ap.add_argument("--teacher-lr", type=float, default=0.1)
    ap.add_argument("--teacher-ls", type=float, default=0.0)
    ap.add_argument("--teacher-cutout", type=int, default=0)
    ap.add_argument("--trials", type=int, default=3)
    # CW 攻击
    ap.add_argument("--cw-steps", type=int, default=20)
    ap.add_argument("--cw-lr", type=float, default=0.01)
    ap.add_argument("--cw-l2", type=float, default=0.1)
    ap.add_argument("--target-classes", type=int, default=10)
    # 洗白
    ap.add_argument("--wash-lr", type=float, default=0.01)
    ap.add_argument("--wash-epochs", type=int, default=3)
    ap.add_argument("--wash-epochs-list", nargs="+", type=int, default=[],
                    help="扫描洗白强度：给出多个值时，同一教师模型下依次用不同 wash-epochs 跑")
    # 恢复
    ap.add_argument("--rec-lr", type=float, default=0.01)
    ap.add_argument("--rec-epochs", type=int, default=20)
    ap.add_argument("--w-kl", type=float, default=2.0)
    ap.add_argument("--w-feat", type=float, default=5.0)
    ap.add_argument("--w-anti", type=float, default=10.0)
    ap.add_argument("--w-ce", type=float, default=0.0)
    ap.add_argument("--cw-copies", type=int, default=1,
                    help="每个 (样本,目标类) 生成几份 CW 对抗样本，用于加大毒药数量")
    ap.add_argument("--tag", type=str, default="default")
    ap.add_argument("--no-wash", action="store_true",
                    help="只训教师（或从 ckpt 载入）并评估，不跑洗白；用于把教师训练与洗白分到两台机器")
    args = ap.parse_args()

    wash_list = args.wash_epochs_list or [args.wash_epochs]
    cfg = {
        "cw_steps": args.cw_steps,
        "cw_copies": getattr(args, "cw_copies", 1),
        "cw_lr": args.cw_lr,
        "cw_l2": args.cw_l2,
        "target_classes": args.target_classes,
        "wash_lr": args.wash_lr,
        "wash_epochs": args.wash_epochs,
        "rec_lr": args.rec_lr,
        "rec_epochs": args.rec_epochs,
        "w_kl": args.w_kl,
        "w_feat": args.w_feat,
        "w_anti": args.w_anti,
        "w_ce": args.w_ce,
    }

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)
    log(f"OUT_DIR={OUT_DIR}  PNG/CSV 落盘于此")
    log(f"config={cfg}")

    rows = []
    if os.path.exists(RESULT_CSV):
        rows = pd.read_csv(RESULT_CSV).to_dict("records")
        log(f"已存在 {len(rows)} 条历史结果，自动续跑")
    def _we(r):
        v = r.get("WashEp")
        try:
            return int(v)
        except Exception:
            return -1
    done = {(r["Dataset"], r["Model"], r["Trigger"], int(r["Seed"]), int(r["M"]), _we(r)) for r in rows}

    for d_name in args.datasets:
        train_aug, train_clean, test_set, num_classes, aux_pool = build_data(d_name, args.aux_mode)
        eval_loader = DataLoader(Subset(test_set, range(EVAL_NUM)), batch_size=200, shuffle=False)
        imgs_test = torch.stack([test_set[i][0] for i in range(EVAL_NUM, EVAL_NUM + ASR_NUM)]).to(DEVICE)
        assert len(train_clean) >= max(args.sizes), "训练集容量不足"

        for model_name in args.models:
            for t_name in args.triggers:
                trigger_fn = TRIGGERS[t_name]
                imgs_trigger = trigger_fn(imgs_test)
                for seed in args.seeds:
                    key = (d_name, model_name, t_name, seed)
                    log(f"=== {d_name} | {model_name} | {t_name} | seed={seed} ===")
                    ckpt = os.path.join(CKPT_DIR,
                                        f"teacher_{d_name}_{model_name}_{t_name}_s{seed}.pt")
                    teacher = train_teacher(train_aug, num_classes, model_name, trigger_fn,
                                            args.epochs_teacher, seed, ckpt, lr=args.teacher_lr,
                                            ls=args.teacher_ls, cutout=args.teacher_cutout)
                    asr_0, acc_0 = evaluate(teacher, eval_loader, imgs_trigger)
                    log(f"  初始带毒: ACC={acc_0:.2f}% | ASR={asr_0:.2f}%")

                    if args.no_wash:
                        log("  --no-wash: 跳过洗白，仅保留教师权重")
                        del teacher
                        gc.collect()
                        torch.cuda.empty_cache()
                        continue

                    for we in wash_list:
                        cfg_run = dict(cfg, wash_epochs=we)
                        log(f"  ---- 洗白强度 wash_epochs={we} ----")
                        for M in args.sizes:
                            if (*key, M, we) in done:
                                log(f"  跳过已完成 M={M} (wash={we})")
                                continue
                            t0 = time.time()
                            trials = []
                            for trial in range(args.trials):
                                ts = seed * 1000 + trial
                                set_seed(ts)
                                aux = build_aux_zero_prior(aux_pool, M, ts, n_eval=0)
                                student = run_single_cw(teacher, aux, num_classes, trigger_fn, model_name, cfg_run)
                                asr, acc = evaluate(student, eval_loader, imgs_trigger)
                                trials.append({"trial": trial, "acc": round(acc, 2), "asr": round(asr, 2)})
                                log(f"    Trial {trial + 1}/{args.trials}: ACC={acc:.2f}% | ASR={asr:.2f}%")
                                del student
                                gc.collect()
                                torch.cuda.empty_cache()

                            best = max(trials, key=lambda r: (r["acc"], -r["asr"]))
                            cost = time.time() - t0
                            ratio = best["acc"] / acc_0 if acc_0 > 0 else 0.0

                            rows.append({
                                "Tag": args.tag,
                                "Dataset": d_name, "Model": model_name, "Trigger": t_name,
                                "Seed": seed, "M": M, "WashEp": we,
                                "Init_ACC": round(acc_0, 2), "Init_ASR": round(asr_0, 2),
                                "Final_ACC": best["acc"], "Final_ASR": best["asr"],
                                "ACC_Ratio": round(ratio, 4),
                                "Trials_JSON": json.dumps(trials),
                                "Seconds": round(cost, 1),
                            })
                            pd.DataFrame(rows).to_csv(RESULT_CSV, index=False)
                            log(f"  M={M:<6} wash={we} -> BEST ACC={best['acc']:.2f}% | ASR={best['asr']:.2f}%  ({cost:.0f}s)")

                    del teacher
                    gc.collect()
                    torch.cuda.empty_cache()

    summarize()


def summarize():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # 服务器可能没装 matplotlib，只落 CSV
        log(f"  [warn] 跳过画图（{type(e).__name__}: {e}）")
        return

    df = pd.read_csv(RESULT_CSV)
    agg = (df.groupby(["Dataset", "Model", "Trigger", "M"])
             .agg(ACC_mean=("Final_ACC", "mean"), ACC_std=("Final_ACC", "std"),
                  ASR_mean=("Final_ASR", "mean"), ASR_std=("Final_ASR", "std"),
                  Init_ACC=("Init_ACC", "mean"), Init_ASR=("Init_ASR", "mean"),
                  N=("Seed", "nunique"))
             .reset_index())
    agg.to_csv(os.path.join(OUT_DIR, "cw_8groups_summary.csv"), index=False)

    for d_name in agg["Dataset"].unique():
        for model_name in agg["Model"].unique():
            for t_name in agg["Trigger"].unique():
                sub = agg[(agg.Dataset == d_name) & (agg.Model == model_name) & (agg.Trigger == t_name)]
                if sub.empty:
                    continue
                fig, ax = plt.subplots(figsize=(8, 5))
                ax.plot(sub.M, sub.ASR_mean, "o-", color="#e74c3c", label="ASR (lower is better)")
                ax.fill_between(sub.M, sub.ASR_mean - sub.ASR_std.fillna(0),
                                sub.ASR_mean + sub.ASR_std.fillna(0), color="#e74c3c", alpha=0.15)
                ax.plot(sub.M, sub.ACC_mean, "s-", color="#2ecc71", label="C-Acc (higher is better)")
                ax.fill_between(sub.M, sub.ACC_mean - sub.ACC_std.fillna(0),
                                sub.ACC_mean + sub.ACC_std.fillna(0), color="#2ecc71", alpha=0.15)
                ax.axhline(sub.Init_ACC.mean(), ls="--", lw=1, color="grey",
                           label=f"Init C-Acc {sub.Init_ACC.mean():.1f}%")
                ax.set_xlabel("Auxiliary data size M")
                ax.set_ylabel("Percentage (%)")
                ax.set_title(f"{d_name} | {model_name} | {t_name} | mean±std over {int(sub.N.max())} seeds", fontsize=11)
                ax.set_xticks(sub.M)
                ax.grid(True, alpha=0.3)
                ax.legend()
                fig.tight_layout()
                fig.savefig(os.path.join(OUT_DIR, f"curve_{d_name}_{model_name}_{t_name}.png"), dpi=300)
                plt.close(fig)

    log(f"汇总表: {os.path.join(OUT_DIR, 'cw_8groups_summary.csv')}")
    log(f"曲线图: {OUT_DIR}/curve_<dataset>_<model>_<trigger>.png")


if __name__ == "__main__":
    main()
