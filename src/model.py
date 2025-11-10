from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, Optional
import torch
import torch.nn as nn
from torchvision.models import (
    resnet18, ResNet18_Weights,
    efficientnet_b0, EfficientNet_B0_Weights,
)


# Đếm tham số để log nhanh
def count_params(model: nn.Module) -> tuple[int, int]:
    # (trainable, total)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


# Đóng băng backbone theo cờ freeze
def _set_freeze(model: nn.Module, freeze: bool) -> None:
    for p in model.parameters():
        p.requires_grad = not freeze


# Tạo head phân loại chuẩn (Linear + optional Dropout)
def _make_head(in_features: int, num_classes: int, dropout: float = 0.0) -> nn.Sequential:
    layers = []
    if dropout and dropout > 0:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(in_features, num_classes, bias=True))
    return nn.Sequential(*layers)


# Khởi tạo model transfer learning (ResNet18 / EfficientNet-B0)
def create_model(
    arch: str,
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    dropout: float = 0.0,
) -> nn.Module:
    arch = arch.lower()
    if arch == "resnet18":
        # Gọi ResNet18 + thay fc
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = resnet18(weights=weights)
        in_features = m.fc.in_features
        _set_freeze(m, freeze_backbone)
        m.fc = _make_head(in_features, num_classes, dropout)
        return m

    if arch == "efficientnet_b0":
        # Gọi EfficientNet-B0 + thay classifier
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = efficientnet_b0(weights=weights)
        in_features = m.classifier[-1].in_features
        _set_freeze(m, freeze_backbone)
        m.classifier[-1] = nn.Linear(in_features, num_classes, bias=True)  # giữ layout gốc
        if dropout and dropout > 0:
            # chèn Dropout trước Linear nếu cần
            m.classifier = nn.Sequential(
                nn.Dropout(p=dropout),
                m.classifier[-1],
            )
        return m

    raise ValueError(f"Unsupported arch: {arch}. Use 'resnet18' or 'efficientnet_b0'.")


# Loss chuẩn với tuỳ chọn label smoothing / class weights
def build_criterion(
    label_smoothing: float = 0.0,
    class_weights: Optional[torch.Tensor] = None,
) -> nn.Module:
    # CrossEntropyLoss với smoothing/weights
    return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)


# Optimizer phổ biến (AdamW mặc định)
def build_optimizer(
    params: Iterable[torch.Tensor],
    name: str = "adamw",
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    momentum: float = 0.9,
) -> torch.optim.Optimizer:
    name = name.lower()
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=True)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {name}")


# Scheduler gọn nhẹ (Cosine / Step)
def build_scheduler(
    optimizer: torch.optim.Optimizer,
    name: str = "cosine",
    epochs: int = 50,
    step_size: int = 15,
    gamma: float = 0.1,
    min_lr: float = 1e-6,
):
    name = name.lower()
    if name == "cosine":
        # CosineAnnealingLR đơn giản
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=min_lr)
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    if name == "none":
        return None
    raise ValueError(f"Unsupported scheduler: {name}")


# Gói cấu hình model để log
@dataclass
class ModelConfig:
    arch: str = "resnet18"
    num_classes: int = 2
    pretrained: bool = True
    freeze_backbone: bool = True
    dropout: float = 0.0
    opt_name: str = "adamw"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    scheduler: str = "cosine"
    epochs: int = 50
    label_smoothing: float = 0.0


# Xây đầy đủ: model + criterion + optimizer + scheduler
def build_model_bundle(cfg: ModelConfig, class_weights: Optional[torch.Tensor] = None):
    # Tạo model/criterion/optimizer/scheduler theo cấu hình
    model = create_model(
        arch=cfg.arch,
        num_classes=cfg.num_classes,
        pretrained=cfg.pretrained,
        freeze_backbone=cfg.freeze_backbone,
        dropout=cfg.dropout,
    )
    criterion = build_criterion(label_smoothing=cfg.label_smoothing, class_weights=class_weights)
    optimizer = build_optimizer(model.parameters(), name=cfg.opt_name, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = build_scheduler(optimizer, name=cfg.scheduler, epochs=cfg.epochs)
    return model, criterion, optimizer, sched
