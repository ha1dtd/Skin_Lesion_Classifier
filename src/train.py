from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import csv
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import GradScaler as AmpGradScaler
from torch.cuda.amp import autocast


# Cố định seed cho tái lập
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# Tính accuracy top-1
@torch.no_grad()
def accuracy(output: torch.Tensor, target: torch.Tensor) -> float:
    pred = output.argmax(dim=1)
    return (pred == target).float().mean().item()


# Ghi CSV log (append)
def append_log(csv_path: Path, row: Dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# Lưu checkpoint
def save_checkpoint(state: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path.as_posix())


# Early stopping đơn giản theo val_loss
@dataclass
class EarlyStopping:
    patience: int = 10
    best_loss: float = math.inf
    num_bad: int = 0
    stopped: bool = False

    def step(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - 1e-6:
            self.best_loss = val_loss
            self.num_bad = 0
        else:
            self.num_bad += 1
            if self.num_bad >= self.patience:
                self.stopped = True
        return self.stopped


# Huấn luyện 1 epoch
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[AmpGradScaler] = None,
    amp: bool = True,
) -> Tuple[float, float]:
    model.train()
    total_loss, total_acc, n_batches = 0.0, 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        if amp and scaler is not None:
            with autocast(dtype=torch.float16):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
        total_loss += loss.item()
        total_acc += accuracy(logits.detach(), y)
        n_batches += 1
    return total_loss / max(n_batches, 1), total_acc / max(n_batches, 1)


# Đánh giá 1 epoch
@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp: bool = True,
) -> Tuple[float, float]:
    model.eval()
    total_loss, total_acc, n_batches = 0.0, 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if amp:
            with autocast(dtype=torch.float16):
                logits = model(x)
                loss = criterion(logits, y)
        else:
            logits = model(x)
            loss = criterion(logits, y)
        total_loss += loss.item()
        total_acc += accuracy(logits, y)
        n_batches += 1
    return total_loss / max(n_batches, 1), total_acc / max(n_batches, 1)


# Vòng lặp train đầy đủ
def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    epochs: int = 20,
    device: Optional[torch.device] = None,
    out_dir: str | Path = "models",
    early_patience: int = 10,
    seed: int = 42,
) -> Dict[str, Any]:
    set_seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # AMP chỉ bật khi có CUDA (loại cảnh báo trên CPU)
    use_amp = torch.cuda.is_available()
    scaler = AmpGradScaler("cuda") if use_amp else None

    out_dir = Path(out_dir)
    best_path = out_dir / "best_model.pth"
    last_path = out_dir / "last_epoch.pth"
    log_path = out_dir / "log_train.csv"

    stopper = EarlyStopping(patience=early_patience)
    best_state = None
    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler, amp=use_amp
        )
        val_loss, val_acc = validate_one_epoch(
            model, val_loader, criterion, device, amp=use_amp
        )

        if scheduler is not None:
            scheduler.step()

        # Cập nhật best theo val_loss (ưu tiên tổng quát)
        is_best = val_loss < (stopper.best_loss - 1e-6)
        if is_best:
            best_acc = val_acc
            best_state = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
            save_checkpoint(best_state, best_path)

        # Ghi last checkpoint
        save_checkpoint(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_acc": val_acc,
            },
            last_path,
        )

        # Ghi log CSV
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "secs": round(time.time() - t0, 2),
        }
        append_log(log_path, row)

        # In ngắn gọn
        print(
            f"[{epoch:03d}/{epochs}] "
            f"lr={row['lr']:.2e} "
            f"train_loss={row['train_loss']:.4f} acc={row['train_acc']:.4f}  "
            f"val_loss={row['val_loss']:.4f} acc={row['val_acc']:.4f}  "
            f"time={row['secs']}s"
        )

        # Kiểm tra early stopping
        if stopper.step(val_loss):
            print(f"Early stopped at epoch {epoch} (patience={early_patience}).")
            break

    # Trả về kết quả cuối cùng
    return {
        "best_path": best_path.as_posix(),
        "last_path": last_path.as_posix(),
        "best_val_acc": best_acc,
        "best_val_loss": stopper.best_loss,
        "log_csv": log_path.as_posix(),
        "device": str(device),
    }
