from __future__ import annotations
from pathlib import Path
import os
import numpy as np
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.datasets import ImageFolder
from .dataset import CSVDataset, build_transforms


def _make_sampler(targets: list[int], num_classes: int) -> WeightedRandomSampler:
    # Tạo sampler cân bằng lớp theo tần suất xuất hiện
    counts = np.bincount(targets, minlength=num_classes).astype(float)
    weights = 1.0 / np.maximum(counts, 1e-6)
    sample_weights = np.array([weights[t] for t in targets], dtype=np.float32)
    return WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)


def _loader_kwargs(num_workers: int) -> dict:
    # Cấu hình DataLoader an toàn: Windows/CPU → không persistent_workers
    has_cuda = os.environ.get("CUDA_VISIBLE_DEVICES", "") != ""  # thô sơ, vẫn sẽ đúng nếu torch.cuda.is_available()
    pin = False  # CPU máy bạn → False; nếu sau này dùng GPU, có thể đổi True
    if num_workers > 0 and os.name == "nt":
        return dict(num_workers=num_workers, pin_memory=pin, persistent_workers=False)
    return dict(num_workers=num_workers, pin_memory=pin, persistent_workers=(num_workers > 0))


def _get_targets(ds) -> list[int]:
    # Lấy nhãn nhanh: ưu tiên thuộc tính .targets nếu có (ImageFolder/CSVDataset)
    if hasattr(ds, "targets"):
        return list(getattr(ds, "targets"))
    # Fallback: truy cập từng phần tử (chậm hơn)
    return [ds[i][1] for i in range(len(ds))]


def from_imagefolder(
    data_root: str | Path,
    img_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 0,   # Windows khuyến nghị 0; bạn có thể tăng khi cần
    use_sampler: bool = True,
):
    # Dataloader cho dữ liệu chia thư mục train/val theo class
    data_root = Path(data_root)
    train_tf = build_transforms(img_size, True)
    val_tf = build_transforms(img_size, False)
    train_ds = ImageFolder(data_root / "train", transform=train_tf)
    val_ds = ImageFolder(data_root / "val", transform=val_tf)

    # Dataloader train (dùng sampler nếu imbalance)
    if use_sampler:
        targets = _get_targets(train_ds)
        sampler = _make_sampler(targets, len(train_ds.classes))
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler, **_loader_kwargs(num_workers)
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, **_loader_kwargs(num_workers)
        )

    # Dataloader validation
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, **_loader_kwargs(num_workers)
    )
    return train_loader, val_loader, train_ds.classes


def from_csv(
    train_csv: str | Path,
    val_csv: str | Path,
    root_images: str | Path,
    img_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 0,   # Windows khuyến nghị 0; bạn có thể tăng khi cần
    use_sampler: bool = True,
    class_names: list[str] | None = None,
):
    # Dataloader cho dữ liệu lưu theo CSV (ảnh + nhãn)
    train_tf = build_transforms(img_size, True)
    val_tf = build_transforms(img_size, False)
    train_ds = CSVDataset(train_csv, root_images, train_tf, class_names)
    val_ds = CSVDataset(val_csv, root_images, val_tf, train_ds.class_names)

    # Dataloader train (dùng sampler nếu imbalance)
    if use_sampler:
        targets = _get_targets(train_ds)
        sampler = _make_sampler(targets, train_ds.num_classes)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler, **_loader_kwargs(num_workers)
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, **_loader_kwargs(num_workers)
        )

    # Dataloader validation
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, **_loader_kwargs(num_workers)
    )
    return train_loader, val_loader, train_ds.class_names


__all__ = ["from_imagefolder", "from_csv"]
