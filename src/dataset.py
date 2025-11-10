# src/dataset.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
from PIL import Image, ImageFile, ImageOps
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

# Cho phép nạp ảnh bị truncate nhẹ thay vì lỗi
ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def _ensure_exists(path: Path) -> None:
    # Báo lỗi rõ ràng nếu đường dẫn không tồn tại
    if not path.exists():
        raise FileNotFoundError(f"Path not found: {path}")


def build_transforms(img_size: int = 224, is_train: bool = True) -> T.Compose:
    # Tạo pipeline transform (không dùng lambda để tránh lỗi pickling Windows)
    if is_train:
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.2),
            T.RandomRotation(degrees=15),
            T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    else:
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])


@dataclass(frozen=True)
class Sample:
    # Kiểu dữ liệu trả về mẫu (tham khảo)
    image: torch.Tensor
    label: int


class CSVDataset(Dataset[Tuple[torch.Tensor, int]]):
    # Dataset đọc từ CSV (cột: image_path, label) với mapping nhãn tự động
    def __init__(
        self,
        csv_file: str | Path,
        root: Optional[str | Path] = None,
        transform: Optional[T.Compose] = None,
        class_names: Optional[List[str]] = None,
        strict_paths: bool = True,
    ) -> None:
        csv_file = Path(csv_file)
        _ensure_exists(csv_file)

        self.root = Path(root).resolve() if root else None
        self.transform = transform
        self.strict_paths = strict_paths

        # Đọc CSV và kiểm tra cột bắt buộc
        df = pd.read_csv(csv_file)
        needed_cols = {"image_path", "label"}
        if not needed_cols.issubset(df.columns):
            raise ValueError(
                f"{csv_file} must contain columns {sorted(needed_cols)}; got {sorted(df.columns)}"
            )

        # Chuẩn hoá đường dẫn ảnh và lọc ảnh thiếu (tuỳ chọn)
        paths: List[Path] = []
        labels: List = []
        for p_str, y in zip(df["image_path"].astype(str), df["label"]):
            p = Path(p_str)
            if self.root and not p.is_absolute():
                p = self.root / p
            if self.strict_paths:
                _ensure_exists(p)
                paths.append(p.resolve())
                labels.append(y)
            else:
                if p.exists():
                    paths.append(p.resolve())
                    labels.append(y)

        if len(paths) == 0:
            raise RuntimeError("No valid samples found after path resolution.")

        # Xác định danh sách lớp (ưu tiên class_names; nếu không thì suy ra)
        if class_names is not None:
            self.class_names = list(class_names)
        else:
            s = pd.Series(labels)
            if pd.api.types.is_integer_dtype(s) or pd.api.types.is_float_dtype(s):
                uniq_ids = sorted(set(int(v) for v in labels))
                self.class_names = [str(i) for i in uniq_ids]
            else:
                self.class_names = sorted(set(str(v) for v in labels))

        # Tạo mapping lớp → index
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}

        # Chuyển mọi nhãn về index int
        y_indices: List[int] = []
        for y in labels:
            if isinstance(y, str):
                if y not in self.class_to_idx:
                    raise ValueError(f"Unknown label '{y}' not in {self.class_names}")
                y_indices.append(self.class_to_idx[y])
            else:
                y_indices.append(self.class_to_idx.get(str(int(y)), int(y)))

        self._paths = paths
        self._targets = y_indices

    def __len__(self) -> int:
        # Số mẫu trong dataset
        return len(self._paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        # Trả về (tensor ảnh đã transform, nhãn index)
        path = self._paths[idx]
        target = self._targets[idx]
        with Image.open(path) as im:
            im = im.convert("RGB")
            im = ImageOps.exif_transpose(im)  # sửa hướng ảnh theo EXIF (tránh lambda trong transforms)
        if self.transform is not None:
            im = self.transform(im)
        return im, int(target)

    @property
    def num_classes(self) -> int:
        # Số lượng lớp
        return len(self.class_names)

    def describe(self) -> str:
        # Chuỗi mô tả nhanh số mẫu theo từng lớp
        counts = pd.Series(self._targets).value_counts().sort_index()
        pairs = [f"{self.class_names[i]}: {int(c)}" for i, c in counts.items()]
        return f"samples={len(self)}, classes={self.num_classes} -> {{ " + ", ".join(pairs) + " }}"


__all__ = ["IMAGENET_MEAN", "IMAGENET_STD", "build_transforms", "CSVDataset"]
