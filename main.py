from __future__ import annotations
import argparse
import os
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from src.build_dataloaders import from_imagefolder, from_csv
from src.model import ModelConfig, build_model_bundle
from src.train import fit
from src.evaluate import run_evaluation
from src.dataset import CSVDataset, build_transforms


def parse_args():
    # Tham số dòng lệnh gọn cho train/eval
    p = argparse.ArgumentParser(description="Skin Lesion Classification")
    p.add_argument("--csv", action="store_true", help="Dùng CSV thay vì ImageFolder")
    p.add_argument("--data_root", type=str, default="data", help="Thư mục dữ liệu gốc")
    p.add_argument("--train_csv", type=str, default="data/splits/train.csv")
    p.add_argument("--val_csv", type=str, default="data/splits/val.csv")
    p.add_argument("--test_csv", type=str, default="", help="CSV test (tùy chọn)")
    p.add_argument("--root_images", type=str, default="data/raw", help="Thư mục chứa ảnh khi dùng CSV")
    p.add_argument("--arch", type=str, default="resnet18", choices=["resnet18", "efficientnet_b0"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--freeze_backbone", action="store_true", help="Đóng băng backbone")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--pretrained", action="store_true", help="Dùng pretrained ImageNet")
    p.add_argument("--out_dir", type=str, default="models")
    p.add_argument("--patience", type=int, default=10)
    return p.parse_args()


def _auto_num_workers() -> int:
    # Windows dễ lỗi pickling → để 0; hệ khác có thể tăng tùy máy.
    return 0 if os.name == "nt" else 2


def build_loaders(args):
    # Tạo dataloader theo ImageFolder/CSV
    nw = _auto_num_workers()
    if args.csv:
        train_ld, val_ld, classes = from_csv(
            args.train_csv, args.val_csv, args.root_images,
            img_size=args.img_size, batch_size=args.batch_size, num_workers=nw, use_sampler=True
        )
        # Test loader nếu có CSV test
        test_ld = None
        if args.test_csv and Path(args.test_csv).exists():
            tf = build_transforms(args.img_size, is_train=False)
            test_ds = CSVDataset(args.test_csv, root=args.root_images, transform=tf, class_names=classes)
            test_ld = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw)
        else:
            test_ld = val_ld
        return train_ld, val_ld, test_ld, classes
    else:
        train_ld, val_ld, classes = from_imagefolder(
            args.data_root, img_size=args.img_size, batch_size=args.batch_size, num_workers=nw, use_sampler=True
        )
        return train_ld, val_ld, val_ld, classes


def main():
    # Ghép pipeline: loaders → model → train → eval
    args = parse_args()
    train_ld, val_ld, test_ld, classes = build_loaders(args)

    cfg = ModelConfig(
        arch=args.arch,
        num_classes=len(classes),
        pretrained=args.pretrained,
        freeze_backbone=args.freeze_backbone,
        dropout=args.dropout,
        opt_name="adamw",
        lr=args.lr,
        weight_decay=args.weight_decay,
        scheduler="cosine",
        epochs=args.epochs,
        label_smoothing=0.0,
    )

    model, criterion, optimizer, sched = build_model_bundle(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device} | Classes: {classes}")
    result = fit(
        model=model,
        train_loader=train_ld,
        val_loader=val_ld,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=sched,
        epochs=cfg.epochs,
        device=device,
        out_dir=args.out_dir,
        early_patience=args.patience,
        seed=42,
    )

    print("\n==> Training summary:", result)

    model_path = result["best_path"]
    test_loader = test_ld

    def builder():
        # Khởi tạo lại model cùng cấu hình để load state_dict
        m, _, _, _ = build_model_bundle(cfg)
        return m

    metrics = run_evaluation(
        model_path=model_path,
        model_builder=builder,
        loader=test_loader,
        class_names=classes,
        device=device,
        out_path="outputs/confusion_matrix.png",
    )
    print("\n==> Test metrics:", metrics)


if __name__ == "__main__":
    main()

