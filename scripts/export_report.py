# scripts/export_report.py
from __future__ import annotations
from pathlib import Path
import sys
import shutil
import datetime as dt
import pandas as pd
import torch

# Thêm project root vào sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import ModelConfig, build_model_bundle
from src.evaluate import run_evaluation
from src.dataset import build_transforms, CSVDataset
from torch.utils.data import DataLoader


def _load_classes(train_csv: Path) -> list[str]:
    df = pd.read_csv(train_csv)
    return sorted(df["label"].astype(str).unique().tolist())


def _make_loader(csv_path: Path, root_images: Path, img_size: int, batch_size: int, class_names: list[str]) -> DataLoader:
    tf = build_transforms(img_size, is_train=False)
    ds = CSVDataset(csv_path, root=root_images, transform=tf, class_names=class_names)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


def main():
    # Đường dẫn mặc định
    train_csv = ROOT / "data/splits/train.csv"
    val_csv   = ROOT / "data/splits/val.csv"
    test_csv  = ROOT / "data/splits/test.csv"
    root_imgs = ROOT
    ckpt_path = ROOT / "models/best_model.pth"
    log_csv   = ROOT / "models/log_train.csv"
    cm_png_in = ROOT / "outputs/confusion_matrix.png"

    report_dir = ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = report_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # Lấy class names & chuẩn bị loader test
    class_names = _load_classes(train_csv)
    test_loader = _make_loader(test_csv, root_imgs, img_size=224, batch_size=64, class_names=class_names)

    # Cấu hình model y hệt khi train (resnet18 mặc định)
    cfg = ModelConfig(
        arch="resnet18",
        num_classes=len(class_names),
        pretrained=False,
        freeze_backbone=False,
        dropout=0.0,
        opt_name="adamw",
        lr=1e-3,
        weight_decay=1e-4,
        scheduler="cosine",
        epochs=1,
        label_smoothing=0.0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def builder():
        m, _, _, _ = build_model_bundle(cfg)
        return m

    # Chạy đánh giá để chắc chắn có số liệu & vẽ lại confusion matrix bản riêng cho báo cáo
    cm_png_out = assets_dir / "confusion_matrix.png"
    metrics = run_evaluation(
        model_path=ckpt_path.as_posix(),
        model_builder=builder,
        loader=test_loader,
        class_names=class_names,
        device=device,
        out_path=cm_png_out.as_posix(),
    )

    # Sao chép các hình minh hoạ nếu có
    try:
        pred_demo = ROOT / "outputs/pred_demo.png"
        gradcam_demo = ROOT / "outputs/gradcam_demo.png"
        if pred_demo.exists():
            shutil.copy2(pred_demo, assets_dir / "pred_demo.png")
        if gradcam_demo.exists():
            shutil.copy2(gradcam_demo, assets_dir / "gradcam_demo.png")
    except Exception:
        pass

    # Đọc lịch sử train (nếu có)
    hist_md = ""
    if log_csv.exists():
        df_log = pd.read_csv(log_csv)
        last = df_log.tail(1).to_dict(orient="records")[0]
        hist_md = (
            "| epoch | lr | train_loss | train_acc | val_loss | val_acc | secs |\n"
            "|---:|---:|---:|---:|---:|---:|---:|\n" +
            "\n".join(
                f"| {int(r.epoch)} | {r.lr:.2e} | {r.train_loss:.4f} | {r.train_acc:.4f} "
                f"| {r.val_loss:.4f} | {r.val_acc:.4f} | {r.secs:.2f} |"
                for r in df_log.itertuples(index=False)
            )
        )
    else:
        last = {}

    # Tạo report markdown
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    md = f"""# Skin Lesion Classification — Report

**Generated:** {now}

## 1. Dataset & Split
- Dataset: **HAM10000** (7 lớp: {' ,'.join(class_names)})
- Splits: `train.csv`, `val.csv`, `test.csv`
- Image size: 224×224, augment cơ bản (flip/rotate/color jitter)

## 2. Model & Train
- Backbone: **ResNet-18** (pretrained ImageNet, freeze_backbone={'True' if True else 'False'})
- Optimizer: AdamW, scheduler: cosine
- Best checkpoint: `models/best_model.pth`

### Training log (trích)
{hist_md if hist_md else '_log_train.csv không tồn tại_'}

## 3. Test Metrics
- **Accuracy**: {metrics.get('accuracy', 'N/A'):.4f}
- **F1 (weighted)**: {metrics.get('f1_weighted', 'N/A'):.4f}
- **Balanced Accuracy**: {metrics.get('balanced_acc', 'N/A'):.4f}

> Confusion matrix:
![Confusion Matrix](assets/confusion_matrix.png)

## 4. Prediction Demo
Ảnh dự đoán + Grad-CAM minh hoạ (nếu đã chạy `scripts/predict.py`):
- Predicted image:
{ '![Pred Demo](assets/pred_demo.png)' if (assets_dir / 'pred_demo.png').exists() else '_Chưa có_'}
- Grad-CAM overlay:
{ '![Grad-CAM](assets/gradcam_demo.png)' if (assets_dir / 'gradcam_demo.png').exists() else '_Chưa có_'}

## 5. Tệp đính kèm quan trọng
- `models/best_model.pth` — trọng số mô hình tốt nhất
- `models/log_train.csv` — lịch sử train
- `outputs/confusion_matrix.png` — ma trận nhầm lẫn (bản tổng)
- `reports/assets/*` — ảnh phục vụ báo cáo

---
_Generated by export_report.py_
"""

    (report_dir / "report.md").write_text(md, encoding="utf-8")
    print(f"✅ Report saved → {report_dir / 'report.md'}")
    print(f"   Assets in → {assets_dir}")
    print(f"   Metrics: {metrics}")
    

if __name__ == "__main__":
    main()
