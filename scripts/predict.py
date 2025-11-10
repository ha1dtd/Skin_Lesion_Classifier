# scripts/predict.py
from __future__ import annotations
from pathlib import Path
import argparse
import sys
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as T
import pandas as pd

# Thêm project root vào sys.path để import "src.*"
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import ModelConfig, build_model_bundle
from src.dataset import build_transforms


# Tạo model phục vụ inference
def create_model(
    arch: str,
    num_classes: int,
    pretrained: bool = False,
    freeze_backbone: bool = False,
    dropout: float = 0.0,
) -> nn.Module:
    cfg = ModelConfig(
        arch=arch,
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
        dropout=dropout,
        opt_name="adamw",
        lr=1e-3,
        weight_decay=1e-4,
        scheduler="cosine",  # tránh NoneType.lower()
        epochs=1,
        label_smoothing=0.0,
    )
    model, _, _, _ = build_model_bundle(cfg)
    return model


# Tìm lớp Conv2d cuối cùng để Grad-CAM
def find_last_conv(module: nn.Module) -> nn.Module:
    last = None
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            last = m
    if last is None:
        raise RuntimeError("No Conv2d layer found for Grad-CAM.")
    return last


# Grad-CAM đơn giản (hook feature & gradient)
class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model.eval()
        self.target = target_layer
        self.fmap = None
        self.grad = None
        self.h1 = self.target.register_forward_hook(self._save_fmap)
        self.h2 = self.target.register_full_backward_hook(self._save_grad)

    def _save_fmap(self, m, i, o):
        self.fmap = o.detach()

    def _save_grad(self, m, gin, gout):
        self.grad = gout[0].detach()

    def remove(self):
        self.h1.remove()
        self.h2.remove()

    @torch.no_grad()
    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        x = x - x.min()
        x = x / (x.max() + 1e-8)
        return x

    def __call__(self, upsample_hw: tuple[int, int]) -> np.ndarray:
        assert self.fmap is not None and self.grad is not None, "Call backward() first."
        B, C, H, W = self.fmap.shape
        grad = torch.mean(self.grad, dim=(2, 3), keepdim=True)  # (B,C,1,1)
        cam = (grad * self.fmap).sum(dim=1, keepdim=True)       # (B,1,H,W)
        cam = torch.relu(cam)
        cam = T.functional.resize(cam, upsample_hw, antialias=True)
        cam = self._normalize(cam)
        return cam.squeeze(0).squeeze(0).cpu().numpy()


def load_class_names(train_csv: str) -> list[str]:
    df = pd.read_csv(train_csv)
    cls = sorted(df["label"].astype(str).unique().tolist())
    return cls


def overlay_heatmap(img: Image.Image, heat: np.ndarray, alpha: float = 0.45) -> Image.Image:
    import matplotlib.cm as cm
    heat_rgb = (cm.jet(heat)[..., :3] * 255).astype(np.uint8)
    heat_img = Image.fromarray(heat_rgb).resize(img.size, Image.BILINEAR)
    return Image.blend(img.convert("RGB"), heat_img, alpha)


def main():
    ap = argparse.ArgumentParser(description="Predict single image + Grad-CAM")
    ap.add_argument("--img", type=str, required=True, help="Đường dẫn ảnh cần dự đoán")
    ap.add_argument("--model", type=str, default="models/best_model.pth", help="Checkpoint .pth")
    ap.add_argument("--train_csv", type=str, default="data/splits/train.csv", help="CSV để suy ra class names")
    ap.add_argument("--arch", type=str, default="resnet18", choices=["resnet18", "efficientnet_b0"])
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--out", type=str, default="outputs/pred_demo.png", help="Lưu ảnh input (ghi nhãn)")
    ap.add_argument("--gradcam", type=str, default="outputs/gradcam_demo.png", help="Lưu overlay Grad-CAM")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = load_class_names(args.train_csv)

    # Khởi tạo model & nạp weight
    model = create_model(
        arch=args.arch,
        num_classes=len(class_names),
        pretrained=False,
        freeze_backbone=False,
        dropout=0.0,
    )
    ckpt = torch.load(args.model, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    # Transform eval giống khi train
    tf = build_transforms(args.img_size, is_train=False)

    # Đọc ảnh
    pil = Image.open(args.img).convert("RGB")
    x = tf(pil).unsqueeze(0).to(device)

    # Dự đoán
    model.zero_grad(set_to_none=True)
    logits = model(x)
    probs = torch.softmax(logits, dim=1).squeeze(0)
    pred_idx = int(torch.argmax(probs).item())
    pred_name = class_names[pred_idx]
    pred_prob = float(probs[pred_idx].item())

    # Lưu ảnh gốc có nhãn
    draw = pil.copy()
    try:
        from PIL import ImageDraw
        d = ImageDraw.Draw(draw)
        text = f"{pred_name} ({pred_prob:.2%})"
        d.rectangle([(0, 0), (draw.width, 28)], fill=(0, 0, 0))
        d.text((6, 4), text, fill=(255, 255, 255))
    except Exception:
        pass
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    draw.save(args.out)
    print(f"Saved prediction image → {args.out} | {pred_name} ({pred_prob:.2%})")

    # === Grad-CAM === (đăng ký hook rồi forward lại)
    target_layer = find_last_conv(model)
    cam = GradCAM(model, target_layer)

    model.zero_grad(set_to_none=True)
    logits_cam = model(x)          # forward SAU khi gắn hook
    score = logits_cam[0, pred_idx]
    score.backward()               # kích hoạt backward hook

    heat = cam(upsample_hw=(pil.height, pil.width))
    cam.remove()

    overlay = overlay_heatmap(pil, heat, alpha=0.45)
    Path(args.gradcam).parent.mkdir(parents=True, exist_ok=True)
    overlay.save(args.gradcam)
    print(f"Saved Grad-CAM overlay → {args.gradcam}")


if __name__ == "__main__":
    main()
