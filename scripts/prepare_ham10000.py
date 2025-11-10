# Chuẩn hóa HAM10000: gom ảnh, tạo metadata.csv (image_path,label)
from __future__ import annotations
from pathlib import Path
import shutil
import pandas as pd

# Map nhãn gốc -> nhãn dùng train (giữ nguyên mã dx theo paper)
DX_KEEP = {"akiec","bcc","bkl","df","mel","nv","vasc"}

def prepare(
    ham_root: str | Path = "data/raw/HAM10000",
    out_root: str | Path = "data/raw",
    copy_images: bool = True,
) -> None:
    # ham_root: chứa HAM10000_metadata.csv và 2 thư mục ảnh part_1, part_2
    ham_root = Path(ham_root)
    meta_csv = ham_root / "HAM10000_metadata.csv"
    part1 = ham_root / "HAM10000_images_part_1"
    part2 = ham_root / "HAM10000_images_part_2"
    assert meta_csv.exists(), f"Missing: {meta_csv}"
    assert part1.exists() and part2.exists(), "Thiếu thư mục ảnh part_1/part_2"

    df = pd.read_csv(meta_csv)  # cột image_id, dx, ...
    df = df[df["dx"].isin(DX_KEEP)].copy()
    df["filename"] = df["image_id"].astype(str) + ".jpg"

    # Quyết định nơi để ảnh đầu ra
    out_img_dir = Path(out_root) / "images"
    out_img_dir.mkdir(parents=True, exist_ok=True)

    # Tạo cột đường dẫn ảnh gốc
    def src_path(fn: str) -> Path:
        p1 = part1 / fn
        return p1 if p1.exists() else (part2 / fn)

    # Sao chép ảnh (hoặc chỉ tham chiếu nếu copy_images=False)
    image_paths = []
    for fn in df["filename"]:
        src = src_path(fn)
        if not src.exists():
            raise FileNotFoundError(f"Không tìm thấy ảnh: {fn}")
        dst = out_img_dir / fn
        if copy_images:
            if not dst.exists():
                shutil.copy2(src, dst)
            image_paths.append(dst.as_posix())
        else:
            image_paths.append(src.as_posix())

    # Ghi metadata.csv chuẩn (image_path,label)
    out_meta = Path(out_root) / "metadata.csv"
    pd.DataFrame({"image_path": image_paths, "label": df["dx"].tolist()}).to_csv(out_meta, index=False)
    print(f"Saved: {out_meta}  (n={len(image_paths)})")
    print(f"Images dir: {out_img_dir} (copy_images={copy_images})")

if __name__ == "__main__":
    # Ví dụ: đặt toàn bộ HAM10000 vào data/raw/HAM10000 rồi chạy thẳng
    prepare(ham_root="data/raw/HAM10000", out_root="data/raw", copy_images=True)
