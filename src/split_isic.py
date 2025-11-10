# src/split_isic.py
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

def split_metadata(meta_csv="data/raw/metadata.csv", out_dir="data/splits", test_size=0.15, val_size=0.15):
    """Chia dữ liệu thành train/val/test và lưu ra CSV."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(meta_csv)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

    # tách test
    train_val, test = train_test_split(df, test_size=test_size, random_state=42, stratify=df["label"])
    # tách val
    train, val = train_test_split(train_val, test_size=val_size / (1 - test_size), random_state=42, stratify=train_val["label"])

    train.to_csv(out_dir / "train.csv", index=False)
    val.to_csv(out_dir / "val.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)

    print(f"✅ Train: {len(train)}  Val: {len(val)}  Test: {len(test)}")
    print(f"Saved in: {out_dir}/")

if __name__ == "__main__":
    split_metadata()
