import json
import os
import re
from pathlib import Path

IMAGE_DIR = Path("images")
OUTPUT_FILE = Path("dataset.json")

POSITION_MAP = {
    "CT": "中央",
    "LL": "左下",
    "LR": "右下",
    "UL": "左上",
    "UR": "右上",
}

def parse_filename(stem: str) -> dict | None:
    parts = stem.split("_")
    if len(parts) != 6:
        return None
    cell_line, id_, time_, passage, position, magnification = parts
    return {
        "cell_line": cell_line,
        "id": id_,
        "time": time_,
        "passage": passage,
        "position": position,
        "magnification": magnification,
    }

def build_target(features: dict) -> str:
    pos_cn = POSITION_MAP.get(features["position"], features["position"])
    mag = features["magnification"].replace("x", "倍")
    return (
        f"细胞系: {features['cell_line']}, "
        f"编号: {features['id']}, "
        f"时间: {features['time']}, "
        f"代次: {features['passage']}, "
        f"位置: {pos_cn}, "
        f"放大倍率: {mag}"
    )

def main():
    records = []
    for fname in sorted(os.listdir(IMAGE_DIR)):
        if not fname.lower().endswith((".tif", ".tiff", ".png", ".jpg", ".jpeg")):
            continue
        stem = Path(fname).stem
        features = parse_filename(stem)
        if features is None:
            print(f"SKIP: {fname} (unexpected filename format)")
            continue
        target = build_target(features)
        records.append({
            "image": str(IMAGE_DIR / fname),
            "target": target,
            "features": features,
        })
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(records)} records to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
