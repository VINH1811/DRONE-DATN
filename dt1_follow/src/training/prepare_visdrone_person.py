#!/usr/bin/env python3
"""
Chuyển đổi bộ dữ liệu VisDrone2019-DET sang định dạng YOLO chuyên biệt 2 lớp người:
  - VisDrone category 1 (pedestrian, score != 0) -> YOLO class 0 (pedestrian)
  - VisDrone category 2 (people, score != 0)     -> YOLO class 1 (people)
  - Các lớp xe cộ (3..10, 11) bị bỏ qua.
  - Vùng ignored_regions (category == 0) trên tập train được tô xám trung tính (114, 114, 114)
    để tránh phạt gradient sai ở các đám đông xa không được gán nhãn; ảnh val & test-dev giữ nguyên gốc.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import yaml

VISDRONE_TO_YOLO_PERSON = {
    1: 0,  # pedestrian -> 0
    2: 1,  # people -> 1
}


def parse_visdrone_det_annotation(
    ann_path: Path,
    img_w: int,
    img_h: int,
) -> Tuple[List[str], List[Tuple[int, int, int, int]], Dict[str, int]]:
    """
    Đọc 1 file nhãn VisDrone2019-DET (.txt).
    Trả về:
      - yolo_lines: danh sách dòng 'cls xc yc w h' đã chuẩn hóa [0, 1] cho 2 lớp người
      - ignore_boxes_xyxy: danh sách (x1, y1, x2, y2) vùng ignored_regions (category == 0)
      - stats: bộ đếm số lượng box theo loại
    """
    yolo_lines: List[str] = []
    ignore_boxes: List[Tuple[int, int, int, int]] = []
    stats = {"pedestrian": 0, "people": 0, "ignored_regions": 0, "skipped_other": 0}

    if not ann_path.exists() or img_w <= 0 or img_h <= 0:
        return yolo_lines, ignore_boxes, stats

    with ann_path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 6:
                continue
            x, y, w, h = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
            score = int(parts[4])
            cat = int(parts[5])
            if w <= 0 or h <= 0:
                continue

            x1 = max(0.0, min(float(img_w), x))
            y1 = max(0.0, min(float(img_h), y))
            x2 = max(0.0, min(float(img_w), x + w))
            y2 = max(0.0, min(float(img_h), y + h))
            bw, bh = x2 - x1, y2 - y1
            if bw <= 1.0 or bh <= 1.0:
                continue

            if cat == 0:
                ignore_boxes.append((int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))))
                stats["ignored_regions"] += 1
                continue

            if score == 0:
                stats["skipped_other"] += 1
                continue

            if cat in VISDRONE_TO_YOLO_PERSON:
                cls_id = VISDRONE_TO_YOLO_PERSON[cat]
                xc = (x1 + bw / 2.0) / img_w
                yc = (y1 + bh / 2.0) / img_h
                wn = bw / img_w
                hn = bh / img_h
                yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}\n")
                if cls_id == 0:
                    stats["pedestrian"] += 1
                else:
                    stats["people"] += 1
            else:
                stats["skipped_other"] += 1

    return yolo_lines, ignore_boxes, stats


def mask_ignored_regions(
    image: np.ndarray,
    ignore_boxes: List[Tuple[int, int, int, int]],
    fill_bgr: Tuple[int, int, int] = (114, 114, 114),
) -> np.ndarray:
    """Tô màu trung tính lên vùng ignored_regions để không phạt nhầm thành nền khi train."""
    if not ignore_boxes:
        return image
    out = image.copy()
    for x1, y1, x2, y2 in ignore_boxes:
        out[y1:y2, x1:x2] = fill_bgr
    return out


def convert_split(
    src_split_dir: Path,
    dst_root: Path,
    split_name: str,
    mask_ignored: bool = False,
    fill_bgr: Tuple[int, int, int] = (114, 114, 114),
) -> Dict[str, int]:
    """Chuyển đổi 1 split (train / val / test) từ cấu trúc VisDrone gốc sang YOLO."""
    src_img_dir = src_split_dir / "images"
    src_ann_dir = src_split_dir / "annotations"
    dst_img_dir = dst_root / "images" / split_name
    dst_lbl_dir = dst_root / "labels" / split_name
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    totals = {"images": 0, "pedestrian": 0, "people": 0, "ignored_regions": 0, "skipped_other": 0}
    img_files = sorted(p for p in src_img_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

    for img_path in img_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        ann_path = src_ann_dir / f"{img_path.stem}.txt"
        yolo_lines, ignore_boxes, st = parse_visdrone_det_annotation(ann_path, w, h)

        dst_img_path = dst_img_dir / img_path.name
        if mask_ignored and ignore_boxes:
            masked = mask_ignored_regions(img, ignore_boxes, fill_bgr=fill_bgr)
            cv2.imwrite(str(dst_img_path), masked)
        else:
            shutil.copy2(img_path, dst_img_path)

        (dst_lbl_dir / f"{img_path.stem}.txt").write_text("".join(yolo_lines), encoding="utf-8")
        totals["images"] += 1
        for k in ("pedestrian", "people", "ignored_regions", "skipped_other"):
            totals[k] += st[k]

    return totals


def write_dataset_yaml(dst_root: Path, has_test: bool = True) -> Path:
    data = {
        "path": str(dst_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "pedestrian", 1: "people"},
    }
    if has_test:
        data["test"] = "images/test"
    yaml_path = dst_root / "visdrone_person.yaml"
    yaml_path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return yaml_path


def main():
    parser = argparse.ArgumentParser(description="Chuyển VisDrone2019-DET sang bộ YOLO 2 lớp người")
    parser.add_argument("--raw-root", required=True, help="Thư mục chứa VisDrone2019-DET-{train,val,test-dev}")
    parser.add_argument("--out-root", required=True, help="Thư mục đầu ra định dạng YOLO")
    parser.add_argument("--no-mask-train", action="store_true", help="Tắt tô che vùng ignored_regions ở tập train")
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    splits = [
        ("VisDrone2019-DET-train", "train", not args.no_mask_train),
        ("VisDrone2019-DET-val", "val", False),
        ("VisDrone2019-DET-test-dev", "test", False),
    ]
    has_test = False
    for folder, split_name, do_mask in splits:
        src_dir = raw_root / folder
        if not src_dir.exists():
            print(f"[SKIP] Không tìm thấy {src_dir}")
            continue
        stats = convert_split(src_dir, out_root, split_name, mask_ignored=do_mask)
        if split_name == "test":
            has_test = True
        print(f"[{split_name}] {stats}")

    yp = write_dataset_yaml(out_root, has_test=has_test)
    print(f"Đã tạo file dataset YAML: {yp}")


if __name__ == "__main__":
    main()
