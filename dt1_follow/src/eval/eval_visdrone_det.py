#!/usr/bin/env python3
"""
Bộ đánh giá Detector chuẩn trên VisDrone2019-DET (val hoặc test-dev):
- Chấm COCO AP, AP50, AP75, AP_small cho lớp pedestrian (giữ ignore=1 cho category 0 & 2 đúng chuẩn VisDrone)
- Đo tốc độ suy luận p50/p95 (ms) sau warm-up GPU
- Hỗ trợ so sánh cặp theo từng ảnh (Paired Bootstrap CI 95%) giữa mô hình mới và baseline pretrained
- Tự động xuất bảng kết quả chuẩn 17 cột (không ghi cứng số liệu)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import subprocess
import time
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit_short() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def build_person_coco_gt(dataset_dir: Path) -> Dict:
    """Tạo COCO GT in-memory: pedestrian (cat=1, score=1) là GT chính; ignored_regions (0) & people (2) là ignore=1."""
    img_dir = dataset_dir / "images"
    ann_dir = dataset_dir / "annotations"
    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "person"}],
    }
    ann_id = 1
    for img_id, img_path in enumerate(sorted(img_dir.glob("*")), start=1):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        coco["images"].append({"id": img_id, "file_name": img_path.name, "width": w, "height": h})

        ann_path = ann_dir / f"{img_path.stem}.txt"
        if not ann_path.exists():
            continue
        with ann_path.open("r", encoding="utf-8") as f:
            for raw in f:
                parts = raw.strip().split(",")
                if len(parts) < 8:
                    continue
                x, y, bw, bh = map(float, parts[:4])
                score, cat = int(parts[4]), int(parts[5])
                if bw <= 0 or bh <= 0:
                    continue
                if cat == 1 and score == 1:
                    coco["annotations"].append(
                        {"id": ann_id, "image_id": img_id, "category_id": 1, "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": 0, "ignore": 0}
                    )
                    ann_id += 1
                elif cat in (0, 2) or (cat == 1 and score == 0):
                    coco["annotations"].append(
                        {"id": ann_id, "image_id": img_id, "category_id": 1, "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": 1, "ignore": 1}
                    )
                    ann_id += 1
    return coco


def run_coco_eval(gt_json_path: Path, dets: List[Dict]) -> Tuple[Dict[str, float], np.ndarray]:
    with redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(gt_json_path))
        coco_dt = coco_gt.loadRes(dets) if dets else coco_gt.loadRes([])
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.catIds = [1]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    overall = {
        "AP": float(ev.stats[0]),
        "AP50": float(ev.stats[1]),
        "AP75": float(ev.stats[2]),
        "AP_small": float(ev.stats[3]),
    }

    # Tính AP50 từng ảnh cho paired bootstrap
    per_img_ap50 = []
    img_ids = coco_gt.getImgIds()
    for img_id in img_ids:
        with redirect_stdout(io.StringIO()):
            e_i = COCOeval(coco_gt, coco_dt, "bbox")
            e_i.params.catIds = [1]
            e_i.params.imgIds = [img_id]
            e_i.evaluate()
            e_i.accumulate()
            e_i.summarize()
        val = float(e_i.stats[1])
        per_img_ap50.append(max(0.0, val) if not np.isnan(val) else 0.0)
    return overall, np.asarray(per_img_ap50, dtype=float)


def paired_bootstrap_ci(new_scores: np.ndarray, base_scores: np.ndarray, n_boot: int = 5000, seed: int = 42) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    diff = new_scores - base_scores
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    parser = argparse.ArgumentParser(description="Đánh giá Detector chuẩn trên VisDrone2019-DET")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--dataset-dir", default="data/visdrone/VisDrone2019-DET-val")
    parser.add_argument("--split", default="val")
    parser.add_argument("--class-id", type=int, default=0, help="Lớp pedestrian/person của model (mặc định 0)")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--baseline-per-image-npy", default=None, help="File .npy AP50 từng ảnh của baseline để tính paired CI95")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.is_absolute():
        weights_path = ROOT / weights_path
    dataset_dir = Path(args.dataset_dir)
    if not dataset_dir.is_absolute():
        dataset_dir = ROOT / dataset_dir

    out_dir = ROOT / "outputs/eval_det"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or f"det-{weights_path.stem}-{args.split}-{args.imgsz}"

    gt_dict = build_person_coco_gt(dataset_dir)
    gt_json = out_dir / f"gt_{args.split}_person.json"
    gt_json.write_text(json.dumps(gt_dict), encoding="utf-8")

    device = 0 if torch.cuda.is_available() else "cpu"
    use_half = bool(args.half and torch.cuda.is_available())
    model = YOLO(str(weights_path))

    # Warm-up
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(3):
        model.predict(source=dummy, imgsz=args.imgsz, conf=args.conf, classes=[args.class_id], half=use_half, device=device, verbose=False)

    dets = []
    latencies = []
    img_dir = dataset_dir / "images"
    for img_info in gt_dict["images"]:
        img = cv2.imread(str(img_dir / img_info["file_name"]))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = model.predict(source=img, imgsz=args.imgsz, conf=args.conf, classes=[args.class_id], half=use_half, device=device, verbose=False)[0]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if res.boxes is not None and len(res.boxes) > 0:
            for xyxy, sc in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().tolist()):
                x1, y1, x2, y2 = [float(v) for v in xyxy]
                dets.append({"image_id": img_info["id"], "category_id": 1, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(sc)})

    overall, per_img_ap50 = run_coco_eval(gt_json, dets)
    npy_path = out_dir / f"{run_id}_per_image_ap50.npy"
    np.save(npy_path, per_img_ap50)

    p50_ms = float(np.percentile(latencies, 50))
    p95_ms = float(np.percentile(latencies, 95))
    hw = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    sha = sha256_file(weights_path)
    commit = git_commit_short()
    prec = "FP16" if use_half else "FP32"

    rows = []
    for k, v in {**overall, "latency_p50_ms": p50_ms, "latency_p95_ms": p95_ms}.items():
        rows.append(
            {
                "run_id": run_id,
                "date": str(date.today()),
                "commit": commit,
                "task_id": "DATN-DET",
                "dataset": "VisDrone2019-DET",
                "split": args.split,
                "model": weights_path.stem,
                "checkpoint_sha256": sha,
                "precision": prec,
                "metric": k,
                "value": round(v, 5),
                "ci95_low": "",
                "ci95_high": "",
                "n": len(gt_dict["images"]),
                "chance_level": "",
                "hardware": hw,
                "notes": f"imgsz={args.imgsz}, person-only",
            }
        )

    if args.baseline_per_image_npy:
        base_arr = np.load(args.baseline_per_image_npy)
        mean_d, lo, hi = paired_bootstrap_ci(per_img_ap50, base_arr)
        rows.append(
            {
                "run_id": run_id,
                "date": str(date.today()),
                "commit": commit,
                "task_id": "DATN-DET",
                "dataset": "VisDrone2019-DET",
                "split": args.split,
                "model": weights_path.stem,
                "checkpoint_sha256": sha,
                "precision": prec,
                "metric": "paired_delta_AP50",
                "value": round(mean_d, 5),
                "ci95_low": round(lo, 5),
                "ci95_high": round(hi, 5),
                "n": len(per_img_ap50),
                "chance_level": 0.0,
                "hardware": hw,
                "notes": f"vs {Path(args.baseline_per_image_npy).name}",
            }
        )

    csv_path = out_dir / f"{run_id}_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"[DONE] {run_id}: AP={overall['AP']:.4f}, AP50={overall['AP50']:.4f}, AP_small={overall['AP_small']:.4f}, p50={p50_ms:.1f}ms, p95={p95_ms:.1f}ms")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
