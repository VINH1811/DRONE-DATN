#!/usr/bin/env python3
"""
Bộ chạy ByteTrack và chấm điểm MOT chuẩn trên 7 chuỗi video VisDrone2019-MOT-val.
Sửa triệt để 2 lỗi của bộ chấm điểm NCKH cũ (vt05_evaluate_tracking.py):
  1. Chỉ lấy GT có category == 1 (pedestrian) VÀ score == 1 (bỏ qua nhãn có score == 0).
  2. Loại bỏ các dự đoán chưa khớp GT nhưng nằm trong vùng ignore (category == 0 ignored_regions,
     category == 2 people/đám đông/người đi xe, hoặc category == 1 với score == 0) khi IoA >= 0.5,
     đúng quy ước VisDrone MOT devkit để không bị phạt oan thành False Positive.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)

import motmetrics as mm

ROOT = Path(__file__).resolve().parents[2]


def box_ioa(pred_xywh: Sequence[float], ignore_xywh: Sequence[float]) -> float:
    """Intersection-over-Area của box dự đoán đối với vùng ignore: Area(pred ∩ ign) / Area(pred)."""
    px, py, pw, ph = pred_xywh
    ix, iy, iw, ih = ignore_xywh
    if pw <= 0 or ph <= 0 or iw <= 0 or ih <= 0:
        return 0.0
    x1 = max(px, ix)
    y1 = max(py, iy)
    x2 = min(px + pw, ix + iw)
    y2 = min(py + ph, iy + ih)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return inter / (pw * ph)


def load_visdrone_mot_gt(path: Path) -> Tuple[Dict[int, List[Tuple[int, List[float]]]], Dict[int, List[List[float]]]]:
    """
    Trả về (gt_frames, ignore_frames):
      - gt_frames[f]: danh sách (track_id, [x, y, w, h]) cho category == 1 và score == 1
      - ignore_frames[f]: danh sách [x, y, w, h] cho vùng ignore (cat 0, cat 2, hoặc cat 1 score 0)
    """
    gt_frames: Dict[int, List[Tuple[int, List[float]]]] = {}
    ignore_frames: Dict[int, List[List[float]]] = {}
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            parts = raw.strip().split(",")
            if len(parts) < 10:
                continue
            frame = int(parts[0])
            tid = int(parts[1])
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            score = int(parts[6])
            cat = int(parts[7])
            if w <= 0 or h <= 0:
                continue
            if cat == 1 and score == 1:
                gt_frames.setdefault(frame, []).append((tid, [x, y, w, h]))
            elif cat in (0, 2) or (cat == 1 and score == 0):
                ignore_frames.setdefault(frame, []).append([x, y, w, h])
    return gt_frames, ignore_frames


def load_mot_predictions(path: Path) -> Dict[int, List[Tuple[int, List[float]]]]:
    frames: Dict[int, List[Tuple[int, List[float]]]] = {}
    if not path.exists():
        return frames
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 6:
                continue
            frame = int(parts[0])
            tid = int(parts[1])
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            frames.setdefault(frame, []).append((tid, [x, y, w, h]))
    return frames


def filter_predictions_in_ignore(
    gt_boxes: List[List[float]],
    pred_items: List[Tuple[int, List[float]]],
    ignore_boxes: List[List[float]],
    max_iou_dist: float = 0.5,
    ignore_ioa_thresh: float = 0.5,
) -> List[Tuple[int, List[float]]]:
    """
    Loại các dự đoán không khớp với bất kỳ GT pedestrian nào nhưng nằm trong vùng ignore (IoA >= 0.5).
    """
    if not pred_items or not ignore_boxes:
        return pred_items

    matched_pred_indices = set()
    if gt_boxes:
        dist = mm.distances.iou_matrix(np.asarray(gt_boxes, dtype=float), np.asarray([p[1] for p in pred_items], dtype=float), max_iou=max_iou_dist)
        for j in range(len(pred_items)):
            if np.any(~np.isnan(dist[:, j])):
                matched_pred_indices.add(j)

    kept = []
    for j, item in enumerate(pred_items):
        if j in matched_pred_indices:
            kept.append(item)
            continue
        pbox = item[1]
        in_ign = any(box_ioa(pbox, ibox) >= ignore_ioa_thresh for ibox in ignore_boxes)
        if not in_ign:
            kept.append(item)
    return kept


def evaluate_mot_folder(gt_dir: Path, pred_dir: Path, use_ignore_filter: bool = True) -> List[Dict]:
    seq_names = sorted(p.stem for p in gt_dir.glob("*.txt"))
    accs = []
    for seq in seq_names:
        gt_frames, ign_frames = load_visdrone_mot_gt(gt_dir / f"{seq}.txt")
        pred_frames = load_mot_predictions(pred_dir / f"{seq}.txt")
        acc = mm.MOTAccumulator(auto_id=True)
        for frame in sorted(set(gt_frames.keys()) | set(pred_frames.keys())):
            gt_items = gt_frames.get(frame, [])
            pred_items = pred_frames.get(frame, [])
            gt_ids = [it[0] for it in gt_items]
            gt_boxes = [it[1] for it in gt_items]

            if use_ignore_filter:
                pred_items = filter_predictions_in_ignore(gt_boxes, pred_items, ign_frames.get(frame, []))

            pred_ids = [it[0] for it in pred_items]
            pred_boxes = [it[1] for it in pred_items]
            if gt_boxes and pred_boxes:
                dist = mm.distances.iou_matrix(np.asarray(gt_boxes, dtype=float), np.asarray(pred_boxes, dtype=float), max_iou=0.5)
            else:
                dist = np.empty((len(gt_boxes), len(pred_boxes)))
            acc.update(gt_ids, pred_ids, dist)
        accs.append(acc)

    mh = mm.metrics.create()
    metrics = ["idf1", "idp", "idr", "num_switches", "mota", "precision", "recall", "num_objects", "num_predictions"]
    summary = mh.compute_many(accs, names=seq_names, metrics=metrics, generate_overall=True)

    rows = []
    for name in summary.index:
        rows.append(
            {
                "sequence": name,
                "idf1": round(float(summary.loc[name, "idf1"]), 5),
                "idp": round(float(summary.loc[name, "idp"]), 5),
                "idr": round(float(summary.loc[name, "idr"]), 5),
                "id_switches": int(summary.loc[name, "num_switches"]),
                "mota": round(float(summary.loc[name, "mota"]), 5),
                "precision": round(float(summary.loc[name, "precision"]), 5),
                "recall": round(float(summary.loc[name, "recall"]), 5),
                "num_objects": int(summary.loc[name, "num_objects"]),
                "num_predictions": int(summary.loc[name, "num_predictions"]),
            }
        )
    return rows


def run_bytetrack_on_mot(weights: Path, tracker_cfg: Path, seq_root: Path, out_dir: Path, class_id: int, imgsz: int, conf: float, half: bool) -> None:
    import torch
    from ultralytics import YOLO

    out_dir.mkdir(parents=True, exist_ok=True)
    device = 0 if torch.cuda.is_available() else "cpu"
    use_half = bool(half and torch.cuda.is_available())
    model = YOLO(str(weights))

    for seq_dir in sorted(p for p in seq_root.iterdir() if p.is_dir()):
        results = model.track(
            source=str(seq_dir),
            tracker=str(tracker_cfg),
            classes=[class_id],
            imgsz=imgsz,
            conf=conf,
            iou=0.7,
            half=use_half,
            device=device,
            persist=True,
            stream=True,
            verbose=False,
        )
        rows = []
        for frame_id, res in enumerate(results, start=1):
            if res.boxes is None or res.boxes.id is None:
                continue
            boxes = res.boxes.xyxy.cpu().numpy()
            ids = res.boxes.id.int().cpu().tolist()
            confs = res.boxes.conf.cpu().tolist()
            for (x1, y1, x2, y2), tid, sc in zip(boxes, ids, confs):
                rows.append([frame_id, int(tid), float(x1), float(y1), float(x2 - x1), float(y2 - y1), float(sc), -1, -1, -1])
        with (out_dir / f"{seq_dir.name}.txt").open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Chấm điểm MOT chuẩn VisDrone2019-MOT-val (có lọc vùng ignore)")
    parser.add_argument("--gt-dir", default="data/visdrone/VisDrone2019-MOT-val/annotations")
    parser.add_argument("--pred-dir", default="predictions/VT05-bytetrack-20261007")
    parser.add_argument("--weights", default=None, help="Nếu cung cấp, tự chạy lại ByteTrack trước khi chấm")
    parser.add_argument("--tracker-cfg", default="configs/bytetrack.yaml")
    parser.add_argument("--class-id", type=int, default=0)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--out-csv", default="outputs/eval_mot/mot_val_fair.csv")
    args = parser.parse_args()

    gt_dir = Path(args.gt_dir)
    if not gt_dir.is_absolute():
        gt_dir = ROOT / gt_dir
    pred_dir = Path(args.pred_dir)
    if not pred_dir.is_absolute():
        pred_dir = ROOT / pred_dir

    if args.weights:
        w = Path(args.weights)
        if not w.is_absolute():
            w = ROOT / w
        tcfg = Path(args.tracker_cfg)
        if not tcfg.is_absolute():
            tcfg = ROOT / tcfg
        seq_root = gt_dir.parent / "sequences"
        run_bytetrack_on_mot(w, tcfg, seq_root, pred_dir, args.class_id, args.imgsz, args.conf, args.half)

    rows = evaluate_mot_folder(gt_dir, pred_dir, use_ignore_filter=True)
    out_csv = Path(args.out_csv)
    if not out_csv.is_absolute():
        out_csv = ROOT / out_csv
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        print(f"{r['sequence']:22s} | IDF1={r['idf1']:.4f} | MOTA={r['mota']:+.4f} | IDSW={r['id_switches']:3d} | GT={r['num_objects']:5d} | Pred={r['num_predictions']:5d}")
    print(f"Đã lưu kết quả MOT chuẩn tại: {out_csv}")


if __name__ == "__main__":
    main()
