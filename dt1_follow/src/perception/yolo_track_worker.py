#!/usr/bin/env python3
"""
AI Perception Worker (chạy trên conda env `dt1` - Python 3.10 + PyTorch CUDA + Ultralytics):
- Đọc khung hình RGB 1280x960 kèm t_capture_ns từ /dev/shm (header 24 byte)
- Chạy YOLO11s (hỗ trợ cả COCO pretrained & VisDrone fine-tune, FP16) + ByteTrack
- Gửi bbox (cx, cy, x1, y1, x2, y2, bw, bh) + echo t_capture_ns qua UDP về Node ROS 2
- Thiết kế sẵn interface TargetSelector để gắn OSNet ReID ở Bước 4
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ipc.shm_ring import read_shm_frame, read_shm_state


class SimpleTrackSelector:
    """Bộ chọn mục tiêu mặc định (giữ Track ID ổn định; sẽ nâng cấp lên OSNetReIDLocker ở Bước 4)."""

    def __init__(self):
        self.target_tid: Optional[int] = None

    def select(self, candidates: List[Dict], bgr_frame: np.ndarray) -> Optional[Dict]:
        if not candidates:
            return None
        if self.target_tid is not None:
            for c in candidates:
                if c["track_id"] == self.target_tid:
                    return c
        chosen = max(candidates, key=lambda d: d["conf"])
        self.target_tid = chosen["track_id"]
        return chosen


def main():
    parser = argparse.ArgumentParser(description="DT1 YOLO11s + ByteTrack Worker (CUDA FP16)")
    parser.add_argument("--config", default="configs/follow_closedloop.yaml")
    parser.add_argument("--weights", default=None, help="Ghi đè đường dẫn trọng số YOLO (.pt)")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--duration", type=float, default=90.0)
    parser.add_argument("--video-out", default="outputs/closedloop_yolo_demo.mp4")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    ipc_cfg = cfg["ipc"]
    perc_cfg = cfg["perception"]

    shm_frame_path = Path(ipc_cfg["shm_frame_path"])
    shm_state_path = Path(ipc_cfg["shm_state_path"])
    udp_addr = (ipc_cfg["udp_host"], int(ipc_cfg["udp_port"]))

    weights_path = Path(args.weights or perc_cfg["weights"])
    if not weights_path.is_absolute():
        weights_path = ROOT / weights_path
    tracker_cfg = Path(perc_cfg["tracker_cfg"])
    if not tracker_cfg.is_absolute():
        tracker_cfg = ROOT / tracker_cfg

    target_classes = [int(c) for c in perc_cfg["target_class_ids"]]
    imgsz = int(args.imgsz or perc_cfg["imgsz"])
    use_half = bool(perc_cfg.get("half", True)) and torch.cuda.is_available()
    conf_thres = float(perc_cfg["conf_thres"])
    iou_thres = float(perc_cfg["iou_thres"])
    device = 0 if torch.cuda.is_available() else "cpu"

    video_path = Path(args.video_out)
    if not video_path.is_absolute():
        video_path = ROOT / video_path
    video_path.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights_path))
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(3):
        model.predict(
            source=dummy,
            imgsz=imgsz,
            conf=conf_thres,
            classes=target_classes,
            half=use_half,
            device=device,
            verbose=False,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    selector = SimpleTrackSelector()
    writer = None
    last_seq = -1
    latencies_ms: List[float] = []
    processed = 0
    detected_frames = 0

    print(
        f"[YOLO-Worker] Sẵn sàng (CUDA={torch.cuda.is_available()}, FP16={use_half}, imgsz={imgsz}, "
        f"weights={weights_path.name}). Chờ frame tại {shm_frame_path}..."
    )
    t_start = time.perf_counter()

    while time.perf_counter() - t_start < args.duration:
        state_info = read_shm_state(shm_state_path)
        if state_info.get("stop", False):
            break

        frame = read_shm_frame(shm_frame_path, last_seq=last_seq)
        if frame is None:
            time.sleep(0.004)
            continue
        last_seq = frame.seq
        bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = model.track(
            source=bgr,
            tracker=str(tracker_cfg),
            classes=target_classes,
            imgsz=imgsz,
            conf=conf_thres,
            iou=iou_thres,
            half=use_half,
            device=device,
            persist=True,
            verbose=False,
        )[0]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(infer_ms)
        processed += 1

        candidates: List[Dict] = []
        if res.boxes is not None and len(res.boxes) > 0:
            boxes_xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().tolist()
            ids = res.boxes.id.int().cpu().tolist() if res.boxes.id is not None else list(range(1, len(confs) + 1))
            for box, tid, c in zip(boxes_xyxy, ids, confs):
                x1, y1, x2, y2 = [float(v) for v in box]
                candidates.append({"track_id": int(tid), "bbox": [x1, y1, x2, y2], "conf": float(c)})

        chosen = selector.select(candidates, bgr)

        payload = {
            "seq": int(frame.seq),
            "t_capture_ns": int(frame.t_capture_ns),
            "t_infer_done_ns": time.perf_counter_ns(),
            "width": int(frame.width),
            "height": int(frame.height),
            "infer_ms": round(infer_ms, 2),
            "detected": chosen is not None,
        }
        if chosen is not None:
            detected_frames += 1
            x1, y1, x2, y2 = chosen["bbox"]
            payload.update(
                {
                    "track_id": chosen["track_id"],
                    "conf": round(chosen["conf"], 4),
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2),
                    "cx": round((x1 + x2) / 2.0, 2),
                    "cy": round((y1 + y2) / 2.0, 2),
                    "bw": round(x2 - x1, 2),
                    "bh": round(y2 - y1, 2),
                }
            )
        sock.sendto(json.dumps(payload).encode("utf-8"), udp_addr)

        # Vẽ HUD trực quan lên ảnh thật từ camera 35°
        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_path), fourcc, 15.0, (frame.width, frame.height))

        vis = bgr.copy()
        cx0, cy0 = frame.width // 2, frame.height // 2
        cv2.drawMarker(vis, (cx0, cy0), (210, 210, 210), cv2.MARKER_CROSS, 30, 2)

        st = state_info.get("state", "INIT")
        alt = state_info.get("alt_m", 0.0)
        hdg = state_info.get("hdg_deg", 0.0)
        vx_c = state_info.get("vx_cmd", 0.0)
        yr_c = state_info.get("yaw_rate_cmd", 0.0)
        d_est = state_info.get("d_est_m", 0.0)
        d_true = state_info.get("d_true_m", -1.0)
        e2e_ms = state_info.get("e2e_ms", 0.0)
        hb_hz = state_info.get("hb_hz", 20.0)

        cv2.rectangle(vis, (14, 12), (960, 114), (20, 20, 20), -1)
        cv2.putText(
            vis,
            f"DT1 3D FOLLOW (Cam 35deg) | State: {st} | HB: {hb_hz:.1f}Hz | E2E: {e2e_ms:.1f}ms",
            (26, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            vis,
            f"Alt: {alt:.2f}m | Dist est/true: {d_est:.2f}/{d_true:.2f}m | Vx: {vx_c:+.2f}m/s Yaw: {yr_c:+.2f}rad/s | YOLO: {infer_ms:.1f}ms",
            (26, 86),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (0, 255, 130),
            2,
        )

        if chosen is not None:
            x1, y1, x2, y2 = [int(v) for v in chosen["bbox"]]
            tx, ty = (x1 + x2) // 2, y2
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.circle(vis, (tx, ty), 5, (0, 255, 255), -1)
            cv2.line(vis, (cx0, cy0), (tx, (y1 + y2) // 2), (0, 165, 255), 2)
            cv2.putText(
                vis,
                f"ID #{chosen['track_id']} conf={chosen['conf']:.2f} ({x2-x1}x{y2-y1}px)",
                (x1, max(30, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (0, 0, 255),
                2,
            )

        writer.write(vis)

    if writer is not None:
        writer.release()

    summary = {
        "weights": str(weights_path),
        "imgsz": imgsz,
        "half_fp16": use_half,
        "processed_frames": processed,
        "detected_frames": detected_frames,
        "detection_rate": round(detected_frames / processed, 4) if processed else 0.0,
        "yolo_infer_p50_ms": round(float(np.percentile(latencies_ms, 50)), 2) if latencies_ms else 0.0,
        "yolo_infer_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0,
        "video_path": str(video_path),
    }
    out_json = ROOT / "outputs/closedloop_yolo_worker_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[YOLO-Worker] Hoàn tất:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
