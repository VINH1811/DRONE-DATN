"""
Giao thức IPC tốc độ cao giữa ROS 2 Control Node (Python 3.12) và AI Worker (Python 3.10 CUDA).
- Frame RGB truyền zero-copy qua /dev/shm với header 24 byte (<QQII) chứa t_capture_ns đơn điệu.
- Kết quả phát hiện/tracking trả về qua UDP JSON bảo toàn nguyên vẹn t_capture_ns để đo độ trễ E2E thật.
"""
from __future__ import annotations

import json
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

HEADER_FMT = "<QQII"  # frame_seq (u64), t_capture_ns (u64), width (u32), height (u32)
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 24 bytes


@dataclass
class ShmFrame:
    seq: int
    t_capture_ns: int
    width: int
    height: int
    rgb: np.ndarray


def write_shm_frame(shm_path: Path, seq: int, width: int, height: int, rgb_bytes: bytes, t_capture_ns: Optional[int] = None) -> int:
    """Ghi nguyên tử khung hình RGB + monotonic timestamp t_capture_ns vào /dev/shm."""
    if t_capture_ns is None:
        t_capture_ns = time.perf_counter_ns()
    header = struct.pack(HEADER_FMT, int(seq), int(t_capture_ns), int(width), int(height))
    tmp_path = Path(f"{shm_path}.tmp")
    with open(tmp_path, "wb") as f:
        f.write(header)
        f.write(rgb_bytes)
    os.replace(tmp_path, shm_path)
    return t_capture_ns


def read_shm_frame(shm_path: Path, last_seq: int = -1) -> Optional[ShmFrame]:
    """Đọc khung hình mới nhất từ /dev/shm nếu seq > last_seq."""
    if not shm_path.exists():
        return None
    try:
        raw = shm_path.read_bytes()
    except OSError:
        return None
    if len(raw) < HEADER_SIZE:
        return None
    seq, t_capture_ns, width, height = struct.unpack(HEADER_FMT, raw[:HEADER_SIZE])
    if seq == last_seq or len(raw) != HEADER_SIZE + width * height * 3:
        return None
    rgb = np.frombuffer(raw, dtype=np.uint8, offset=HEADER_SIZE).reshape((height, width, 3))
    return ShmFrame(seq=seq, t_capture_ns=t_capture_ns, width=width, height=height, rgb=rgb)


def write_shm_state(state_path: Path, state: Dict[str, Any]) -> None:
    """Ghi nguyên tử trạng thái bay sang JSON cho HUD của Worker."""
    tmp_path = Path(f"{state_path}.tmp")
    try:
        tmp_path.write_text(json.dumps(state), encoding="utf-8")
        os.replace(tmp_path, state_path)
    except OSError:
        pass


def read_shm_state(state_path: Path) -> Dict[str, Any]:
    if not state_path.exists():
        return {}
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def compute_e2e_latency_ms(t_capture_ns: int, t_now_ns: Optional[int] = None) -> float:
    """Tính độ trễ vòng kín E2E (ms) dùng cùng đồng hồ perf_counter_ns; luôn >= 0."""
    if t_now_ns is None:
        t_now_ns = time.perf_counter_ns()
    return max(0.0, (int(t_now_ns) - int(t_capture_ns)) / 1_000_000.0)
