# ĐT1 — Drone Tự Động Bám Theo Người Trên Nền Tảng PX4

Mã nguồn, tài nguyên mô phỏng Gazebo 3D, pipeline huấn luyện `YOLO11s` trên VisDrone và bộ đánh giá cho **Đề tài con 1 (ĐT1)**: điều khiển drone tự động bám theo mục tiêu người trên nền tảng **PX4 SITL + Gazebo Harmonic + ROS 2 Jazzy**.

## 1. Cấu trúc thư mục

```text
dt1_follow/
├── configs/
│   ├── follow_closedloop.yaml       # Cấu hình trung tâm (camera 35°, bay 4.0 m, PID, FSM, IPC)
│   ├── bytetrack.yaml               # Cấu hình ByteTrack chuẩn
│   └── visdrone_person_train.yaml   # Siêu tham số huấn luyện YOLO11s 2 lớp người
├── docs/
│   ├── HUONG_DAN_CAI_DAT_VA_CHAY.md # Hướng dẫn cài đặt từ máy trắng & chạy mô phỏng
│   └── HUONG_DAN_CHAY_PX4_GAZEBO.md # Sổ tay vận hành & debug PX4 + Gazebo trên WSL2
├── notebooks/
│   └── train_yolo11s_visdrone_person.ipynb  # Notebook đa năng Colab / Kaggle (imgsz=1280)
├── sim/
│   ├── models/x500_follow_cam/      # Drone x500 gắn camera chúc xuống 35°
│   └── worlds/dt1_follow_arena.sdf  # Sân lưới + actor z=1.0 m + mái che 3D thật
├── src/
│   ├── ipc/shm_ring.py              # Truyền frame /dev/shm 24B header có t_capture_ns đo E2E
│   ├── control/                     # geometry.py (chiếu 3D bù IMU), pid.py, state_machine.py, px4_offboard_node.py
│   ├── perception/                  # yolo_track_worker.py (CUDA FP16 + ByteTrack + HUD)
│   ├── training/                    # prepare_visdrone_person.py, train_visdrone_person.py
│   └── eval/                        # eval_visdrone_det.py (COCO AP + Paired CI95), eval_visdrone_mot.py
├── scripts/
│   └── run_closedloop.sh            # Chạy trọn bộ 1 lệnh (--mode gt | --mode yolo | --gui | --weights)
├── tests/
│   └── test_dt1_core.py             # 8 unit tests (chiếu 3D bù IMU, FSM, IPC, MOT ignore, notebook)
├── outputs/                         # Kết quả summary JSON, telemetry CSV và MOT eval
├── checkpoints/SHA256SUMS           # Mã băm trọng số tham chiếu
└── packages/M3-detector-crop-20261006/  # Gói detector/crop M3 bàn giao cho ĐT2, ĐT3
```

## 2. Chạy nhanh

Xem hướng dẫn cài đặt từ đầu tại [`docs/HUONG_DAN_CAI_DAT_VA_CHAY.md`](docs/HUONG_DAN_CAI_DAT_VA_CHAY.md) và sổ tay debug/xử lý lỗi tại [`docs/HUONG_DAN_CHAY_PX4_GAZEBO.md`](docs/HUONG_DAN_CHAY_PX4_GAZEBO.md).

```bash
# Chạy unit tests
python -m unittest discover -s tests -v

# Kiểm chứng điều khiển bay với tọa độ Ground-Truth từ Gazebo
bash scripts/run_closedloop.sh --mode gt

# Chạy vòng kín đầy đủ (Camera 35° + YOLO11s FP16 + ByteTrack + PX4 SITL)
bash scripts/run_closedloop.sh --mode yolo

# Bật cửa sổ 3D Gazebo trực tiếp hoặc thay trọng số VisDrone mới train
bash scripts/run_closedloop.sh --mode yolo --gui --weights weights/detectors/yolo11s_visdrone_person_best.pt
```

## 3. Kết quả kiểm chứng gần nhất (`outputs/`)

- **Unit tests:** `8/8` đạt.
- **Vòng kín 3D (`--mode yolo`, RTX 3050 Laptop 4GB, `imgsz=960` FP16):**
  - Độ cao cất cánh đạt `3,84 m` (ổn định bám tại `4,0 m`).
  - Nhịp heartbeat PX4 Offboard: `20,0 Hz` (`p95 = 52,82 ms`), không rớt Offboard ngoài ý muốn.
  - Độ trễ vòng kín E2E thật: `p50 = 71,41 ms`, `p95 = 106,19 ms` ($\le 150\text{ ms}$).
  - Sai số ước lượng khoảng cách 3D bù IMU: `MAE = 0,541 m`.
  - Che khuất vật lý thật qua mái che 3D: tự động kích hoạt `LOST_HOLD` và phục hồi về `FOLLOW` (`recovered_from_loss = true`).
- **Bộ chấm điểm MOT chuẩn trên 7 chuỗi `VisDrone2019-MOT-val`** (đã lọc đúng `score == 1` và vùng `ignore`): `IDF1 = 29,27%`, `MOTA = +22,17%`.
