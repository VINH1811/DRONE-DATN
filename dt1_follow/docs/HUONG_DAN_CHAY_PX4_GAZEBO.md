# Hướng Dẫn Vận Hành & Debug Môi Trường PX4 SITL + Gazebo 3D (ĐT1)

Tài liệu sổ tay thực chiến dành cho máy **Windows + WSL2 (`Ubuntu-24.04`) đã cài sẵn** `PX4-Autopilot`, `Gazebo Harmonic`, `ROS 2 Jazzy`, `MicroXRCEAgent`, và môi trường Conda `dt1` (PyTorch CUDA + Ultralytics).

---

## 1. Tổng quan luồng hệ thống & Kiến trúc 2 môi trường Python

Hệ thống tách thành **2 tiến trình độc lập** để tránh xung đột giữa **Python 3.12 của ROS 2 Jazzy** và **Python 3.10 (Conda CUDA) của YOLO11s**, đồng thời giữ nhịp heartbeat PX4 Offboard ổn định ở `20 Hz`:

```mermaid
flowchart LR
    GZ["Gazebo Harmonic 3D\n(dt1_follow_arena.sdf + x500_follow_cam_0)"]
    PX4["PX4 SITL\n(AutoStart 4010, Standalone)"]
    XRCE["MicroXRCEAgent\n(UDP 8888)"]
    ROS["Node ROS 2 Jazzy (Python 3.12)\npx4_offboard_node.py"]
    YOLO["AI Worker (Conda dt1 - Python 3.10 CUDA)\nyolo_track_worker.py"]

    GZ <-->|"gz_bridge"| PX4
    PX4 <-->|"uXRCE-DDS"| XRCE
    XRCE <-->|"ROS 2 /fmu/*"| ROS
    GZ -->|"gz.transport13 (Camera RGB + /clock)"| ROS
    ROS -->|"/dev/shm/dt1_frame.bin (24B header + t_capture_ns)"| YOLO
    YOLO -->|"UDP 127.0.0.1:15678 (bbox + echo t_capture_ns)"| ROS
    ROS -->|"/dev/shm/dt1_state.json (HUD)"| YOLO
```

### Quy ước thư mục quan trọng trên máy
- **Distro WSL2 bắt buộc:** `Ubuntu-24.04` *(không dùng distro mặc định `Ubuntu`)*.
- **Mã nguồn ĐT1 trong WSL2:** `/mnt/f/DoAnTotNghiep/source/NCKH-DO_AN-DRONE/dt1_follow` *(đổi đường dẫn nếu chạy trong worktree khác)*.
- **Tài nguyên Gazebo tự chủ trong repo:** `sim/worlds/dt1_follow_arena.sdf` và `sim/models/x500_follow_cam/model.sdf` (camera gắn chúc xuống `35°`) — **không cần sửa `~/PX4-Autopilot`**.
- **Log chạy nền:** `~/tmp_sitl/dt1_*.log`.
- **Kết quả đầu ra:** `dt1_follow/outputs/`.

---

## 2. Kiểm tra nhanh trước khi chạy (Pre-flight Checklist)

Mở PowerShell hoặc Windows Terminal, vào đúng distro `Ubuntu-24.04`:

```powershell
wsl -d Ubuntu-24.04
```

Bên trong WSL2, kiểm tra nhanh GPU, môi trường và quyền thực thi:

```bash
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
ls -d ~/PX4-Autopilot ~/px4_ros2_ws ~/miniconda3/envs/dt1 /opt/ros/jazzy
```

**Dấu hiệu sẵn sàng:**
- `nvidia-smi` hiện `NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB`.
- Cả 4 thư mục đều tồn tại không báo lỗi.

---

## 3. Chạy nhanh 1 lệnh với `scripts/run_closedloop.sh`

Di chuyển vào thư mục `dt1_follow`:

```bash
cd /mnt/f/DoAnTotNghiep/source/NCKH-DO_AN-DRONE/dt1_follow
```

### 3.1. Chế độ Ground-Truth (`--mode gt`) — Kiểm chứng riêng phần điều khiển bay
Dùng tọa độ thật của `target_human` nội suy từ `/clock` của Gazebo (không bật YOLO), giúp kiểm tra nhanh cất cánh `4.0 m`, phép chiếu 3D bù IMU, PID và máy trạng thái:

```bash
bash scripts/run_closedloop.sh --mode gt
```

### 3.2. Chế độ Vòng kín đầy đủ (`--mode yolo`) — Camera 35° + YOLO11s FP16 + ByteTrack + PX4
Mặc định chạy **Headless** (tắt cửa sổ GUI của Gazebo để dồn 100% GPU cho render camera sensor + suy luận YOLO11s FP16 ở `imgsz=960`):

```bash
bash scripts/run_closedloop.sh --mode yolo
```

### 3.3. Bật cửa sổ 3D Gazebo trực tiếp (`--gui`) để quan sát bay thực tế
```bash
bash scripts/run_closedloop.sh --mode yolo --gui
```

### 3.4. Chạy với trọng số VisDrone mới train từ Colab/Kaggle (`--weights`)
Sau khi chép file `yolo11s_visdrone_person_best.pt` vào `dt1_follow/weights/detectors/`, chạy thử ngay không cần sửa code:

```bash
bash scripts/run_closedloop.sh --mode yolo --weights weights/detectors/yolo11s_visdrone_person_best.pt
```
*(Hoặc đổi cố định dòng `weights:` trong `configs/follow_closedloop.yaml`.)*

### Dấu hiệu chạy thành công
1. `[2/5]` báo `Gazebo world sẵn sàng sau ~2s`.
2. `[4/5]` báo `PX4 SITL sẵn sàng sau ~5-6s`.
3. Log ROS 2 lần lượt chuyển trạng thái đúng chuẩn:
   `WARMUP -> ARM_OFFBOARD -> TAKEOFF (đạt ~3.84-4.0m) -> SEARCH -> FOLLOW -> LOST_HOLD (khi qua mái che 3D) -> FOLLOW -> LAND -> DONE`.
4. Cuối phiên in ra khối JSON `TỔNG KẾT [closedloop_yolo]` với:
   - `measured_heartbeat_hz`: `~20.0`
   - `e2e_latency_min_ms >= 0`, `e2e_latency_p95_ms <= 150.0`
   - `offboard_dropped_unintentionally: false`

---

## 4. Chạy tách từng Terminal để Debug chuyên sâu

Khi cần soi lỗi riêng từng thành phần (chỉnh tham số PID, sửa model SDF, hoặc debug YOLO), mở **5 cửa sổ terminal WSL2 (`Ubuntu-24.04`)** chạy lần lượt:

### Terminal 1 — Cầu nối uXRCE-DDS
```bash
MicroXRCEAgent udp4 -p 8888
```

### Terminal 2 — Gazebo Harmonic 3D (Sân thử trong repo + Spawn Drone)
```bash
export DT1_DIR="/mnt/f/DoAnTotNghiep/source/NCKH-DO_AN-DRONE/dt1_follow"
export PX4_DIR="$HOME/PX4-Autopilot"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export GZ_SIM_RESOURCE_PATH="$DT1_DIR/sim/models:$DT1_DIR/sim/worlds:$PX4_DIR/Tools/simulation/gz/models:$PX4_DIR/Tools/simulation/gz/worlds"
export GZ_SIM_SYSTEM_PLUGIN_PATH="$PX4_DIR/build/px4_sitl_default/src/modules/simulation/gz_plugins"
export GZ_SIM_SERVER_CONFIG_PATH="$PX4_DIR/src/modules/simulation/gz_bridge/server.config"

# Chạy server + giao diện 3D (bỏ -s để mở cả GUI, hoặc thêm -s để chạy headless)
gz sim -r "$DT1_DIR/sim/worlds/dt1_follow_arena.sdf"
```

Sau khi Gazebo mở xong (~3 giây), chạy lệnh spawn drone (ở 1 tab phụ hoặc trước Terminal 3):
```bash
export DT1_DIR="/mnt/f/DoAnTotNghiep/source/NCKH-DO_AN-DRONE/dt1_follow"
gz service -s /world/dt1_follow_arena/create \
  --reqtype gz.msgs.EntityFactory --reptype gz.msgs.Boolean --timeout 5000 \
  --req "name: \"x500_follow_cam_0\", allow_renaming: false, sdf: '<sdf version=\"1.6\"><include><uri>file://${DT1_DIR}/sim/models/x500_follow_cam/model.sdf</uri><pose>0 0 0.25 0 0 0</pose></include></sdf>'"
```
*Dấu hiệu thành công:* Trả về `data: true` và drone xuất hiện tại gốc tọa độ trên sân kẻ lưới.

### Terminal 3 — PX4 SITL (Standalone gắn vào model đã spawn)
```bash
cd ~/PX4-Autopilot
PX4_GZ_STANDALONE=1 PX4_GZ_WORLD=dt1_follow_arena PX4_GZ_MODEL_NAME=x500_follow_cam_0 PX4_SYS_AUTOSTART=4010 \
  ./build/px4_sitl_default/bin/px4
```
Khi thấy dấu nhắc `pxh>`, cấu hình bỏ kiểm tra phần cứng **CHỈ DÙNG TRONG MÔ PHỎNG SITL** *(tuyệt đối không cài lên drone thật)*:
```text
param set NAV_DLL_ACT 0
param set NAV_RCL_ACT 0
param set COM_RCL_EXCEPT 4
param set CBRK_SUPPLY_CHK 894281
```

### Terminal 4 — AI Worker (Conda `dt1`, Python 3.10 CUDA)
```bash
cd /mnt/f/DoAnTotNghiep/source/NCKH-DO_AN-DRONE/dt1_follow
YOLO_CONFIG_DIR=/tmp/Ultralytics ~/miniconda3/envs/dt1/bin/python \
  src/perception/yolo_track_worker.py --config configs/follow_closedloop.yaml --duration 120
```

### Terminal 5 — Node Điều khiển ROS 2 Jazzy (Python 3.12 hệ thống)
> **Quan trọng:** Phải tách `miniconda` khỏi `PATH` và `unset CONDA_PREFIX` trước khi `source` ROS 2.

```bash
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v miniconda | paste -sd:)
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PYTHON_EXE PYTHONPATH
source /opt/ros/jazzy/setup.bash
source ~/px4_ros2_ws/install/setup.bash

cd /mnt/f/DoAnTotNghiep/source/NCKH-DO_AN-DRONE/dt1_follow
/usr/bin/python3 src/control/px4_offboard_node.py --config configs/follow_closedloop.yaml --source yolo --run-tag debug_yolo
```

---

## 5. Lệnh kiểm tra nhanh Topic, Log & Kết quả đầu ra

### Kiểm tra topic Gazebo & ROS 2 khi hệ thống đang chạy
```bash
# 1. Xem danh sách topic Gazebo (phải có camera/image và /clock)
gz topic -l | grep -E "camera/image|clock"

# 2. Kiểm tra tần số xuất ảnh camera (~30 Hz)
gz topic -f -t /world/dt1_follow_arena/model/x500_follow_cam_0/link/camera_link/sensor/camera/image

# 3. Kiểm tra topic PX4 trên ROS 2 (ở terminal đã source ROS 2)
ros2 topic list | grep /fmu/
ros2 topic hz /fmu/in/trajectory_setpoint    # Phải đạt ~20 Hz
ros2 topic echo --once /fmu/out/vehicle_local_position_v1
```

### Xem log khi chạy bằng `run_closedloop.sh`
```bash
tail -n 40 ~/tmp_sitl/dt1_px4.log     # Log khởi động PX4 SITL
tail -n 40 ~/tmp_sitl/dt1_gz.log      # Log Gazebo server & plugin
tail -n 40 ~/tmp_sitl/dt1_yolo.log    # Log tốc độ & trạng thái YOLO Worker
tail -n 40 ~/tmp_sitl/dt1_xrce.log    # Log cầu nối MicroXRCEAgent
```

### Các file kết quả sinh ra trong `dt1_follow/outputs/`
| File | Ý nghĩa |
| :--- | :--- |
| `closedloop_yolo_summary.json` | Bảng tóm tắt: heartbeat Hz, độ cao cất cánh, độ trễ E2E `min/p50/p95`, MAE khoảng cách 3D, trạng thái `LOST_HOLD` & `recovered_from_loss`. |
| `closedloop_yolo_telemetry.csv` | Dữ liệu từng tick 20 Hz (`altitude_m`, `d_est_m`, `d_true_m`, `e2e_latency_ms`, `vx_cmd`, `yaw_rate_cmd`, `state`). |
| `closedloop_yolo_worker_summary.json` | Thống kê suy luận GPU: số khung xử lý, tỷ lệ phát hiện, độ trễ YOLO `p50/p95`. |
| `closedloop_yolo_demo.mp4` | Video góc nhìn camera 35° kèm HUD trạng thái thực tế (mở trực tiếp trên Windows). |

---

## 6. Xử lý các lỗi hay gặp trên WSL2

| Triệu chứng / Lỗi | Nguyên nhân | Cách khắc phục nhanh |
| :--- | :--- | :--- |
| Không thấy `~/PX4-Autopilot` hay `miniconda3` | Mở nhầm distro WSL mặc định (`Ubuntu`) thay vì `Ubuntu-24.04`. | Luôn dùng `wsl -d Ubuntu-24.04`. |
| `$'\r': command not found` khi chạy `.sh` | Sửa file script trên Windows bị đổi xuống dòng sang `CRLF`. | `sed -i 's/\r$//' scripts/run_closedloop.sh` |
| `ModuleNotFoundError: No module named 'rclpy'` hoặc `'px4_msgs'` | Terminal đang dính `conda` (Python 3.10) thay vì Python 3.12 của ROS 2 Jazzy. | Xóa `miniconda` khỏi `PATH`, `unset CONDA_PREFIX PYTHONPATH`, `source /opt/ros/jazzy/setup.bash` và dùng `/usr/bin/python3`. |
| Gazebo đen màn hình, không xuất ảnh camera hoặc FPS cực thấp | Thiếu biến GPU OpenGL D3D12 của WSL2. | Đảm bảo có đủ 3 biến: `LD_LIBRARY_PATH=/usr/lib/wsl/lib:...`, `GALLIUM_DRIVER=d3d12`, `MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA`. |
| Drone đứng mãi ở `ARM_OFFBOARD`, không chịu cất cánh | Chưa set 4 tham số SITL (`CBRK_SUPPLY_CHK`, `COM_RCL_EXCEPT`...) hoặc còn tiến trình PX4/Gazebo cũ chiếm cổng UDP `8888`. | Chạy lệnh dọn tiến trình bên dưới rồi khởi động lại. |
| Lỗi `Address already in use` trên cổng `15678` hoặc đọc frame cũ | Tiến trình lần chạy trước bị ngắt đột ngột chưa dọn `/dev/shm`. | Chạy lệnh dọn dẹp sạch bên dưới. |

### Lệnh dọn dẹp sạch toàn bộ tiến trình nền (khi bị treo hoặc sau `Ctrl+C`)
```bash
pkill -f 'px4' 2>/dev/null || true
pkill -f 'gz sim' 2>/dev/null || true
pkill -f 'MicroXRCEAgent' 2>/dev/null || true
pkill -f 'yolo_track_worker.py' 2>/dev/null || true
pkill -f 'px4_offboard_node.py' 2>/dev/null || true
rm -f /dev/shm/dt1_frame.bin /dev/shm/dt1_frame.bin.tmp /dev/shm/dt1_state.json /dev/shm/dt1_state.json.tmp
```
