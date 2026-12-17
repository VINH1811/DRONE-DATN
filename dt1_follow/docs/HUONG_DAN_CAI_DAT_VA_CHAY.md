# Hướng Dẫn Cài Đặt Môi Trường Mô Phỏng & Chạy ĐT1 (PX4 + Gazebo + ROS 2)

Hướng dẫn gọn nhẹ từ máy trắng trên **Windows 10/11 + WSL2 (`Ubuntu-24.04`) có GPU NVIDIA** *(nếu cài trực tiếp trên Ubuntu 24.04 native, bỏ qua Bước 1 và các biến `GALLIUM_DRIVER`/`MESA_D3D12`)* để cài đặt và chạy vòng kín drone bám người ĐT1.

## Phiên bản môi trường tham chiếu

| Thành phần | Phiên bản kiểm chứng |
| :--- | :--- |
| Hệ điều hành | Ubuntu 24.04.5 LTS (WSL2) |
| Mô phỏng vật lý | Gazebo Harmonic (`gz-sim 8.15.0`) |
| Firmware bay | PX4-Autopilot (`v1.18.0-beta1`) |
| Middleware | ROS 2 Jazzy (Python 3.12) + `px4_msgs` (`main`) + `Micro-XRCE-DDS-Agent v3.0.2` |
| Môi trường AI | Conda `dt1` — Python 3.10.22, PyTorch `2.6.0+cu124`, Ultralytics `8.4.174` |

---

## Phần 1. Cài đặt môi trường từ đầu

### Bước 1. Cài WSL2 Ubuntu 24.04 trên Windows *(Ubuntu native bỏ qua)*
Chạy trên PowerShell (Admin) của Windows (đảm bảo đã cài sẵn NVIDIA Driver mới nhất trên Windows):
```powershell
wsl --install -d Ubuntu-24.04
```
Khởi động lại máy nếu được yêu cầu, sau đó mở terminal vào đúng distro:
```powershell
wsl -d Ubuntu-24.04
```
Kiểm tra GPU nhận trong WSL2:
```bash
nvidia-smi
```

---

### Bước 2. Cài PX4-Autopilot & Gazebo Harmonic
```bash
sudo apt update && sudo apt install -y git curl wget build-essential cmake
git clone https://github.com/PX4/PX4-Autopilot.git --recursive ~/PX4-Autopilot
bash ~/PX4-Autopilot/Tools/setup/ubuntu.sh
```
Khởi động lại terminal WSL2 sau khi script cài xong, rồi biên dịch PX4 SITL lần đầu:
```bash
cd ~/PX4-Autopilot
DONT_RUN=1 make px4_sitl gz_x500
```

---

### Bước 3. Cài ROS 2 Jazzy, thư viện Python Gazebo và `px4_msgs`
```bash
# 1. Cài ROS 2 Jazzy Desktop + công cụ build + Python bindings cho Gazebo Harmonic
sudo apt update && sudo apt install -y software-properties-common curl
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null
sudo apt update
sudo apt install -y ros-jazzy-desktop python3-colcon-common-extensions python3-pip \
  python3-yaml python3-numpy python3-pandas python3-gz-transport13 python3-gz-msgs10

# 2. Build workspace px4_msgs (khớp phiên bản PX4)
mkdir -p ~/px4_ros2_ws/src
git clone https://github.com/PX4/px4_msgs.git ~/px4_ros2_ws/src/px4_msgs
cd ~/px4_ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
```

---

### Bước 4. Cài Micro-XRCE-DDS-Agent (cầu nối ROS 2 ↔ PX4)
```bash
git clone -b v3.0.2 https://github.com/eProsima/Micro-XRCE-DDS-Agent.git ~/Micro-XRCE-DDS-Agent
cd ~/Micro-XRCE-DDS-Agent
mkdir build && cd build
cmake ..
make -j$(nproc)
sudo make install
sudo ldconfig
```

---

### Bước 5. Cài Miniconda và tạo môi trường AI `dt1` (GPU CUDA)
```bash
wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
bash /tmp/miniconda.sh -b -p ~/miniconda3
~/miniconda3/bin/conda init bash
source ~/.bashrc

conda create -n dt1 python=3.10 -y
~/miniconda3/envs/dt1/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
```

---

### Bước 6. Clone repo dự án & cài thư viện ĐT1
```bash
git clone -b dt1 https://github.com/VINH1811/DRONE-DATN.git ~/DRONE-DATN
cd ~/DRONE-DATN/dt1_follow
~/miniconda3/envs/dt1/bin/pip install -r requirements.txt

# Tải trọng số YOLO11s chuẩn vào đúng thư mục weights/detectors/
mkdir -p weights/detectors
wget -q https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt -O weights/detectors/yolo11s.pt
```

---

## Phần 2. Chạy mô phỏng vòng kín ĐT1

Vào thư mục `dt1_follow` và đảm bảo script có định dạng dòng Unix (`LF`):
```bash
cd ~/DRONE-DATN/dt1_follow
sed -i 's/\r$//' scripts/run_closedloop.sh
chmod +x scripts/run_closedloop.sh
```

### 1. Chạy Unit Tests kiểm tra lõi điều khiển & IPC
```bash
~/miniconda3/envs/dt1/bin/python -m unittest discover -s tests -v
```

### 2. Chạy kiểm chứng điều khiển bay (chế độ Ground-Truth, chưa cần YOLO)
```bash
bash scripts/run_closedloop.sh --mode gt
```

### 3. Chạy vòng kín đầy đủ (Camera 35° + YOLO11s FP16 + ByteTrack + PX4 SITL)
```bash
# Chạy headless (tối ưu tốc độ GPU)
bash scripts/run_closedloop.sh --mode yolo

# Hoặc bật giao diện 3D Gazebo để quan sát trực tiếp
bash scripts/run_closedloop.sh --mode yolo --gui
```

### 4. Xem kết quả sau khi bay xong
Toàn bộ kết quả tự động lưu trong `dt1_follow/outputs/`:
- `closedloop_yolo_summary.json` — Tóm tắt độ cao, heartbeat 20 Hz, độ trễ E2E `p50/p95`, sai số khoảng cách 3D và trạng thái `LOST_HOLD` / phục hồi.
- `closedloop_yolo_telemetry.csv` — Log chi tiết từng tick 20 Hz.
- `closedloop_yolo_demo.mp4` — Video trực quan từ camera 35° gắn trên drone kèm HUD.

> Để chạy tách từng terminal debug chuyên sâu, kiểm tra topic ROS 2/Gazebo hoặc xử lý lỗi WSL2, xem thêm [`HUONG_DAN_CHAY_PX4_GAZEBO.md`](HUONG_DAN_CHAY_PX4_GAZEBO.md).
