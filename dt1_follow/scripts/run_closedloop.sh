#!/usr/bin/env bash
# Khởi chạy trọn bộ hệ thống vòng kín ĐT1 trên WSL2 Ubuntu-24.04 mà KHÔNG cần sửa ~/PX4-Autopilot:
#   bash scripts/run_closedloop.sh --mode gt
#   bash scripts/run_closedloop.sh --mode yolo [--weights weights/detectors/yolo11s_visdrone_person_best.pt] [--gui]
set -euo pipefail

MODE="yolo"
WEIGHTS_ARG=""
USE_GUI=0
CONFIG_PATH="configs/follow_closedloop.yaml"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode) MODE="$2"; shift 2 ;;
        --weights) WEIGHTS_ARG="$2"; shift 2 ;;
        --config) CONFIG_PATH="$2"; shift 2 ;;
        --gui) USE_GUI=1; shift ;;
        *) echo "Tham số không hợp lệ: $1"; exit 1 ;;
    esac
done

DT1_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
LOG_DIR="$HOME/tmp_sitl"
mkdir -p "$LOG_DIR"
rm -f /dev/shm/dt1_frame.bin /dev/shm/dt1_frame.bin.tmp /dev/shm/dt1_state.json /dev/shm/dt1_state.json.tmp

# Tăng tốc GPU OpenGL D3D12 cho Gazebo trên WSL2
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA

# Tách PATH hệ thống ROS 2 Jazzy (Python 3.12) khỏi conda
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v miniconda | paste -sd:)
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PYTHON_EXE PYTHONPATH || true
set +u
source /opt/ros/jazzy/setup.bash
source "$HOME/px4_ros2_ws/install/setup.bash"
set -u

# Nạp biến Gazebo của PX4 nhưng ưu tiên sim/models và sim/worlds của repo dt1_follow lên đầu
export GZ_SIM_RESOURCE_PATH="$DT1_DIR/sim/models:$DT1_DIR/sim/worlds:$PX4_DIR/Tools/simulation/gz/models:$PX4_DIR/Tools/simulation/gz/worlds:${GZ_SIM_RESOURCE_PATH:-}"
export GZ_SIM_SYSTEM_PLUGIN_PATH="$PX4_DIR/build/px4_sitl_default/src/modules/simulation/gz_plugins:${GZ_SIM_SYSTEM_PLUGIN_PATH:-}"
export GZ_SIM_SERVER_CONFIG_PATH="$PX4_DIR/src/modules/simulation/gz_bridge/server.config"

WORLD_NAME="dt1_follow_arena"
MODEL_INSTANCE="x500_follow_cam_0"

cleanup() {
    cd "$PX4_DIR" 2>/dev/null && ./build/px4_sitl_default/bin/px4-commander shutdown >/dev/null 2>&1 || true
    [ -n "${YOLO_PID:-}" ] && kill "$YOLO_PID" 2>/dev/null || true
    [ -n "${PX4_PID:-}" ] && kill "$PX4_PID" 2>/dev/null || true
    [ -n "${GZ_PID:-}" ] && kill "$GZ_PID" 2>/dev/null || true
    [ -n "${GUI_PID:-}" ] && kill "$GUI_PID" 2>/dev/null || true
    [ -n "${XRCE_PID:-}" ] && kill "$XRCE_PID" 2>/dev/null || true
    pkill -f 'gz sim' 2>/dev/null || true
}
trap cleanup EXIT

echo "[1/5] Khởi động MicroXRCEAgent (UDP 8888)..."
MicroXRCEAgent udp4 -p 8888 >"$LOG_DIR/dt1_xrce.log" 2>&1 &
XRCE_PID=$!

echo "[2/5] Khởi động Gazebo Harmonic với sân thử trong repo ($WORLD_NAME.sdf)..."
gz sim -r -s "$DT1_DIR/sim/worlds/${WORLD_NAME}.sdf" >"$LOG_DIR/dt1_gz.log" 2>&1 &
GZ_PID=$!
if [[ "$USE_GUI" -eq 1 ]]; then
    gz sim -g >"$LOG_DIR/dt1_gz_gui.log" 2>&1 &
    GUI_PID=$!
fi

for i in $(seq 1 30); do
    if gz service -i --service "/world/${WORLD_NAME}/scene/info" 2>&1 | grep -q "Service providers"; then
        echo "      Gazebo world sẵn sàng sau ${i}s."
        break
    fi
    sleep 1
done

echo "[3/5] Spawn model drone camera chúc 35 độ ($MODEL_INSTANCE)..."
SDF_STR="<sdf version=\"1.6\"><include><uri>file://${DT1_DIR}/sim/models/x500_follow_cam/model.sdf</uri><pose>0 0 0.25 0 0 0</pose></include></sdf>"
gz service -s "/world/${WORLD_NAME}/create" \
    --reqtype gz.msgs.EntityFactory \
    --reptype gz.msgs.Boolean \
    --timeout 5000 \
    --req "name: \"${MODEL_INSTANCE}\", allow_renaming: false, sdf: '${SDF_STR}'" >"$LOG_DIR/dt1_spawn.log" 2>&1
sleep 1

echo "[4/5] Khởi động PX4 SITL gắn vào $MODEL_INSTANCE..."
cd "$PX4_DIR"
PX4_GZ_STANDALONE=1 PX4_GZ_WORLD="$WORLD_NAME" PX4_GZ_MODEL_NAME="$MODEL_INSTANCE" PX4_SYS_AUTOSTART=4010 \
    ./build/px4_sitl_default/bin/px4 -d >"$LOG_DIR/dt1_px4.log" 2>&1 &
PX4_PID=$!

for i in $(seq 1 45); do
    if grep -q "Startup script returned successfully" "$LOG_DIR/dt1_px4.log" 2>/dev/null; then
        echo "      PX4 SITL sẵn sàng sau ${i}s."
        break
    fi
    sleep 1
done
sleep 2
./build/px4_sitl_default/bin/px4-param set NAV_DLL_ACT 0 >/dev/null 2>&1 || true
./build/px4_sitl_default/bin/px4-param set NAV_RCL_ACT 0 >/dev/null 2>&1 || true
./build/px4_sitl_default/bin/px4-param set COM_RCL_EXCEPT 4 >/dev/null 2>&1 || true
./build/px4_sitl_default/bin/px4-param set CBRK_SUPPLY_CHK 894281 >/dev/null 2>&1 || true
sleep 2

cd "$DT1_DIR"
if [[ "$MODE" == "yolo" ]]; then
    echo "[5/5] Khởi động YOLO11s + ByteTrack Worker (CUDA FP16) và Node ROS 2..."
    EXTRA_W=()
    if [[ -n "$WEIGHTS_ARG" ]]; then
        EXTRA_W=(--weights "$WEIGHTS_ARG")
    fi
    YOLO_CONFIG_DIR=/tmp/Ultralytics "$HOME/miniconda3/envs/dt1/bin/python" \
        src/perception/yolo_track_worker.py --config "$CONFIG_PATH" --duration 95 "${EXTRA_W[@]}" \
        >"$LOG_DIR/dt1_yolo.log" 2>&1 &
    YOLO_PID=$!
    sleep 4
    /usr/bin/python3 src/control/px4_offboard_node.py --config "$CONFIG_PATH" --source yolo --run-tag closedloop_yolo
    wait "$YOLO_PID" 2>/dev/null || true
    cat "$LOG_DIR/dt1_yolo.log"
else
    echo "[5/5] Chạy Node ROS 2 chế độ kiểm chứng Ground-Truth (--mode gt)..."
    /usr/bin/python3 src/control/px4_offboard_node.py --config "$CONFIG_PATH" --source gt --run-tag closedloop_gt
fi
