"""
Hình học 3D cho Visual Servoing trên Drone gắn camera chúc xuống (35 độ):
- Chuyển quaternion PX4 (FRD -> NED) sang Euler (roll, pitch, yaw).
- Chiếu tia từ điểm chân bbox (cx, y2) qua góc gắn camera + bù góc nghiêng IMU xuống mặt đất
  để ước lượng khoảng cách ngang thực tế (m) và góc lệch hướng bearing (rad).
- Chiếu ngược vị trí 3D của actor Gazebo lên ảnh (kèm kiểm tra che khuất AABB 3D) cho chế độ kiểm chứng GT.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class CameraIntrinsics:
    width: int = 1280
    height: int = 960
    hfov_rad: float = 1.74
    mount_pitch_deg: float = 35.0
    mount_xyz_frd: Tuple[float, float, float] = (0.12, 0.0, -0.242)

    @property
    def fx(self) -> float:
        return (self.width / 2.0) / math.tan(self.hfov_rad / 2.0)

    @property
    def fy(self) -> float:
        return self.fx

    @property
    def cx(self) -> float:
        return self.width / 2.0

    @property
    def cy(self) -> float:
        return self.height / 2.0

    @property
    def mount_pitch_rad(self) -> float:
        return math.radians(self.mount_pitch_deg)


@dataclass
class GroundEstimate:
    valid: bool
    distance_m: float
    d_fwd_m: float
    d_right_m: float
    bearing_rad: float


def quat_to_euler_frd_ned(q: Sequence[float]) -> Tuple[float, float, float]:
    """
    Chuyển quaternion Hamilton q=[w, x, y, z] (PX4 VehicleAttitude: FRD -> NED)
    sang góc Euler Z-Y-X: (roll, pitch, yaw) theo radian.
    roll > 0: cánh phải thấp; pitch > 0: mũi ngẩng lên; yaw > 0: xoay thuận chiều kim đồng hồ từ Bắc sang Đông.
    """
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def pixel_to_ground_estimate(
    u_px: float,
    v_foot_px: float,
    alt_agl_m: float,
    roll_rad: float,
    pitch_rad: float,
    cam: CameraIntrinsics,
    min_alt_agl_m: float = 0.5,
    max_dist_m: float = 35.0,
) -> GroundEstimate:
    """
    Chiếu tia từ điểm chân (u_px, v_foot_px) xuống mặt đất z_ground = 0,
    có bù góc gắn camera (chúc xuống) và góc nghiêng tức thời (roll, pitch) của drone từ IMU PX4.
    """
    h = max(float(alt_agl_m), float(min_alt_agl_m))
    # 1. Tia trong hệ quang học camera (X_opt phải, Y_opt xuống, Z_opt trước)
    rx_opt = (float(u_px) - cam.cx) / cam.fx
    ry_opt = (float(v_foot_px) - cam.cy) / cam.fy
    rz_opt = 1.0

    # 2. Chuyển sang hệ FRD thân drone (camera chúc xuống alpha > 0)
    ca = math.cos(cam.mount_pitch_rad)
    sa = math.sin(cam.mount_pitch_rad)
    ray_body = np.array(
        [
            ca * rz_opt - sa * ry_opt,
            rx_opt,
            sa * rz_opt + ca * ry_opt,
        ],
        dtype=float,
    )

    # 3. Khử nghiêng roll, pitch của thân drone sang hệ phẳng ngang theo mũi drone (level-heading FRD)
    ray_level = rot_y(pitch_rad) @ (rot_x(roll_rad) @ ray_body)
    x_l, y_l, z_l = float(ray_level[0]), float(ray_level[1]), float(ray_level[2])

    # Tia không cắt mặt đất phía trước (hướng lên trời hoặc gần song song chân trời)
    if z_l <= 0.05:
        return GroundEstimate(False, max_dist_m, max_dist_m, 0.0, 0.0)

    t = h / z_l
    d_fwd = t * x_l
    d_right = t * y_l
    dist = math.hypot(d_fwd, d_right)
    if dist > max_dist_m:
        return GroundEstimate(False, max_dist_m, d_fwd, d_right, math.atan2(d_right, max(d_fwd, 0.1)))

    bearing = math.atan2(d_right, max(d_fwd, 0.1))
    return GroundEstimate(True, dist, d_fwd, d_right, bearing)


def ray_intersects_aabb(
    p0: Sequence[float],
    p1: Sequence[float],
    box_min: Sequence[float],
    box_max: Sequence[float],
) -> bool:
    """Kiểm tra đoạn thẳng 3D p0 -> p1 có cắt khối hộp AABB [box_min, box_max] không (Slab method)."""
    t_min, t_max = 0.0, 1.0
    for i in range(3):
        d = float(p1[i]) - float(p0[i])
        o = float(p0[i])
        bmin, bmax = float(box_min[i]), float(box_max[i])
        if abs(d) < 1e-9:
            if o < bmin or o > bmax:
                return False
        else:
            inv_d = 1.0 / d
            t1 = (bmin - o) * inv_d
            t2 = (bmax - o) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return False
    return True


def project_world_enu_to_pixel(
    target_enu: Sequence[float],
    drone_ned: Sequence[float],
    roll_rad: float,
    pitch_rad: float,
    yaw_ned_rad: float,
    cam: CameraIntrinsics,
) -> Optional[Tuple[float, float, float]]:
    """
    Chiếu 1 điểm 3D trong hệ Gazebo ENU (x=East, y=North, z=Up) lên mặt phẳng ảnh camera của drone.
    Trả về (u, v, depth_opt) hoặc None nếu nằm sau camera.
    """
    # Chuyển điểm mục tiêu từ Gazebo ENU sang PX4 NED: N=y_enu, E=x_enu, D=-z_enu
    t_ned = np.array([float(target_enu[1]), float(target_enu[0]), -float(target_enu[2])], dtype=float)
    d_ned = np.array([float(drone_ned[0]), float(drone_ned[1]), float(drone_ned[2])], dtype=float)
    delta_ned = t_ned - d_ned

    # NED -> FRD body: R_B_from_NED = Rx(-roll) @ Ry(-pitch) @ Rz(-yaw)
    r_b_from_ned = rot_x(-roll_rad) @ rot_y(-pitch_rad) @ rot_z(-yaw_ned_rad)
    p_body = r_b_from_ned @ delta_ned

    # Trừ offset vị trí gắn camera trên thân FRD
    p_cam_body = p_body - np.array(cam.mount_xyz_frd, dtype=float)

    # FRD body -> camera optical (ngược lại phép quay chúc xuống alpha)
    ca = math.cos(cam.mount_pitch_rad)
    sa = math.sin(cam.mount_pitch_rad)
    z_opt = ca * p_cam_body[0] + sa * p_cam_body[2]
    x_opt = p_cam_body[1]
    y_opt = -sa * p_cam_body[0] + ca * p_cam_body[2]

    if z_opt <= 0.15:
        return None
    u = cam.cx + cam.fx * (x_opt / z_opt)
    v = cam.cy + cam.fy * (y_opt / z_opt)
    return float(u), float(v), float(z_opt)


def synthesize_gt_bbox(
    actor_pelvis_enu: Sequence[float],
    drone_ned: Sequence[float],
    roll_rad: float,
    pitch_rad: float,
    yaw_ned_rad: float,
    cam: CameraIntrinsics,
    occluder_boxes: Optional[List[Dict]] = None,
    person_height_m: float = 1.72,
    person_width_m: float = 0.55,
) -> Optional[Dict[str, float]]:
    """
    Tạo quan sát bbox giả lập từ tọa độ thật (Ground-Truth) của actor trong Gazebo,
    có kiểm tra che khuất 3D thật bởi mái che/tường trong occluder_boxes.
    """
    ax, ay = float(actor_pelvis_enu[0]), float(actor_pelvis_enu[1])
    # Vị trí camera trong Gazebo ENU (x=E, y=N, z=Up)
    cam_enu = (float(drone_ned[1]), float(drone_ned[0]), -float(drone_ned[2]))
    actor_torso_enu = (ax, ay, 0.95)
    actor_head_enu = (ax, ay, person_height_m)
    actor_foot_enu = (ax, ay, 0.0)

    if occluder_boxes:
        for box in occluder_boxes:
            bmin, bmax = box["min_xyz"], box["max_xyz"]
            # Bị che khuất nếu tia từ camera tới cả thân giữa và đầu người đều cắt mái che
            if ray_intersects_aabb(cam_enu, actor_torso_enu, bmin, bmax) and ray_intersects_aabb(
                cam_enu, actor_head_enu, bmin, bmax
            ):
                return None

    proj_foot = project_world_enu_to_pixel(actor_foot_enu, drone_ned, roll_rad, pitch_rad, yaw_ned_rad, cam)
    proj_head = project_world_enu_to_pixel(actor_head_enu, drone_ned, roll_rad, pitch_rad, yaw_ned_rad, cam)
    if proj_foot is None or proj_head is None:
        return None

    u_f, v_f, z_f = proj_foot
    u_h, v_h, _ = proj_head
    cx = 0.5 * (u_f + u_h)
    y1 = min(v_h, v_f)
    y2 = max(v_h, v_f)
    bh = max(12.0, y2 - y1)
    bw = max(10.0, cam.fx * person_width_m / max(z_f, 1.0))
    x1 = cx - bw / 2.0
    x2 = cx + bw / 2.0

    # Nằm ngoài khung hình camera
    if x2 < 0 or x1 > cam.width or y2 < 0 or y1 > cam.height:
        return None

    return {
        "cx": round(cx, 2),
        "cy": round(0.5 * (y1 + y2), 2),
        "x1": round(max(0.0, x1), 2),
        "y1": round(max(0.0, y1), 2),
        "x2": round(min(float(cam.width), x2), 2),
        "y2": round(min(float(cam.height), y2), 2),
        "bw": round(bw, 2),
        "bh": round(bh, 2),
    }
