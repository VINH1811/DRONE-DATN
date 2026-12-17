"""
Máy trạng thái hướng sự kiện (Event-Driven FSM) cho Drone bám người trên PX4 Offboard.
Tách biệt hoàn toàn khỏi ROS 2 để dễ dàng unit-test độc lập.

Chuỗi trạng thái:
WARMUP -> ARM_OFFBOARD -> TAKEOFF (chờ đủ độ cao ổn định) -> SEARCH -> FOLLOW
  - Mất tín hiệu (0.2s < obs_age <= 1.0s): giảm tốc mượt về 0 trong FOLLOW
  - Mất tín hiệu (1.0s < obs_age <= 3.0s): LOST_HOLD (treo tại chỗ)
  - Mất tín hiệu (3.0s < obs_age <= 10.0s): LOST_SCAN (xoay yaw chậm +/-25 độ quanh hướng cuối)
  - Thấy lại mục tiêu: reset PID và trở về FOLLOW
  - Mất dấu > 10.0s hoặc hết thời lượng bay: LAND -> DONE
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

from .pid import EMAFilter, PIDController


@dataclass
class ControlCommand:
    mode: str  # "POSITION" | "VELOCITY" | "LAND" | "NONE"
    state: str
    vx_body: float = 0.0
    vz_ned: float = 0.0
    yaw_rate: float = 0.0
    pos_x: float = 0.0
    pos_y: float = 0.0
    pos_z: float = 0.0
    pos_yaw: float = 0.0
    request_arm: bool = False
    request_offboard: bool = False
    request_land: bool = False
    decay_factor: float = 1.0
    dist_filt_m: float = 0.0
    bearing_filt_rad: float = 0.0


class FollowStateMachine:
    def __init__(self, flight_cfg: Dict, ctrl_cfg: Dict):
        self.fcfg = flight_cfg
        self.ccfg = ctrl_cfg

        self.target_z = -abs(float(flight_cfg["takeoff_alt_m"]))
        self.takeoff_tol_m = float(flight_cfg["takeoff_tol_m"])
        self.takeoff_settle_s = float(flight_cfg["takeoff_settle_s"])
        self.takeoff_max_wait_s = float(flight_cfg["takeoff_max_wait_s"])
        self.target_distance_m = float(flight_cfg["target_distance_m"])
        self.lock_confirm_frames = int(flight_cfg["lock_confirm_frames"])
        self.search_timeout_s = float(flight_cfg["search_timeout_s"])
        self.decay_start_s = float(flight_cfg["decay_start_s"])
        self.obs_timeout_s = float(flight_cfg["obs_timeout_s"])
        self.scan_start_s = float(flight_cfg["scan_start_s"])
        self.scan_amp_rad = math.radians(float(flight_cfg["scan_amp_deg"]))
        self.scan_period_s = float(flight_cfg["scan_period_s"])
        self.max_lost_s = float(flight_cfg["max_lost_s"])
        self.mission_follow_s = float(flight_cfg["mission_follow_s"])

        self.pid_vx = PIDController(
            **ctrl_cfg["pid_vx"],
            deadband=float(ctrl_cfg["deadband_dist_m"]),
        )
        self.pid_yaw = PIDController(
            **ctrl_cfg["pid_yaw"],
            deadband=float(ctrl_cfg["deadband_bearing_rad"]),
        )
        self.pid_vz = PIDController(**ctrl_cfg["pid_vz"], deadband=0.03)

        self.ema_dist = EMAFilter(alpha=float(ctrl_cfg["ema_alpha_dist"]))
        self.ema_bearing = EMAFilter(alpha=float(ctrl_cfg["ema_alpha_bearing"]))

        self.state = "WARMUP"
        self.state_elapsed_s = 0.0
        self.takeoff_settled_s = 0.0
        self.mission_active_s = 0.0
        self.confirm_streak = 0
        self.arm_retry_timer = 0.0

        self.x0 = 0.0
        self.y0 = 0.0
        self.hdg0 = 0.0
        self.last_vx_cmd = 0.0
        self.last_yaw_rate_cmd = 0.0
        self.lost_anchor_heading = 0.0

        # Thống kê nghiệm thu sự kiện
        self.takeoff_reached_alt_m = 0.0
        self.entered_lost_hold = False
        self.entered_lost_scan = False
        self.recovered_from_loss = False
        self.offboard_dropped_unintentionally = False

    def _transition(self, new_state: str) -> None:
        if new_state != self.state:
            self.state = new_state
            self.state_elapsed_s = 0.0
            if new_state in ("FOLLOW", "LOST_HOLD", "LOST_SCAN", "SEARCH"):
                self.pid_vx.reset()
                self.pid_yaw.reset()
                self.ema_dist.reset()
                self.ema_bearing.reset()

    def step(
        self,
        dt: float,
        status_ok: bool,
        lpos_ok: bool,
        is_armed: bool,
        is_offboard: bool,
        x_ned: float,
        y_ned: float,
        z_ned: float,
        heading_rad: float,
        has_valid_obs: bool,
        obs_age_s: float,
        est_dist_m: Optional[float],
        est_bearing_rad: Optional[float],
    ) -> ControlCommand:
        dt = max(1e-3, float(dt))
        self.state_elapsed_s += dt

        # Theo dõi rớt Offboard ngoài ý muốn trong pha đang bay
        if self.state in ("TAKEOFF", "SEARCH", "FOLLOW", "LOST_HOLD", "LOST_SCAN") and not is_offboard:
            self.offboard_dropped_unintentionally = True

        if self.state == "WARMUP":
            self.x0, self.y0, self.hdg0 = x_ned, y_ned, heading_rad
            if status_ok and lpos_ok and self.state_elapsed_s >= 1.5:
                self._transition("ARM_OFFBOARD")
            return ControlCommand(
                mode="POSITION",
                state=self.state,
                pos_x=self.x0,
                pos_y=self.y0,
                pos_z=self.target_z,
                pos_yaw=self.hdg0,
            )

        if self.state == "ARM_OFFBOARD":
            self.arm_retry_timer += dt
            req_arm = False
            req_off = False
            if self.arm_retry_timer >= 0.5 or self.state_elapsed_s <= dt * 1.5:
                self.arm_retry_timer = 0.0
                req_off = not is_offboard
                req_arm = not is_armed
            if is_armed and is_offboard:
                self.takeoff_settled_s = 0.0
                self._transition("TAKEOFF")
            return ControlCommand(
                mode="POSITION",
                state=self.state,
                pos_x=self.x0,
                pos_y=self.y0,
                pos_z=self.target_z,
                pos_yaw=self.hdg0,
                request_arm=req_arm,
                request_offboard=req_off,
            )

        if self.state == "TAKEOFF":
            # Chỉ chuyển pha khi đạt thực sự |z - target_z| <= takeoff_tol_m và giữ ổn định >= takeoff_settle_s
            if abs(z_ned - self.target_z) <= self.takeoff_tol_m:
                self.takeoff_settled_s += dt
            else:
                self.takeoff_settled_s = 0.0

            if self.takeoff_settled_s >= self.takeoff_settle_s:
                self.takeoff_reached_alt_m = -z_ned
                self.confirm_streak = 0
                self._transition("SEARCH")
            elif self.state_elapsed_s >= self.takeoff_max_wait_s:
                # An toàn: không ép nhảy vào FOLLOW khi chưa lên nổi độ cao
                self._transition("LAND")

            return ControlCommand(
                mode="POSITION",
                state=self.state,
                pos_x=self.x0,
                pos_y=self.y0,
                pos_z=self.target_z,
                pos_yaw=self.hdg0,
            )

        # Tính giữ độ cao cho các pha velocity control
        vz_cmd = self.pid_vz.step(self.target_z - z_ned, dt)

        if self.state == "SEARCH":
            if has_valid_obs and obs_age_s <= self.decay_start_s:
                self.confirm_streak += 1
            else:
                self.confirm_streak = 0

            if self.confirm_streak >= self.lock_confirm_frames:
                self._transition("FOLLOW")
            elif self.state_elapsed_s >= self.search_timeout_s:
                self._transition("LAND")
            return ControlCommand(mode="VELOCITY", state=self.state, vx_body=0.0, vz_ned=vz_cmd, yaw_rate=0.0)

        if self.state in ("FOLLOW", "LOST_HOLD", "LOST_SCAN"):
            self.mission_active_s += dt
            if self.mission_active_s >= self.mission_follow_s:
                self._transition("LAND")
                return ControlCommand(mode="LAND", state=self.state, request_land=True)

            # Quan sát tươi mới hợp lệ
            if has_valid_obs and obs_age_s <= self.decay_start_s and est_dist_m is not None and est_bearing_rad is not None:
                if self.state in ("LOST_HOLD", "LOST_SCAN"):
                    self.recovered_from_loss = True
                    self._transition("FOLLOW")

                d_filt = self.ema_dist.update(est_dist_m)
                b_filt = self.ema_bearing.update(est_bearing_rad)
                dist_err = d_filt - self.target_distance_m
                vx = self.pid_vx.step(dist_err, dt)
                yr = self.pid_yaw.step(b_filt, dt)
                self.last_vx_cmd = vx
                self.last_yaw_rate_cmd = yr
                self.lost_anchor_heading = heading_rad
                return ControlCommand(
                    mode="VELOCITY",
                    state=self.state,
                    vx_body=vx,
                    vz_ned=vz_cmd,
                    yaw_rate=yr,
                    decay_factor=1.0,
                    dist_filt_m=d_filt,
                    bearing_filt_rad=b_filt,
                )

            # Mất tín hiệu ngắn (0.2s < obs_age <= 1.0s): giảm tốc mượt về 0 thay vì bay mù
            if obs_age_s <= self.obs_timeout_s and self.state == "FOLLOW":
                span = max(1e-3, self.obs_timeout_s - self.decay_start_s)
                gamma = max(0.0, min(1.0, (self.obs_timeout_s - obs_age_s) / span))
                vx = self.last_vx_cmd * gamma
                yr = self.last_yaw_rate_cmd * gamma
                return ControlCommand(
                    mode="VELOCITY",
                    state=self.state,
                    vx_body=vx,
                    vz_ned=vz_cmd,
                    yaw_rate=yr,
                    decay_factor=gamma,
                    dist_filt_m=self.ema_dist.value or 0.0,
                    bearing_filt_rad=self.ema_bearing.value or 0.0,
                )

            # Mất tín hiệu > 10.0s -> LAND an toàn
            if obs_age_s > self.max_lost_s:
                self._transition("LAND")
                return ControlCommand(mode="LAND", state=self.state, request_land=True)

            # Mất tín hiệu > 3.0s -> LOST_SCAN quét yaw chậm +/-25 deg quanh hướng cuối
            if obs_age_s > self.scan_start_s:
                if self.state != "LOST_SCAN":
                    self.entered_lost_scan = True
                    self._transition("LOST_SCAN")
                omega = 2.0 * math.pi / max(1.0, self.scan_period_s)
                desired_hdg = self.lost_anchor_heading + self.scan_amp_rad * math.sin(omega * self.state_elapsed_s)
                # Sai số góc chuẩn hóa về [-pi, pi]
                hdg_err = math.atan2(math.sin(desired_hdg - heading_rad), math.cos(desired_hdg - heading_rad))
                yr = max(-0.45, min(0.45, 0.9 * hdg_err))
                return ControlCommand(
                    mode="VELOCITY",
                    state=self.state,
                    vx_body=0.0,
                    vz_ned=vz_cmd,
                    yaw_rate=yr,
                    decay_factor=0.0,
                )

            # Mất tín hiệu (1.0s < obs_age <= 3.0s) -> LOST_HOLD treo tại chỗ
            if self.state != "LOST_HOLD":
                self.entered_lost_hold = True
                self.lost_anchor_heading = heading_rad
                self._transition("LOST_HOLD")
            return ControlCommand(
                mode="VELOCITY",
                state=self.state,
                vx_body=0.0,
                vz_ned=vz_cmd,
                yaw_rate=0.0,
                decay_factor=0.0,
            )

        if self.state == "LAND":
            req_land = (self.state_elapsed_s <= dt * 1.5) or (int(self.state_elapsed_s / dt) % 20 == 0 and is_armed)
            if (not is_armed and self.state_elapsed_s >= 1.0) or self.state_elapsed_s >= 18.0:
                self._transition("DONE")
            return ControlCommand(mode="LAND", state=self.state, request_land=req_land)

        return ControlCommand(mode="NONE", state="DONE")
