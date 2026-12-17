#!/usr/bin/env python3
"""
ROS 2 Jazzy Offboard Control Node (Python 3.12 hệ thống) cho ĐT1 Drone Bám Người:
- Nhận ảnh trực tiếp từ camera Gazebo 3D, gắn monotonic timestamp t_capture_ns và ghi zero-copy sang /dev/shm
- Đọc VehicleStatus, VehicleLocalPosition, VehicleAttitude (IMU quaternion) từ PX4 uXRCE-DDS
- Đọc vị trí thật của actor từ Gazebo (dynamic_pose/info) để chạy chế độ --source gt và log sai số d_true_m
- Chiếu tia 3D bù góc nghiêng IMU -> ước lượng khoảng cách mét -> Máy trạng thái hướng sự kiện + PID -> PX4 20 Hz
"""
from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
import rclpy
from rclpy.node import Node as RosNode
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleAttitude,
    VehicleCommand,
    VehicleLocalPosition,
    VehicleStatus,
)
from gz.transport13 import Node as GzNode
from gz.msgs10.clock_pb2 import Clock as GzClock
from gz.msgs10.image_pb2 import Image as GzImage
from gz.msgs10.pose_v_pb2 import Pose_V as GzPoseV

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.control.geometry import (
    CameraIntrinsics,
    pixel_to_ground_estimate,
    quat_to_euler_frd_ned,
    synthesize_gt_bbox,
)
from src.control.state_machine import FollowStateMachine
from src.ipc.shm_ring import compute_e2e_latency_ms, write_shm_frame, write_shm_state


class PX4PersonFollowNode(RosNode):
    def __init__(self, cfg: Dict, source: str = "yolo", run_tag: str = "closedloop"):
        super().__init__("dt1_px4_person_follow")
        self.cfg = cfg
        self.source = source
        self.run_tag = run_tag
        self.root = ROOT

        sim_cfg = cfg["simulation"]
        cam_cfg = cfg["camera"]
        ipc_cfg = cfg["ipc"]
        flt_cfg = cfg["flight"]
        ctl_cfg = cfg["controller"]

        self.world_name = sim_cfg["world_name"]
        self.model_name = sim_cfg["model_name"]
        self.target_actor_name = sim_cfg["target_actor_name"]
        self.occluder_boxes = sim_cfg.get("occluder_boxes", [])
        self.actor_waypoints = sim_cfg.get("actor_waypoints", [])
        self.sim_time_s: float = -1.0

        self.cam = CameraIntrinsics(
            width=int(cam_cfg["width"]),
            height=int(cam_cfg["height"]),
            hfov_rad=float(cam_cfg["hfov_rad"]),
            mount_pitch_deg=float(cam_cfg["mount_pitch_deg"]),
            mount_xyz_frd=(
                float(cam_cfg["mount_xyz_m"][0]),
                float(cam_cfg["mount_xyz_m"][1]),
                -float(cam_cfg["mount_xyz_m"][2]),  # SDF Z-up -> FRD Z-down
            ),
        )
        self.shm_min_interval_s = 1.0 / max(1.0, float(cam_cfg.get("shm_max_fps", 20.0)))
        self.shm_frame_path = Path(ipc_cfg["shm_frame_path"])
        self.shm_state_path = Path(ipc_cfg["shm_state_path"])
        self.min_alt_agl_m = float(flt_cfg.get("min_alt_agl_m", 0.5))

        self.fsm = FollowStateMachine(flt_cfg, ctl_cfg)

        qos_px4 = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.ocm_pub = self.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", qos_px4)
        self.sp_pub = self.create_publisher(TrajectorySetpoint, "/fmu/in/trajectory_setpoint", qos_px4)
        self.cmd_pub = self.create_publisher(VehicleCommand, "/fmu/in/vehicle_command", qos_px4)

        for topic in ("/fmu/out/vehicle_status_v4", "/fmu/out/vehicle_status"):
            self.create_subscription(VehicleStatus, topic, self.status_cb, qos_px4)
        for topic in ("/fmu/out/vehicle_local_position_v1", "/fmu/out/vehicle_local_position"):
            self.create_subscription(VehicleLocalPosition, topic, self.lpos_cb, qos_px4)
        for topic in ("/fmu/out/vehicle_attitude", "/fmu/out/vehicle_attitude_v1"):
            self.create_subscription(VehicleAttitude, topic, self.att_cb, qos_px4)

        # Trạng thái thực từ PX4
        self.status_ok = False
        self.lpos_ok = False
        self.nav_state = 0
        self.arming_state = 0
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.heading = 0.0
        self.roll = 0.0
        self.pitch = 0.0

        # Trạng thái camera & actor Gazebo
        self.lock = threading.Lock()
        self.frame_seq = 0
        self.last_shm_write_s = 0.0
        self.actor_enu: Optional[Tuple[float, float, float]] = None
        self.actor_pose_ns: int = 0

        # Quan sát mới nhất từ YOLO UDP hoặc GT projector
        self.latest_obs: Optional[Dict] = None
        self.last_obs_capture_ns: int = 0

        # UDP socket nhận kết quả từ AI Worker
        self.udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp_sock.bind((ipc_cfg["udp_host"], int(ipc_cfg["udp_port"])))
        self.udp_sock.setblocking(False)

        # Gazebo transport subscribers
        self.gz_node = GzNode()
        cam_topic = f"/world/{self.world_name}/model/{self.model_name}/link/camera_link/sensor/camera/image"
        ok_cam = self.gz_node.subscribe(GzImage, cam_topic, self.gz_image_cb)
        self.get_logger().info(f"Đăng ký camera Gazebo ({ok_cam}): {cam_topic}")

        for pose_topic in (f"/world/{self.world_name}/dynamic_pose/info", f"/world/{self.world_name}/pose/info"):
            ok_p = self.gz_node.subscribe(GzPoseV, pose_topic, self.gz_pose_cb)
            self.get_logger().info(f"Đăng ký pose Gazebo ({ok_p}): {pose_topic}")
        clock_topic = f"/world/{self.world_name}/clock"
        ok_clk = self.gz_node.subscribe(GzClock, clock_topic, self.gz_clock_cb)
        self.get_logger().info(f"Đăng ký clock Gazebo ({ok_clk}): {clock_topic}")

        self.hb_period_s = 1.0 / max(1.0, float(flt_cfg["heartbeat_hz"]))
        self.hb_times = []
        self.telemetry = []
        self.total_ticks = 0
        self.finished = False
        self.last_tick_ns = time.perf_counter_ns()
        self.timer = self.create_timer(self.hb_period_s, self.control_loop)

    def status_cb(self, msg: VehicleStatus):
        self.status_ok = True
        self.nav_state = int(msg.nav_state)
        self.arming_state = int(msg.arming_state)

    def lpos_cb(self, msg: VehicleLocalPosition):
        self.lpos_ok = True
        self.x = float(msg.x)
        self.y = float(msg.y)
        self.z = float(msg.z)
        if not math.isnan(msg.heading):
            self.heading = float(msg.heading)

    def att_cb(self, msg: VehicleAttitude):
        roll, pitch, _ = quat_to_euler_frd_ned(msg.q)
        if not (math.isnan(roll) or math.isnan(pitch)):
            self.roll = roll
            self.pitch = pitch

    def gz_clock_cb(self, msg: GzClock):
        sim_t = float(msg.sim.sec) + float(msg.sim.nsec) * 1e-9
        now_ns = time.perf_counter_ns()
        with self.lock:
            self.sim_time_s = sim_t
            if self.actor_waypoints and self.actor_pose_ns == 0:
                pass
            if self.actor_waypoints:
                pos = self._interp_actor_waypoint(sim_t)
                if pos is not None:
                    self.actor_enu = pos
                    self.actor_pose_ns = now_ns

    def _interp_actor_waypoint(self, sim_t: float) -> Optional[Tuple[float, float, float]]:
        wps = self.actor_waypoints
        if len(wps) < 2:
            return None
        period = float(wps[-1][0])
        if period <= 0:
            return None
        t = sim_t % period
        for i in range(len(wps) - 1):
            t0, x0, y0, z0 = map(float, wps[i])
            t1, x1, y1, z1 = map(float, wps[i + 1])
            if t0 <= t <= t1:
                a = (t - t0) / max(1e-6, t1 - t0)
                return (x0 + a * (x1 - x0), y0 + a * (y1 - y0), z0 + a * (z1 - z0))
        return (float(wps[0][1]), float(wps[0][2]), float(wps[0][3]))

    def gz_pose_cb(self, msg: GzPoseV):
        now_ns = time.perf_counter_ns()
        for p in msg.pose:
            if p.name == self.target_actor_name:
                with self.lock:
                    self.actor_enu = (float(p.position.x), float(p.position.y), float(p.position.z))
                    self.actor_pose_ns = now_ns
                break

    def gz_image_cb(self, msg: GzImage):
        t_cap_ns = time.perf_counter_ns()
        now_s = t_cap_ns * 1e-9
        if now_s - self.last_shm_write_s < self.shm_min_interval_s:
            return
        if len(msg.data) != msg.width * msg.height * 3:
            return
        self.frame_seq += 1
        self.last_shm_write_s = now_s
        try:
            write_shm_frame(self.shm_frame_path, self.frame_seq, msg.width, msg.height, msg.data, t_capture_ns=t_cap_ns)
        except OSError:
            pass

    def poll_yolo_udp(self):
        while True:
            try:
                data, _ = self.udp_sock.recvfrom(8192)
                obs = json.loads(data.decode("utf-8"))
                if obs.get("detected"):
                    self.latest_obs = obs
                    self.last_obs_capture_ns = int(obs.get("t_capture_ns", time.perf_counter_ns()))
            except BlockingIOError:
                break
            except Exception:
                break

    def update_gt_observation(self, t_now_ns: int):
        with self.lock:
            actor = self.actor_enu
            pose_ns = self.actor_pose_ns
        if actor is None:
            return
        bbox = synthesize_gt_bbox(
            actor_pelvis_enu=actor,
            drone_ned=(self.x, self.y, self.z),
            roll_rad=self.roll,
            pitch_rad=self.pitch,
            yaw_ned_rad=self.heading,
            cam=self.cam,
            occluder_boxes=self.occluder_boxes,
        )
        if bbox is not None:
            bbox["detected"] = True
            bbox["track_id"] = 1
            bbox["conf"] = 1.0
            bbox["t_capture_ns"] = pose_ns if pose_ns > 0 else t_now_ns
            self.latest_obs = bbox
            self.last_obs_capture_ns = bbox["t_capture_ns"]

    def send_cmd(self, command: int, p1: float = 0.0, p2: float = 0.0):
        msg = VehicleCommand()
        msg.command = int(command)
        msg.param1 = float(p1)
        msg.param2 = float(p2)
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.cmd_pub.publish(msg)

    def pub_pos(self, x: float, y: float, z: float, yaw: float, now_us: int):
        ocm = OffboardControlMode()
        ocm.position = True
        ocm.velocity = False
        ocm.timestamp = now_us
        self.ocm_pub.publish(ocm)

        sp = TrajectorySetpoint()
        sp.position = [float(x), float(y), float(z)]
        sp.velocity = [math.nan, math.nan, math.nan]
        sp.acceleration = [math.nan, math.nan, math.nan]
        sp.yaw = float(yaw)
        sp.yawspeed = math.nan
        sp.timestamp = now_us
        self.sp_pub.publish(sp)

    def pub_vel(self, vn: float, ve: float, vd: float, yawspeed: float, now_us: int):
        ocm = OffboardControlMode()
        ocm.position = False
        ocm.velocity = True
        ocm.timestamp = now_us
        self.ocm_pub.publish(ocm)

        sp = TrajectorySetpoint()
        sp.position = [math.nan, math.nan, math.nan]
        sp.velocity = [float(vn), float(ve), float(vd)]
        sp.acceleration = [math.nan, math.nan, math.nan]
        sp.yaw = math.nan
        sp.yawspeed = float(yawspeed)
        sp.timestamp = now_us
        self.sp_pub.publish(sp)

    def control_loop(self):
        # Đọc quan sát TRƯỚC khi lấy mốc thời gian t_now_ns để đảm bảo e2e_latency_ms luôn >= 0
        if self.source == "yolo":
            self.poll_yolo_udp()
        t_now_ns = time.perf_counter_ns()
        if self.source == "gt":
            self.update_gt_observation(t_now_ns)

        dt = max(1e-3, (t_now_ns - self.last_tick_ns) * 1e-9)
        self.last_tick_ns = t_now_ns
        now_s = t_now_ns * 1e-9
        self.hb_times.append(now_s)
        now_us = int(self.get_clock().now().nanoseconds / 1000)
        self.total_ticks += 1

        is_armed = self.arming_state == VehicleStatus.ARMING_STATE_ARMED
        is_offboard = self.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD

        if self.last_obs_capture_ns > 0 and self.latest_obs is not None:
            e2e_ms = compute_e2e_latency_ms(self.last_obs_capture_ns, t_now_ns)
            obs_age_s = e2e_ms / 1000.0
            est = pixel_to_ground_estimate(
                u_px=float(self.latest_obs["cx"]),
                v_foot_px=float(self.latest_obs["y2"]),
                alt_agl_m=-self.z,
                roll_rad=self.roll,
                pitch_rad=self.pitch,
                cam=self.cam,
                min_alt_agl_m=self.min_alt_agl_m,
            )
            has_valid_obs = est.valid
            est_dist = est.distance_m if est.valid else None
            est_bearing = est.bearing_rad if est.valid else None
        else:
            e2e_ms = 9999.0
            obs_age_s = 999.0
            has_valid_obs = False
            est_dist = None
            est_bearing = None

        prev_state = self.fsm.state
        cmd = self.fsm.step(
            dt=dt,
            status_ok=self.status_ok,
            lpos_ok=self.lpos_ok,
            is_armed=is_armed,
            is_offboard=is_offboard,
            x_ned=self.x,
            y_ned=self.y,
            z_ned=self.z,
            heading_rad=self.heading,
            has_valid_obs=has_valid_obs,
            obs_age_s=obs_age_s,
            est_dist_m=est_dist,
            est_bearing_rad=est_bearing,
        )
        if cmd.state != prev_state:
            self.get_logger().info(
                f"[FSM] {prev_state} -> {cmd.state} | alt={-self.z:.2f}m | e2e={e2e_ms:.1f}ms | d_est={est_dist or -1:.2f}m"
            )

        if cmd.request_offboard:
            self.send_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
        if cmd.request_arm:
            self.send_cmd(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0, 0.0)
        if cmd.request_land:
            self.send_cmd(VehicleCommand.VEHICLE_CMD_NAV_LAND)

        if cmd.mode == "POSITION":
            self.pub_pos(cmd.pos_x, cmd.pos_y, cmd.pos_z, cmd.pos_yaw, now_us)
        elif cmd.mode == "VELOCITY":
            vn = cmd.vx_body * math.cos(self.heading)
            ve = cmd.vx_body * math.sin(self.heading)
            self.pub_vel(vn, ve, cmd.vz_ned, cmd.yaw_rate, now_us)

        # Tính khoảng cách ngang thực tế d_true_m (so sánh với d_est_m)
        with self.lock:
            actor = self.actor_enu
        if actor is not None:
            # Drone NED (N=x, E=y) <-> Gazebo ENU (E=actor[0], N=actor[1])
            d_true_m = math.hypot(actor[1] - self.x, actor[0] - self.y)
        else:
            d_true_m = -1.0

        dts = np.diff(self.hb_times[-40:]) if len(self.hb_times) > 2 else np.array([self.hb_period_s])
        hb_hz = float(1.0 / np.mean(dts)) if np.mean(dts) > 0 else 20.0

        write_shm_state(
            self.shm_state_path,
            {
                "state": cmd.state,
                "alt_m": round(-self.z, 2),
                "hdg_deg": round(math.degrees(self.heading), 1),
                "pitch_deg": round(math.degrees(self.pitch), 1),
                "vx_cmd": round(cmd.vx_body, 2),
                "yaw_rate_cmd": round(cmd.yaw_rate, 3),
                "d_est_m": round(cmd.dist_filt_m, 2),
                "d_true_m": round(d_true_m, 2),
                "e2e_ms": round(min(e2e_ms, 9999.0), 1),
                "hb_hz": round(hb_hz, 2),
                "stop": cmd.state == "DONE",
            },
        )

        self.telemetry.append(
            {
                "tick": self.total_ticks,
                "wall_time_s": round(now_s - self.hb_times[0], 4),
                "state": cmd.state,
                "armed": int(is_armed),
                "offboard": int(is_offboard),
                "x_ned_m": round(self.x, 4),
                "y_ned_m": round(self.y, 4),
                "altitude_m": round(-self.z, 4),
                "heading_deg": round(math.degrees(self.heading), 2),
                "pitch_deg": round(math.degrees(self.pitch), 2),
                "e2e_latency_ms": round(min(e2e_ms, 9999.0), 2),
                "d_est_m": round(est_dist if est_dist is not None else -1.0, 3),
                "d_filt_m": round(cmd.dist_filt_m, 3),
                "d_true_m": round(d_true_m, 3),
                "bearing_deg": round(math.degrees(cmd.bearing_filt_rad), 2),
                "vx_cmd": round(cmd.vx_body, 3),
                "vz_cmd": round(cmd.vz_ned, 3),
                "yaw_rate_cmd": round(cmd.yaw_rate, 4),
                "decay_factor": round(cmd.decay_factor, 3),
            }
        )

        if self.total_ticks % 20 == 1:
            self.get_logger().info(
                f"[{cmd.state}] alt={-self.z:.2f}m pos=({self.x:+.2f},{self.y:+.2f}) "
                f"d_est={cmd.dist_filt_m:.2f}m d_true={d_true_m:.2f}m e2e={min(e2e_ms,9999):.1f}ms "
                f"vx={cmd.vx_body:+.2f} yr={cmd.yaw_rate:+.2f}"
            )

        if cmd.state == "DONE":
            self.finish()

    def finish(self):
        if self.finished:
            return
        self.finished = True
        write_shm_state(self.shm_state_path, {"stop": True})

        out_dir = self.root / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / f"{self.run_tag}_telemetry.csv"
        df = pd.DataFrame(self.telemetry)
        df.to_csv(csv_path, index=False)

        dts = np.diff(self.hb_times)
        hb_hz = float(1.0 / np.mean(dts)) if len(dts) > 0 else 0.0
        follow_df = df[(df["state"] == "FOLLOW") & (df["e2e_latency_ms"] < 9000.0)]
        valid_dist = follow_df[(follow_df["d_est_m"] > 0) & (follow_df["d_true_m"] > 0)]
        dist_mae = float(np.mean(np.abs(valid_dist["d_est_m"] - valid_dist["d_true_m"]))) if not valid_dist.empty else -1.0
        target_d = float(self.cfg["flight"]["target_distance_m"])
        track_err = float(np.mean(np.abs(valid_dist["d_true_m"] - target_d))) if not valid_dist.empty else -1.0

        e2e_vals = follow_df["e2e_latency_ms"].to_numpy() if not follow_df.empty else np.array([0.0])
        summary = {
            "source": self.source,
            "total_ticks": int(self.total_ticks),
            "flight_duration_s": round(float(self.hb_times[-1] - self.hb_times[0]), 2) if len(self.hb_times) > 1 else 0.0,
            "measured_heartbeat_hz": round(hb_hz, 2),
            "heartbeat_dt_p50_ms": round(float(np.percentile(dts * 1000.0, 50)), 2) if len(dts) > 0 else 0.0,
            "heartbeat_dt_p95_ms": round(float(np.percentile(dts * 1000.0, 95)), 2) if len(dts) > 0 else 0.0,
            "takeoff_reached_alt_m": round(float(self.fsm.takeoff_reached_alt_m), 2),
            "e2e_latency_min_ms": round(float(np.min(e2e_vals)), 2),
            "e2e_latency_p50_ms": round(float(np.percentile(e2e_vals, 50)), 2),
            "e2e_latency_p95_ms": round(float(np.percentile(e2e_vals, 95)), 2),
            "dist_estimation_mae_m": round(dist_mae, 3),
            "dist_tracking_mae_m": round(track_err, 3),
            "entered_lost_hold": bool(self.fsm.entered_lost_hold),
            "entered_lost_scan": bool(self.fsm.entered_lost_scan),
            "recovered_from_loss": bool(self.fsm.recovered_from_loss),
            "offboard_dropped_unintentionally": bool(self.fsm.offboard_dropped_unintentionally),
            "telemetry_csv": str(csv_path),
        }
        summary_path = out_dir / f"{self.run_tag}_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        self.get_logger().info(f"TỔNG KẾT [{self.run_tag}]: {json.dumps(summary, ensure_ascii=False)}")


def main():
    parser = argparse.ArgumentParser(description="DT1 ROS 2 PX4 Offboard Person-Following Node")
    parser.add_argument("--config", default="configs/follow_closedloop.yaml")
    parser.add_argument("--source", choices=("gt", "yolo"), default="yolo")
    parser.add_argument("--run-tag", default=None)
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    run_tag = args.run_tag or f"closedloop_{args.source}"
    Path(cfg["ipc"]["shm_frame_path"]).unlink(missing_ok=True)
    Path(cfg["ipc"]["shm_state_path"]).unlink(missing_ok=True)

    rclpy.init()
    node = PX4PersonFollowNode(cfg=cfg, source=args.source, run_tag=run_tag)
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        if not node.finished:
            node.finish()
        node.udp_sock.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
