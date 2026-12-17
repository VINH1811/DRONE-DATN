"""Unit tests cho toàn bộ lõi thuật toán ĐT1: 3D Geometry + IMU, IPC, PID, FSM, VisDrone Converter, MOT Ignore Filter & Notebook."""
import ast
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.control.geometry import (
    CameraIntrinsics,
    pixel_to_ground_estimate,
    project_world_enu_to_pixel,
    quat_to_euler_frd_ned,
    synthesize_gt_bbox,
)
from src.control.pid import PIDController
from src.control.state_machine import FollowStateMachine
from src.ipc.shm_ring import compute_e2e_latency_ms, read_shm_frame, write_shm_frame
from src.training.prepare_visdrone_person import mask_ignored_regions, parse_visdrone_det_annotation


class TestGeometry3D(unittest.TestCase):
    def setUp(self):
        self.cam = CameraIntrinsics(width=1280, height=960, hfov_rad=1.74, mount_pitch_deg=35.0, mount_xyz_frd=(0.0, 0.0, 0.0))

    def test_imu_pitch_roll_invariance(self):
        """Chiếu 1 điểm cách drone 5.0m về phía Đông ở độ cao 4.0m: dù drone chúi mũi -8° và nghiêng +4°, ước lượng khoảng cách vẫn ~5.0m."""
        drone_ned = (0.0, 0.0, -4.0)
        yaw_east = math.pi / 2.0  # Facing East (+X ENU = +Y NED)
        target_foot_enu = (5.0, 0.0, 0.0)

        for roll_deg, pitch_deg in [(0.0, 0.0), (0.0, -8.0), (4.0, -6.0), (-5.0, 5.0)]:
            r_rad, p_rad = math.radians(roll_deg), math.radians(pitch_deg)
            proj = project_world_enu_to_pixel(target_foot_enu, drone_ned, r_rad, p_rad, yaw_east, self.cam)
            self.assertIsNotNone(proj)
            u, v, _ = proj
            est = pixel_to_ground_estimate(u, v, alt_agl_m=4.0, roll_rad=r_rad, pitch_rad=p_rad, cam=self.cam)
            self.assertTrue(est.valid)
            self.assertAlmostEqual(est.distance_m, 5.0, delta=0.05)
            self.assertAlmostEqual(est.bearing_rad, 0.0, delta=0.02)

    def test_canopy_3d_occlusion(self):
        """Kiểm tra mái che 3D [5.5..7.3, 5.8..8.2, 2.05..2.35] che khuất actor dưới góc nhìn nghiêng 35° và hiện lại khi thoát bóng."""
        occluders = [{"name": "canopy", "min_xyz": [5.5, 5.8, 2.05], "max_xyz": [7.3, 8.2, 2.35]}]
        drone_ned = (7.0, 9.5, -4.0)
        yaw_west = -math.pi / 2.0

        # Actor trong vùng bóng che mái (x_enu=5.2, y_enu=7.0, z=1.0) -> bị che khuất cả đầu lẫn thân
        occ_bbox = synthesize_gt_bbox((5.2, 7.0, 1.0), drone_ned, 0.0, 0.0, yaw_west, self.cam, occluder_boxes=occluders)
        self.assertIsNone(occ_bbox)

        # Actor đã bước ra khỏi vùng bóng che (x_enu=2.0, y_enu=7.0, z=1.0) -> nhìn thấy lại
        vis_bbox = synthesize_gt_bbox((2.0, 7.0, 1.0), drone_ned, 0.0, 0.0, yaw_west, self.cam, occluder_boxes=occluders)
        self.assertIsNotNone(vis_bbox)
        self.assertGreater(vis_bbox["bh"], 40.0)

    def test_quat_identity(self):
        r, p, y = quat_to_euler_frd_ned([1.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(r, 0.0, places=6)
        self.assertAlmostEqual(p, 0.0, places=6)
        self.assertAlmostEqual(y, 0.0, places=6)


class TestIPCAndFSM(unittest.TestCase):
    def test_shm_roundtrip_and_non_negative_e2e(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "frame.bin"
            rgb = np.full((64, 80, 3), 123, dtype=np.uint8)
            t_cap = write_shm_frame(p, seq=7, width=80, height=64, rgb_bytes=rgb.tobytes())
            fr = read_shm_frame(p, last_seq=6)
            self.assertIsNotNone(fr)
            self.assertEqual(fr.seq, 7)
            self.assertEqual(fr.t_capture_ns, t_cap)
            self.assertEqual(int(fr.rgb[0, 0, 0]), 123)
            self.assertIsNone(read_shm_frame(p, last_seq=7))
            self.assertGreaterEqual(compute_e2e_latency_ms(t_cap), 0.0)

    def test_fsm_full_lifecycle(self):
        cfg = yaml.safe_load((ROOT / "configs/follow_closedloop.yaml").read_text(encoding="utf-8"))
        fsm = FollowStateMachine(cfg["flight"], cfg["controller"])

        # 1. WARMUP -> ARM_OFFBOARD -> TAKEOFF
        for _ in range(35):
            cmd = fsm.step(0.05, True, True, False, False, 0, 0, 0, 0, False, 999.0, None, None)
        self.assertEqual(fsm.state, "ARM_OFFBOARD")

        cmd = fsm.step(0.05, True, True, True, True, 0, 0, -0.1, 0, False, 999.0, None, None)
        self.assertEqual(fsm.state, "TAKEOFF")

        # 2. Chưa lên tới 4.0m (mới 0.5m) -> tuyệt đối không nhảy sang SEARCH/FOLLOW
        for _ in range(40):
            cmd = fsm.step(0.05, True, True, True, True, 0, 0, -0.5, 0, True, 0.05, 5.0, 0.0)
        self.assertEqual(fsm.state, "TAKEOFF")

        # 3. Đạt 4.0m ổn định 0.5s -> SEARCH -> 3 khung hợp lệ -> FOLLOW
        for _ in range(12):
            cmd = fsm.step(0.05, True, True, True, True, 0, 0, -4.0, 0, True, 0.05, 5.5, 0.1)
        self.assertEqual(fsm.state, "SEARCH")
        for _ in range(3):
            cmd = fsm.step(0.05, True, True, True, True, 0, 0, -4.0, 0, True, 0.05, 5.5, 0.1)
        self.assertEqual(fsm.state, "FOLLOW")

        # 4. Bám mục tiêu cách 6.0m (> 4.5m) -> vx > 0
        cmd_follow = fsm.step(0.05, True, True, True, True, 0, 0, -4.0, 0, True, 0.05, 6.0, 0.0)
        self.assertGreater(cmd_follow.vx_body, 0.2)

        # 5. Mất tín hiệu 0.6s (trong [0.2, 1.0]) -> giảm tốc mượt (decay_factor = 0.5)
        cmd_decay = fsm.step(0.05, True, True, True, True, 0, 0, -4.0, 0, False, 0.60, None, None)
        self.assertEqual(fsm.state, "FOLLOW")
        self.assertAlmostEqual(cmd_decay.decay_factor, 0.5, delta=0.02)
        self.assertLess(cmd_decay.vx_body, cmd_follow.vx_body)

        # 6. Mất tín hiệu 1.5s -> LOST_HOLD (vx=0, yr=0)
        cmd_hold = fsm.step(0.05, True, True, True, True, 0, 0, -4.0, 0, False, 1.5, None, None)
        self.assertEqual(fsm.state, "LOST_HOLD")
        self.assertEqual(cmd_hold.vx_body, 0.0)
        self.assertEqual(cmd_hold.yaw_rate, 0.0)

        # 7. Mất tín hiệu 3.5s -> LOST_SCAN (xoay yaw tìm)
        for _ in range(10):
            cmd_scan = fsm.step(0.05, True, True, True, True, 0, 0, -4.0, 0, False, 3.5, None, None)
        self.assertEqual(fsm.state, "LOST_SCAN")
        self.assertNotEqual(cmd_scan.yaw_rate, 0.0)

        # 8. Thấy lại mục tiêu -> trở về FOLLOW
        cmd_rec = fsm.step(0.05, True, True, True, True, 0, 0, -4.0, 0, True, 0.05, 4.6, 0.0)
        self.assertEqual(fsm.state, "FOLLOW")
        self.assertTrue(fsm.recovered_from_loss)


class TestVisDroneTrainingAndEval(unittest.TestCase):
    def test_visdrone_2class_converter_and_masking(self):
        with tempfile.TemporaryDirectory() as td:
            ann = Path(td) / "sample.txt"
            ann.write_text(
                "\n".join(
                    [
                        "10,20,30,60,1,1,0,0",   # pedestrian -> class 0
                        "100,50,25,40,1,2,0,0",  # people -> class 1
                        "200,100,80,50,1,4,0,0", # car -> skip
                        "300,10,40,40,0,1,0,0",  # score=0 -> skip
                        "5,5,20,20,0,0,0,0",     # ignored region -> mask
                    ]
                ),
                encoding="utf-8",
            )
            lines, ign, stats = parse_visdrone_det_annotation(ann, img_w=400, img_h=200)
            self.assertEqual(len(lines), 2)
            self.assertTrue(lines[0].startswith("0 "))
            self.assertTrue(lines[1].startswith("1 "))
            self.assertEqual(stats["pedestrian"], 1)
            self.assertEqual(stats["people"], 1)
            self.assertEqual(len(ign), 1)

            img = np.zeros((200, 400, 3), dtype=np.uint8)
            masked = mask_ignored_regions(img, ign)
            self.assertEqual(tuple(masked[10, 10]), (114, 114, 114))
            self.assertEqual(tuple(masked[100, 100]), (0, 0, 0))

    def test_mot_ignore_region_filter(self):
        from src.eval.eval_visdrone_mot import filter_predictions_in_ignore

        gt_boxes = [[10.0, 10.0, 20.0, 40.0]]
        ignore_boxes = [[100.0, 100.0, 50.0, 60.0]]  # vùng people/ignored_region
        preds = [
            (1, [11.0, 11.0, 20.0, 40.0]),    # khớp GT pedestrian -> giữ
            (2, [105.0, 105.0, 30.0, 40.0]),  # nằm trọn trong ignore -> loại (không phạt FP)
            (3, [300.0, 300.0, 20.0, 40.0]),  # FP thật ngoài vùng ignore -> giữ
        ]
        kept = filter_predictions_in_ignore(gt_boxes, preds, ignore_boxes)
        kept_ids = [it[0] for it in kept]
        self.assertEqual(kept_ids, [1, 3])

    def test_colab_kaggle_notebook_valid_syntax(self):
        nb_path = ROOT / "notebooks/train_yolo11s_visdrone_person.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(nb["cells"]), 5)
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                cleaned = "\n".join(
                    line for line in "".join(cell["source"]).splitlines() if not line.strip().startswith("!")
                )
                ast.parse(cleaned, filename=f"cell_{idx}")


if __name__ == "__main__":
    unittest.main()
