"""Regression tests on sensor logic and real, newly simulated scenes. No recordings required."""

import hashlib
import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from controller import Controller
from evaluation import trial
from fetch_models import MODELS, SOURCES
from gripper import HOLD, OPEN, RATED_APERTURE_SPEED, SLIDE_ACCEL, SLIDE_SPEED, Slide
from kinematics import LibraryIK
from motion import Motion
from simulation import Workcell
from station import RECEIVER, STEP, SUPPLY, TARGET_G, Port, Stop
from vision import Frame, VisionError


class Sensors(unittest.TestCase):
    def test_model_files(self):
        entries = json.loads(SOURCES.read_bytes())["verified_files"]
        for path, expected in entries.items():
            self.assertEqual(
                hashlib.sha256((MODELS / path).read_bytes()).hexdigest(), expected, path
            )

    def test_no_markers(self):
        frame = Frame(np.zeros((600, 600, 3), dtype=np.uint8))
        with self.assertRaises(VisionError):
            frame.source("A")
        with self.assertRaises(VisionError):
            frame.bowl()

    def test_false_pairs(self):
        frame = Frame(np.zeros((600, 600, 3), dtype=np.uint8))
        for x in [160, 420]:
            cv2.circle(frame.hsv, (x, 150), 6, (155, 220, 240), -1)
            cv2.circle(frame.hsv, (x, 270), 6, (117, 220, 240), -1)
        with self.assertRaisesRegex(VisionError, "2 credible"):
            frame.source("A")

    def test_pressure_must_persist_on_both_fingers(self):
        # Moving fingers, a weak pinch, an empty closure and a 3-tick grip must fail.
        stream = iter(
            [(0.043, [0, 0]), (0.022, [8, 0]), (0.005, [8, 8]), (0.022, [8, 8]), (0.022, [1, 2])]
            + [(0.022, [8, 9])] * 3
            + [(0.022, [0, 0])]
            + [(0.022, [9, 8])] * 4
        )

        def read(_):
            pos, f = next(stream)
            return [], pos, f

        p = Port("A", read, None, None, lambda *a, **k: None, lambda: None, None, None)
        motion = Motion(p, None)
        start = motion.k
        self.assertTrue(motion.jaw(RECEIVER, True))
        self.assertEqual(motion.k - start, 12)

    def test_drive_reverses_without_a_speed_jump(self):
        drive = Slide()
        self.assertLess(2 * SLIDE_SPEED, RATED_APERTURE_SPEED)
        for goal, steps in ((HOLD, 200), (OPEN, 500), (HOLD, 500)):
            drive.goal = goal
            for _ in range(steps):
                before = drive.velocity
                drive.step()
                self.assertLessEqual(abs(drive.velocity), SLIDE_SPEED + 1e-10)
                self.assertLessEqual(abs(drive.velocity - before), SLIDE_ACCEL * STEP + 1e-10)
                self.assertTrue(HOLD - 1e-8 <= drive.position <= OPEN + 1e-8)
        self.assertAlmostEqual(drive.position, HOLD, places=7)


class PhysicalTrials(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.kin = LibraryIK()
        cls.cell = Workcell(light=0.7)

    @classmethod
    def tearDownClass(cls):
        cls.cell.close()

    def test_no_object_weld_or_pose_access(self):
        self.assertFalse(np.any(self.cell.m.eq_type == mj.mjtEq.mjEQ_WELD))
        self.assertEqual(mj.mj_name2id(self.kin.m, mj.mjtObj.mjOBJ_BODY, "bowl"), -1)
        port = self.cell.reset(2)
        self.assertEqual(
            set(port.__slots__),
            {"order", "read", "image", "weight", "send", "step", "notify", "wrist"},
        )
        blocked = replace(
            port,
            image=lambda: np.zeros((600, 600, 3), dtype=np.uint8),
            send=lambda *args, **kw: self.fail("command with blind camera"),
        )
        with self.assertRaises(VisionError):
            Controller(blocked, self.kin).run()

    def test_two_orders_same_scene(self):
        a, _ = trial(self.cell, self.kin, 506100, order="A", trace=True)
        # Inspect actual physical steps (including impacts between controller ticks).
        trace = self.cell.gripper_log
        self.assertLess(max(max(abs(x[6]), abs(x[7])) for x in trace), RATED_APERTURE_SPEED)
        self.assertLess(max(max(x[8:]) for x in trace), 16)
        self.assertGreater(sum(min(x[8:]) > 0.35 for x in trace) * STEP, 0.5)
        b, _ = trial(self.cell, self.kin, 506100, order="B")
        self.assertEqual(a["a_xy"], b["a_xy"])
        self.assertEqual(a["b_xy"], b["b_xy"])
        for row, want in [(a, [10, 0]), (b, [0, 10])]:
            self.assertTrue(row["success"], row["reason"])
            self.assertEqual(row["actual"], want)
            self.assertTrue(row["held"] and row["pushed"] and row["blocked"])
            self.assertGreaterEqual(row["wait_s"], row["delay"])
            self.assertEqual(len(row["tracking"]), 5)
            self.assertGreaterEqual(row["receiver_share"], 0.75)
            self.assertLessEqual(row["receiver_share"], 1.0)
            release = next(v for v in row["decisions"] if v["event"] == "release")
            self.assertAlmostEqual(
                release["receiver_load_N"], row["grasps"][0]["support_N"][RECEIVER], delta=0.05
            )
            self.assertLess(max(release["supply_N"]), 3.3)
            self.assertGreater(min(release["receiver_N"]), 7)
            placed = [v for v in row["decisions"] if v["event"] == "supported"]
            self.assertEqual([v["phase"] for v in placed], [4, 5])
            self.assertTrue(all(-0.15 <= v["residual_N"] < 0.31 for v in placed))

    def test_load_cannot_be_inferred_from_pad_contact(self):
        p = self.cell.reset(506100, mode="clean")

        # A receiver transducer stuck at the empty-tool signal. The donor must not open.
        def stuck(side):
            if side == RECEIVER and self.cell.stage == "share":
                _, rot = self.kin.calc(side, p.read(side)[0])
                return rot[2] * robot.tare[side]
            return p.wrist(side)

        robot = Controller(replace(p, wrist=stuck), self.kin)
        with self.assertRaisesRegex(Stop, "wrist loads|load transfer timeout"):
            robot.run()
        self.assertTrue(robot.grasped(RECEIVER) and robot.grasped(SUPPLY))
        self.assertNotIn("release", [name for _, name in self.cell.log])

    def test_failure_during_unloading(self):
        row, _ = trial(self.cell, self.kin, 506100, mode="loss")
        stages = [stage for _, stage in row["events"]]
        self.assertEqual(stages[-3:], ["unload", "regrip", "regripped"])
        self.assertIn("supply regripped", row["stopped"])
        self.assertFalse(row["success"])
        self.assertIsNone(row["wait_s"])
        self.assertGreater(min(row["final_fingers"][SUPPLY]["forces_N"]), 7)
        self.assertGreater(row["load_trace"][-1][1], 0.85)
        self.assertGreater(self.cell.d.body("dose").xpos[2], 0.085)

    def test_receiver_jam(self):
        row, _ = trial(self.cell, self.kin, 506109, mode="jam")
        self.assertFalse(row["success"])
        self.assertIsNone(row["wait_s"])
        self.assertIn("handover timeout", row["stopped"])
        self.assertGreater(min(row["final_fingers"][SUPPLY]["forces_N"]), 0.35)
        self.assertEqual(row["grasps"], [])

    def test_missing_frame(self):
        row, _ = trial(self.cell, self.kin, 506102, mode="outage")
        self.assertTrue(row["success"] and row["recovery"])
        self.assertEqual(sum("unavailable" in v for v in row["views"]), 1)

    def test_shift_during_tilt(self):
        row, _ = trial(self.cell, self.kin, 506100, mode="late")
        self.assertTrue(row["pull_back"] and row["success"])

    def test_too_late_and_underfilled(self):
        for scenario in ("spill", "short"):
            with self.subTest(mode=scenario):
                row, _ = trial(self.cell, self.kin, 506100, mode=scenario)
                self.assertFalse(row["success"])
                self.assertEqual(row["finish"], "check")
                self.assertIsNone(row["stopped"])
                self.assertLess(row["grams"], TARGET_G - 1.45)
                if scenario == "short":
                    self.assertAlmostEqual(row["grams"], 117, delta=0.1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
