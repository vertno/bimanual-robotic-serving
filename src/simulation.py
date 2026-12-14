"""Plant and experiment harness. Public sensors and privileged measurements are separate."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R

from gripper import OPEN, Slide
from scene import setup
from station import (
    K_SCALE,
    NPIX,
    POUR,
    RECEIVER,
    REST,
    SETTLE_TICKS,
    SUBSTEPS,
    SUPPLY,
    Port,
    Stop,
)


class Workcell:
    def __init__(self, stock=False, light=1.0):
        self.m = m = setup(stock)
        self.d = mj.MjData(m)
        self.light = light
        for channel in (
            m.vis.headlight.ambient,
            m.vis.headlight.diffuse,
            m.vis.headlight.specular,
            m.light_ambient,
            m.light_diffuse,
            m.light_specular,
        ):
            channel[:] *= light
        self.cam = mj.Renderer(m, height=NPIX, width=NPIX)
        self.vis = mj.MjvOption()
        self.vis.geomgroup[3:] = 0
        self.slices = {s: slice(n, n + 6) for s, n in ((RECEIVER, 0), (SUPPLY, 8))}
        self.ctrladr = {RECEIVER: 0, SUPPLY: 7}
        self.cell = m.body("bowl").id
        self.dof = np.r_[0:6, 8:14]
        self.observer = None

    def close(self):
        self.cam.close()

    def reset(self, seed, mode="both", order="auto", trace=False):
        self.seed, self.mode, self.trace = seed, mode, trace
        self.log = []
        self.stage = "init"
        self.camera_log = []
        self.disturbances = []
        self.grasps = []
        self.telemetry = []
        self.gripper_log = []
        self.captures = []
        r = np.random.default_rng(seed)
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        self.drives = {side: Slide() for side in self.slices}
        for s in self.slices:
            a = self.ctrladr[s]
            b = self.slices[s].start
            d.ctrl[a : a + 6] = REST
            d.qpos[b : b + 6] = REST
            d.ctrl[a + 6] = OPEN
            d.qpos[b + 6 : b + 8] = [OPEN, -OPEN]
        self.source = np.r_[r.uniform(-0.20, -0.133), r.uniform(-0.15, -0.116)]
        self.yaw = float(r.uniform(-0.12, 0.12))
        self.target = POUR + r.uniform([-0.012, -0.012], [0.012, 0.012])
        d.joint("bowl").qpos[:] = [*self.target, 0.001, 1, 0, 0, 0]
        self.force = float(r.choice([-1, 1]) * r.uniform(1.36, 1.58))
        self.delay = float(r.uniform(0.06, 0.22))
        self.duration = float(r.uniform(0.30, 0.52))
        self.force_time = self.gap_time = None
        self.other = np.r_[r.uniform(0.133, 0.20), r.uniform(-0.15, -0.116)]
        self.yaw2 = float(r.uniform(-0.12, 0.12))
        if r.integers(2):
            self.source[0] *= -1
            self.other[0] *= -1
        for name, pos, a, group in [
            ("dose", self.source, self.yaw, "piece"),
            ("extra", self.other, self.yaw2, "nut"),
        ]:
            d.joint(name).qpos[:] = [*pos, 0.001, np.cos(a / 2), 0, 0, np.sin(a / 2)]
            for i in range(10):
                offset = R.from_euler("z", a).apply(
                    [((i % 3) - 1) * 0.020, (((i // 3) % 3) - 1) * 0.020, 0.018 + (i // 9) * 0.023]
                )
                d.joint(group + str(i)).qpos[:3] = np.r_[pos, 0] + offset
        self.recipe = ["A", "B"][int(r.integers(2))]
        if order != "auto":
            self.recipe = order
        special_delays = {"late": 1.68, "spill": 2.24}
        self.when = (
            "tilt"
            if mode in special_delays or np.random.default_rng(seed + 300000).random() >= 0.5
            else "lift"
        )
        if self.when == "tilt":
            self.delay = special_delays.get(
                mode, float(np.random.default_rng(seed + 40000).uniform(0.04, 0.67))
            )
        self.discharge = None
        if mode == "short":
            group = "piece" if self.recipe[0] == "A" else "nut"
            # Park the missing bead outside the working area before settling.
            d.joint(group + "9").qpos[:3] = [-0.425, -0.32, 0.009]

        if mode == "jam":
            self.duration = 3.0
        self.touch = self.grip = self.outage = False
        self.fault_time = None
        self.open_fault = False
        self.before = None
        self.risk = {}
        self.joint_limits = 0
        self.zero = None
        mj.mj_forward(m, d)
        for _ in range(SETTLE_TICKS):
            self.advance()
        self.zero = float(d.sensor("weight").data[0])
        return Port(
            self.recipe,
            self.read,
            self.rgb,
            self.weight,
            self.send,
            self.advance,
            self.event,
            self.wrist,
        )

    def wrist(self, side):
        # Local force channels only. No body poses, contact identities or object weights.
        raw = self.d.sensor(side + "_wrist").data
        return np.round(raw / 0.02) * 0.02

    def read(self, side):
        q = self.d.qpos[self.slices[side]].copy()
        width = float(self.d.qpos[self.slices[side].stop])
        pressure = np.array(
            [self.d.sensor(side + "_" + k + "_pressure").data[0] for k in ("lf", "rf")]
        )
        return q, width, pressure

    def rgb(self):
        self.cam.update_scene(self.d, camera="rgb", scene_option=self.vis)
        image = self.cam.render()
        if self.mode == "outage" and self.stage == "tilt" and not self.outage:
            self.outage = True
            self.disturbances.append({"time": round(self.clock, 4), "event": "lost_frame"})
            image = np.zeros_like(image)
        if self.trace:
            self.captures.append(image.copy())
        # Kept for scoring only. The returned RGB image is the policy's only visual input.
        source = self.d.body("dose" if self.recipe == "A" else "extra")
        self.camera_log.append(
            {
                "t": round(self.clock, 4),
                "stage": self.stage,
                "cup_xy": source.xpos[:2].tolist(),
                "cup_yaw": float(np.arctan2(source.xmat[3], source.xmat[0])),
                "bowl_xy": self.d.body("bowl").xpos[:2].tolist(),
            }
        )
        return image

    def weight(self):
        if self.zero is None:
            raise Stop("scale not tared")
        return (self.zero - float(self.d.sensor("weight").data[0])) * K_SCALE / 9.81

    def send(self, side, q=None, grip=None):
        adr = self.ctrladr[side]
        if q is not None:
            self.d.ctrl[adr : adr + 6] = q
        if grip is not None:
            self.drives[side].goal = grip

    @property
    def clock(self):
        return self.d.time

    def event(self, stage):
        self.stage = stage
        d = self.d
        if stage == self.when and self.mode != "clean":
            self.force_time = self.clock + self.delay
        if stage == "transfer" and self.mode != "clean":
            self.gap_time = self.clock
        if stage == "unload" and self.mode == "loss":
            self.fault_time = self.clock + 0.15
        if stage == "lift":
            self.before = d.body("bowl").xpos[:2].copy()
        if stage == "discharge":
            self.discharge = d.body("bowl").xpos[:2].copy()
        if stage == "release":
            # Inspect physical contacts at the last step before issuing the opening command.
            selected = "dose" if self.recipe == "A" else "extra"
            pads = {s + "_" + f + "_down" for s in (SUPPLY, RECEIVER) for f in ("lf", "rf")}
            hits = {}
            support = {SUPPLY: 0.0, RECEIVER: 0.0}
            wrench = np.empty(6)
            for i, (g, h) in enumerate(self.m.geom_bodyid[d.contact.geom]):
                pair = {self.m.body(g).name, self.m.body(h).name}
                if selected not in pair:
                    continue
                for finger in pair & pads:
                    mj.mj_contactForce(self.m, d, i, wrench)
                    # Contact axes are rows. The force acts from geom 1 toward geom 2.
                    direction = 1 if self.m.body(h).name == selected else -1
                    fz = float(wrench[:3] @ d.contact[i].frame.reshape(3, 3)[:, 2])
                    support[finger.split("_")[0]] += direction * fz
                    if wrench[0] > 0:
                        hits[finger] = hits.get(finger, 0.0) + float(wrench[0])
            self.grasps.append(
                {
                    "name": selected,
                    "z": round(float(d.body(selected).xpos[2]), 5),
                    "pads": sorted(hits),
                    "normal_N": hits,
                    "support_N": support,
                    "both": set(hits) == pads,
                }
            )
        self.log.append([round(self.clock, 4), stage])
        if self.observer:
            self.observer(self, stage)

    def advance(self):
        m, d = self.m, self.d
        receiver = self.drives[RECEIVER]
        supply = self.drives[SUPPLY]
        goal = receiver.goal
        if self.gap_time is not None and 0 <= d.time - self.gap_time < self.duration:
            receiver.goal = OPEN
            if not self.grip:
                self.disturbances.append(
                    {"time": round(self.clock, 4), "event": "receiver_blocked"}
                )
            self.grip = True
        if self.fault_time is not None and self.clock >= self.fault_time:
            receiver.goal = OPEN
            if not self.open_fault:
                self.open_fault = True
                self.disturbances.append(
                    {"time": round(self.clock, 4), "event": "receiver_open_fault"}
                )
        d.xfrc_applied[self.cell] = 0
        if self.force_time is not None and 0 <= d.time - self.force_time < 0.06:
            d.xfrc_applied[self.cell, 0] = self.force
            d.xfrc_applied[self.cell, 4] = (0.005 - d.xipos[self.cell, 2]) * self.force
            if not self.touch:
                self.disturbances.append({"time": round(self.clock, 4), "event": "bowl_push"})
            self.touch = True
        # Block BEFORE the drive. The profile must start from rest when the fault clears.
        moving = (
            receiver.goal != receiver.position
            or supply.goal != supply.position
            or receiver.velocity
            or supply.velocity
        )
        if not moving and not self.trace:
            mj.mj_step(m, d, nstep=SUBSTEPS)
        else:
            for _ in range(SUBSTEPS):
                d.ctrl[6] = receiver.step()
                d.ctrl[13] = supply.step()
                mj.mj_step(m, d)
                if self.trace:
                    self.gripper_log.append(
                        (
                            round(d.time, 6),
                            self.stage,
                            supply.position,
                            receiver.position,
                            d.qpos[14] - d.qpos[15],
                            d.qpos[6] - d.qpos[7],
                            d.qvel[14] - d.qvel[15],
                            d.qvel[6] - d.qvel[7],
                            *d.sensordata[2:4],
                            *d.sensordata[:2],
                        )
                    )
        receiver.goal = goal
        self.joint_limits = max(
            self.joint_limits,
            float(
                max(
                    np.max(d.qpos[self.dof] - m.jnt_range[self.dof, 1]),
                    np.max(m.jnt_range[self.dof, 0] - d.qpos[self.dof]),
                )
            ),
        )
        if d.ncon:
            # Diagnostics only. No contact identity reaches the robot policy.
            pairs = m.geom_bodyid[d.contact.geom]
            left = m.body("left_arm").id
            right = m.body("right_arm").id
            last = m.body("scale").id
            for a, b in pairs[(pairs.min(axis=1) < last) & (pairs.max(axis=1) > 0)]:
                a, b = sorted((int(a), int(b)))
                if (left <= a < right <= b < last) or (a == 0 and left <= b < last):
                    name = m.body(a).name + " / " + m.body(b).name
                    self.risk[name] = self.risk.get(name, 0) + 1

        if self.trace:
            self.telemetry.append(
                [
                    round(self.clock, 5),
                    self.stage,
                    *d.site(SUPPLY + "_jaw").xpos.copy(),
                    *d.site(RECEIVER + "_jaw").xpos.copy(),
                    d.qpos[14],
                    d.qpos[6],
                    *d.sensordata[2:4],
                    *d.sensordata[:2],
                    self.weight() * 1000 if self.zero is not None else None,
                    supply.position,
                    receiver.position,
                ]
            )
        if self.observer:
            self.observer(self, None)
        if d.time > 114:
            raise Stop("timeout")
