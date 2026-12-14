"""Bounded task-space servo using Mink. All robot positions come from joint encoders."""

from math import ceil

import numpy as np
from scipy.spatial.transform import Rotation as R

from gripper import HOLD, OPEN, STALL_SPEED
from rig import orient
from station import DT, RECEIVER, REST, SETTLE_TICKS, Port, Stop

MIN_FORCE = 0.35
FIRM_FORCE = 7.0
CONTACT_TICKS = 4


class Motion:
    def __init__(self, port: Port, kin):
        self.p = port
        self.kin = kin
        self.records = []
        self.k = SETTLE_TICKS
        self.phase = 1
        self.segment = 0

    def tick(self):
        self.p.step()
        self.k += 1

    def dwell(self, seconds):
        for _ in range(ceil(seconds / DT)):
            self.tick()

    def pose(self, side):
        return self.kin.calc(side, self.p.read(side)[0])

    def vertical(self, side):
        """Project the local transducer reading with encoder FK. Includes tool weight."""
        _, rotation = self.pose(side)
        return float(rotation[2] @ self.p.wrist(side))

    def load(self, side):
        return self.vertical(side) - self.tare[side]

    def trim_height(self, side, origin, rotation, dz):
        """Small vertical correction about a fixed pose, never add drift to measured FK."""
        target = origin + [0.0, 0.0, dz]
        current = self.p.read(side)[0]
        actual, ar = self.kin.calc(side, current)
        self.track(side, target, rotation, target, actual, ar)
        q, err = self.kin.ik(side, current, target, rotation)
        if err > 0.0005:
            raise Stop("height correction unreachable")
        self.p.send(side, q=q)

    def track(self, side, goal, rotation, target, actual, ar):
        distance = np.linalg.norm(goal - actual)
        angle = np.linalg.norm(R.from_matrix(rotation @ ar.T).as_rotvec())
        self.records.append(
            (
                round(self.k * DT, 6),
                self.phase,
                self.segment,
                int(side == RECEIVER),
                distance,
                angle,
                np.linalg.norm(target - actual),
                *actual,
                *goal,
                *target,
            )
        )
        return distance, angle

    def grasped(self, side):
        _, travel, forces = self.p.read(side)
        return 0.015 < travel < 0.031 and min(forces) > MIN_FORCE

    def jaw(self, side, close, timeout=0.90, donor=None, guard=None):
        """Require a stationary jaw and both pads loaded (or clear) for several ticks."""
        self.p.send(side, grip=HOLD if close else OPEN)
        valid = 0
        last = self.p.read(side)[1]
        for _ in range(ceil(timeout / DT)):
            self.tick()
            if donor and not self.grasped(donor):
                raise Stop("supply grip lost during transfer")
            if guard is not None:
                guard()
            _, travel, pads = self.p.read(side)
            slow = abs(travel - last) <= STALL_SPEED * DT
            last = travel
            if close:
                good = slow and 0.015 < travel < 0.031 and min(pads) >= FIRM_FORCE
            else:
                good = slow and travel > 0.040 and max(pads) < MIN_FORCE
            valid = valid + 1 if good else 0
            if valid >= CONTACT_TICKS:
                return True
        return False

    def open_checked(self, side, guard=None):
        if not self.jaw(side, False, guard=guard):
            raise Stop(side + " unable to release")

    def park(self, side):
        point, _ = self.kin.calc(side, np.array(REST))
        self.move(side, point)

    def move(
        self,
        a,
        target,
        yaw=0,
        tilt=0,
        speed=0.27,
        holding=False,
        angle_speed=1.7,
        tol=0.005,
        guard=None,
    ):
        target = np.array(target)
        self.segment += 1
        rot = orient(a, yaw, tilt)
        pos, w = self.pose(a)
        phi = R.from_matrix(rot @ w.T).as_rotvec()
        # Generate a fresh bounded approach from current FK, re-solve IK at each servo update.
        duration = max(
            np.linalg.norm(target - pos) * 1.55 / speed,
            np.linalg.norm(phi) * 1.5 / angle_speed,
            0.25,
        )
        n = int(np.ceil(duration / DT))
        lost = 0
        for k in range(1, n + 61):
            q = self.p.read(a)[0]
            u = min(k / n, 1.0)
            u = u * u * (3 - 2 * u)
            goal = pos + (target - pos) * u
            r = R.from_rotvec(phi * u).as_matrix() @ w
            actual, ar = self.kin.calc(a, q)
            e1, e2 = self.track(a, goal, r, target, actual, ar)
            if holding:
                lost = 0 if self.grasped(a) else lost + 1
                if lost >= 6:
                    raise Stop(a + " lost handle during transport")
            if guard is not None and not guard(k - 1, ar):
                return False
            if k > n + 6 and e1 < tol and e2 < 0.035:
                return True
            qs, err = self.kin.ik(a, q, goal, r)
            if err > 0.005:
                raise Stop(a + " outside workspace " + str(np.round(goal, 3)))
            self.p.send(a, q=qs)
            self.tick()
        raise Stop(a + " pose " + str(round(e1, 4)) + " " + str(round(e2, 4)))
