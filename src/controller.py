"""The five operations. The controller only knows the station calibration and its sensor port."""

import numpy as np

import handover
from gripper import HOLD
from motion import Motion
from rig import orient
from station import (
    BACK,
    DT,
    GRIP_HEIGHT,
    RECEIVER,
    RIM,
    RL,
    SL,
    SUPPLY,
    TARGET_G,
    TOLERANCE_G,
    WEIGH,
    Stop,
)
from vision import Frame, VisionError

# Comparison policies only. The fixed wait is quantized to the servo period.
# Matched uses the mean transfer-to-release interval of the 10 reference orders.
TIMERS = {"fixed": 0.45, "long": 0.70, "matched": 2.73}
RECHECK_ANGLE = np.deg2rad(41)
POUR_ANGLE = 2.052
CORRECT_AT = 0.006
TRANSFER_Z = 0.196
LAST_REVERSIBLE_ANGLE = np.deg2rad(81)
FRAME_INTERVAL = 6  # 90 ms at this control rate


def handle(centre, yaw, distance):
    return np.asarray(centre) + np.array([-np.sin(yaw), np.cos(yaw)]) * distance


LIP_OFFSET = np.array([RIM - GRIP_HEIGHT + 0.016, SL])


def pouring_pose(centre):
    return np.r_[centre + LIP_OFFSET, 0.165]


class Controller(Motion):
    def __init__(self, port, kin, method="feedback"):
        super().__init__(port, kin)
        self.method = method
        self.decisions = []
        self.views = []
        self.grams = None
        self.monitor_load = False
        self.load_trace = []

    def tick(self):
        super().tick()
        if self.monitor_load:
            self.loads = self.load(SUPPLY), self.load(RECEIVER)
            self.load_trace.append((round(self.k * DT, 5), *self.loads))

    def event(self, name, **values):
        self.decisions.append(dict(t=round(self.k * DT, 5), phase=self.phase, event=name, **values))
        self.p.notify(name)

    def observe(self, purpose):
        frame = Frame(self.p.image())
        view = {
            "t": round(self.k * DT, 5),
            "phase": self.phase,
            "purpose": purpose,
            "marks": frame.marks,
        }
        self.views.append(view)
        try:
            if purpose == "pick":
                xy, yaw = frame.source(self.p.order)
                view.update(cup_xy=xy.tolist(), cup_yaw=yaw)
                return xy, yaw
            centre = frame.bowl()
            view["bowl_xy"] = centre.tolist()
            if purpose == "bowl_grip":
                point, yaw = frame.bowl_handle(centre)
                view.update(grip_xy=point.tolist(), yaw=yaw)
                return point, yaw
            return centre
        except VisionError as err:
            view["unavailable"] = str(err)
            raise

    def run(self):
        # Empty, stationary tools after the normal settling period.
        self.tare = {s: self.vertical(s) for s in (SUPPLY, RECEIVER)}
        xy = self.pick()
        self.handover(xy)
        self.pour()
        self.return_empty()
        self.weigh()

    def pick(self):
        self.phase = 1
        self.event("select_" + self.p.order)
        centre, yaw = self.observe("pick")
        grip = handle(centre, yaw, -SL)
        self.event("approach", grip_xy=grip.tolist(), yaw=yaw)
        self.move(SUPPLY, [*grip, 0.145], yaw)
        self.move(SUPPLY, [*grip, GRIP_HEIGHT], yaw, speed=0.14)
        self.event("pickup")
        if not self.jaw(SUPPLY, True):
            raise Stop("supply could not grasp")
        self.event("lift")
        self.move(SUPPLY, [*grip, TRANSFER_Z], yaw, holding=True)
        return centre

    def handover(self, source):
        self.phase = 2
        # The common free strip lies on the centreline. Approach from opposite sides.
        mid = np.array([-abs(source[0]) * 0.5, 0.0])
        self.event("carry", exchange_xy=mid.tolist())
        self.move(SUPPLY, [*handle(mid, 0, -SL), TRANSFER_Z], holding=True)
        self.event("offer")
        self.move(RECEIVER, [*handle(mid, 0, SL + 0.093), TRANSFER_Z])
        pos, rotation = self.pose(SUPPLY)
        free_handle = pos + rotation[:, 2] * (2 * SL)
        self.move(RECEIVER, free_handle, speed=0.135)
        feedback = self.method not in TIMERS
        weight = handover.reference(self) if feedback else None
        self.monitor_load = True
        self.event("transfer", target=free_handle.tolist(), reference_N=weight)
        if not feedback:
            self.p.send(RECEIVER, grip=HOLD)
            self.dwell(TIMERS[self.method])
        else:
            if not self.jaw(RECEIVER, True, 0.68, donor=SUPPLY):
                self.event("hold_retry", reason="no stable receiver grip yet")
                if not self.jaw(RECEIVER, True, 0.75, donor=SUPPLY):
                    raise Stop("handover timeout: keep supply closed")
            rise = handover.share(self, weight)
            try:
                handover.unload(self, weight, rise)
            except Stop as error:
                handover.regrip(self, error)
        _, travel, forces = self.p.read(RECEIVER)
        self.event(
            "release",
            method=self.method,
            travel_mm=round(1000 * travel, 3),
            receiver_N=forces.tolist(),
            supply_N=self.p.read(SUPPLY)[2].tolist(),
            supply_load_N=self.loads[0],
            receiver_load_N=self.loads[1],
        )
        if feedback:
            try:
                self.open_checked(SUPPLY, guard=lambda: handover.received(self, weight))
            except Stop as error:
                handover.regrip(self, error)
        else:
            self.open_checked(SUPPLY)
        self.monitor_load = False
        self.event("withdraw", receiver_load_N=self.loads[1])
        self.move(SUPPLY, pos + [0, -0.133, 0.028])
        if not self.grasped(RECEIVER):
            raise Stop("receiver lost cup")
        self.event("handoff_done")

    def pour(self):
        self.phase = 3
        self.event("aim")
        centre = self.observe("aim")
        clear_pose = self.pose(RECEIVER)[0].copy()
        base = pouring_pose(centre)
        self.move(RECEIVER, base, holding=True)
        self.event("tilt")
        self.move(RECEIVER, base, tilt=RECHECK_ANGLE, holding=True, angle_speed=1.18)
        if self.method != "no_recheck":
            base = self.recheck(centre, base, clear_pose)
        base = self.dispense(base, clear_pose)
        self.dwell(0.88)
        self.event("upright")
        self.move(RECEIVER, base, holding=True)
        self.event("pour_done")

    def dispense(self, base, clear_pose):
        # Observe right through the last reversible part of the pour. The jaws
        # point down when upright, so the first tool axis gives the measured tilt.
        def aligned(tick, rotation):
            if tick == 0 or tick % FRAME_INTERVAL:
                return True
            if -rotation[2, 0] < np.cos(LAST_REVERSIBLE_ANGLE):
                return True
            try:
                bowl = self.observe("pour_guard")
            except VisionError:
                return False
            return np.linalg.norm(bowl - (base[:2] - LIP_OFFSET)) <= CORRECT_AT

        monitor = aligned if self.method not in ("no_recheck", "single_check") else None
        for attempt in range(2):
            self.event("discharge", target=base.tolist())
            if self.move(
                RECEIVER, base, tilt=POUR_ANGLE, holding=True, angle_speed=1.18, guard=monitor
            ):
                return base
            self.event("pull_back", reason="rim moved or occluded")
            self.move(RECEIVER, base, tilt=RECHECK_ANGLE, holding=True, angle_speed=1.18)
            if attempt:
                raise Stop("unstable target during pour")
            base = self.recheck(base[:2] - LIP_OFFSET, base, clear_pose)

    def recheck(self, centre, base, clear_pose):
        for _ in range(3):
            try:
                new = self.observe("rim_recheck")
            except VisionError as err:
                # Move the obstructing cup out of the camera line of sight, then take
                # two separate observations. A second failure stops before discharge.
                self.event("clear_view", reason=str(err))
                self.move(RECEIVER, clear_pose, speed=0.20, holding=True, angle_speed=1.18)
                new = self.observe("uncovered")
                self.dwell(0.06)
                confirmation = self.observe("uncovered_confirmation")
                if np.linalg.norm(confirmation - new) > CORRECT_AT:
                    raise Stop("bowl still moving") from err
                self.event("new_view", correction_mm=((confirmation - centre) * 1000).tolist())
                base = pouring_pose(confirmation)
                self.move(RECEIVER, base, holding=True)
                self.move(RECEIVER, base, tilt=RECHECK_ANGLE, holding=True, angle_speed=1.18)
                return base
            delta = new - centre
            if np.linalg.norm(delta) <= CORRECT_AT:
                return base
            self.event("realign", correction_mm=(1000 * delta).tolist())
            centre = new
            base = pouring_pose(centre)
            self.move(RECEIVER, base, tilt=RECHECK_ANGLE, speed=0.17, holding=True)
        raise Stop("bowl did not settle")

    def place(self, grip, surface):
        """Lower under wrist feedback and confirm support before opening."""
        start = np.array([*grip, GRIP_HEIGHT + surface + 0.011])
        self.move(RECEIVER, start, speed=0.14, holding=True)
        self.dwell(0.12)
        reference = self.load(RECEIVER)
        if not 0.40 < reference < 1.60:
            raise Stop("unexpected suspended load before placement")
        self.event("lower", reference_N=reference)
        self.segment += 1
        below = 0.0
        stable = 0
        for _ in range(125):
            if not self.grasped(RECEIVER):
                raise Stop("lost grip during placement")
            load = self.load(RECEIVER)
            if not -0.45 < load < 1.9:
                raise Stop("unexpected support force")
            stable = stable + 1 if -0.15 <= load <= 0.25 * reference else 0
            if stable >= 6:
                self.event("supported", residual_N=load, descent_mm=below * 1000)
                self.open_checked(RECEIVER)
                return
            speed = np.clip(0.016 * (load - 0.10 * reference), -0.003, 0.009)
            below = float(np.clip(below + DT * speed, 0.0, 0.016))
            self.trim_height(RECEIVER, start, orient(RECEIVER), -below)
            self.tick()
        raise Stop("no stable support: keep receiver closed")

    def return_empty(self):
        self.phase = 4
        self.event("return_empty")
        grip = BACK + [0.0, SL]
        self.move(RECEIVER, [*grip, 0.194], holding=True)
        self.place(grip, 0.0)
        self.move(RECEIVER, [*grip, 0.18])
        self.park(RECEIVER)

    def weigh(self):
        self.phase = 5
        self.event("weigh")
        grip, yaw = self.observe("bowl_grip")
        self.move(RECEIVER, [*grip, 0.187], yaw)
        self.move(RECEIVER, [*grip, GRIP_HEIGHT], yaw, speed=0.13)
        if not self.jaw(RECEIVER, True):
            raise Stop("bowl grasp failed")
        self.move(RECEIVER, [*grip, 0.194], yaw, speed=0.19, holding=True)
        dest = WEIGH + [0.0, RL]
        self.move(RECEIVER, [*dest, 0.194], speed=0.265, holding=True)
        self.place(dest, 0.017)
        self.move(RECEIVER, [*dest, 0.19], speed=0.18)
        self.park(RECEIVER)
        self.event("mass_check")
        samples = []
        for _ in range(8):
            self.tick()
            samples.append(self.p.weight() * 1000)
        self.grams = float(np.median(samples))
        valid = abs(self.grams - TARGET_G) < TOLERANCE_G and np.ptp(samples) < TOLERANCE_G
        self.event("ready" if valid else "check", grams=self.grams, samples=samples)
        self.dwell(1.05)
