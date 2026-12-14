"""Quasi-static load sharing with a reversible, monitored release."""

from collections import deque
from math import ceil

import numpy as np

from gripper import GRIP_KP, HOLD
from motion import FIRM_FORCE
from station import DT, RECEIVER, SUPPLY, Stop

TARGET_SHARE = 0.88
MIN_SHARE = 0.75
MAX_RISE = 0.0055
TRIM_RATE = 0.006  # m/s
RESIDUAL_GRIP = 2.5  # per pad in N, enough to keep contact while checking load


def reference(robot):
    """Weigh in place before the receiver starts squeezing."""
    samples = []
    for _ in range(8):
        robot.tick()
        if not robot.grasped(SUPPLY):
            raise Stop("supply grip lost before handover")
        samples.append((robot.load(SUPPLY), robot.load(RECEIVER)))
    supply, receiver = np.median(samples, axis=0)
    if not (0.5 < supply < 1.6 and abs(receiver) < 0.10 and np.ptp(samples, axis=0).max() < 0.12):
        raise Stop("invalid wrist reference: keep supply closed")
    return float(supply)


def received(robot, weight):
    """A loss of normal pressure or load is an abort cue, not a slip detector."""
    s, r = robot.loads
    if not robot.grasped(RECEIVER) or min(robot.p.read(RECEIVER)[2]) < FIRM_FORCE:
        raise Stop("receiver pressure lost")
    if not (0.65 * weight <= r <= 1.2 * weight and abs(s + r - weight) < 0.20):
        raise Stop("receiver load lost")


def share(robot, weight):
    """Raise the receiving arm under force feedback while both grips stay closed."""
    origin, rotation = robot.pose(RECEIVER)
    robot.event("share", reference_N=weight)
    robot.segment += 1
    rise = 0.0
    recent = deque(maxlen=8)
    for _ in range(ceil(1.8 / DT)):
        robot.tick()
        if not (robot.grasped(SUPPLY) and robot.grasped(RECEIVER)):
            raise Stop("lost contact before unloading")
        s, r = robot.loads
        if not (abs(s + r - weight) < 0.18 and -0.12 < r < 1.12 * weight):
            raise Stop("inconsistent wrist loads: keep supply closed")
        recent.append(r)
        # Leave margin for unloading and let the servo settle before reducing pressure.
        if len(recent) == recent.maxlen and min(recent) >= 0.82 * weight and np.ptp(recent) < 0.06:
            return rise
        # Bounded admittance control. No object pose or prerecorded displacement.
        speed = min(TRIM_RATE, max(0.0, 0.016 * (TARGET_SHARE * weight - r)))
        rise = min(MAX_RISE, rise + speed * DT)
        robot.trim_height(RECEIVER, origin, rotation, rise)
    raise Stop("load transfer timeout: keep supply closed")


def unload(robot, weight, rise):
    """Estimate the setpoint for a light pinch, then verify it at the pads."""
    s, r = robot.loads
    robot.event("unload", supply_load_N=s, receiver_load_N=r, lift_mm=rise * 1000)
    # One slide drives two symmetric fingers. The actuator effort is shared.
    opening = robot.p.read(SUPPLY)[1] - 2 * RESIDUAL_GRIP / GRIP_KP
    robot.p.send(SUPPLY, grip=max(HOLD, opening))
    valid = 0
    for _ in range(ceil(0.8 / DT)):
        robot.tick()
        received(robot, weight)
        if not robot.grasped(SUPPLY):
            raise Stop("unexpected supply opening")
        pads = robot.p.read(SUPPLY)[2]
        s, r = robot.loads
        ready = (
            min(pads) > 1.5
            and max(pads) < 3.3
            and r >= MIN_SHARE * weight
            and abs(s + r - weight) < 0.12
            and -0.08 <= s < 0.30 * weight
        )
        valid = valid + 1 if ready else 0
        if valid >= 6:
            return
    raise Stop("load not sustained during unloading")


def regrip(robot, reason):
    """Cancel the opening command. Do not withdraw or continue serving after a fault."""
    robot.event("regrip", reason=str(reason))
    if not robot.jaw(SUPPLY, True):
        raise Stop("supply regrip failed") from reason
    robot.event("regripped", supply_N=robot.p.read(SUPPLY)[2].tolist())
    for _ in range(ceil(0.6 / DT)):
        robot.tick()
        if not robot.grasped(SUPPLY):
            raise Stop("supply lost cup after regrip") from reason
    raise Stop(f"{reason}: supply regripped") from reason
