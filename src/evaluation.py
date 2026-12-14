"""Post-run measurements. This module cannot send commands to either arm."""

from time import perf_counter

import numpy as np

from controller import Controller
from station import BACK, RADIUS, RECEIVER, RIM, SUPPLY, WEIGH, Stop


def distance(a, b):
    return round(float(np.linalg.norm(np.asarray(a)[:2] - np.asarray(b)[:2]) * 1000), 3)


def contents(d):
    bowl = d.body("bowl")
    centres = np.array(
        [[d.body(f"{kind}{i}").xpos for i in range(10)] for kind in ("piece", "nut")]
    )
    xyz = (centres - bowl.xpos) @ bowl.xmat.reshape(3, 3)
    inside = (
        (np.linalg.norm(xyz[:, :, :2], axis=2) < RADIUS)
        & (xyz[:, :, 2] > 0.004)
        & (xyz[:, :, 2] < RIM)
    )
    return np.count_nonzero(inside, axis=1).tolist()


def vision_errors(views, truth):
    scores = []
    for view, ref in zip(views, truth, strict=True):
        score = {"t": view["t"], "purpose": view["purpose"]}
        if "cup_xy" in view:
            score["position_mm"] = distance(view["cup_xy"], ref["cup_xy"])
            score["yaw_deg"] = round(float(abs(np.rad2deg(view["cup_yaw"] - ref["cup_yaw"]))), 4)
        if "bowl_xy" in view:
            score["position_mm"] = distance(view["bowl_xy"], ref["bowl_xy"])
        scores.append(score)
    return scores


def tracking(records):
    series = np.asarray(records)
    result = []
    if not series.size:
        return result
    for phase in range(1, 6):
        z = series[series[:, 1] == phase]
        if len(z) == 0:
            continue
        ends = z[np.r_[np.diff(z[:, 2]) != 0, True]]
        result.append(
            {
                "phase": phase,
                "segments": len(ends),
                "tracking_p95_mm": round(float(np.quantile(z[:, 4], 0.95)) * 1000, 3),
                "last_sample_max_mm": round(float(np.max(ends[:, 6])) * 1000, 3),
            }
        )
    return result


def trial(
    cell,
    kin,
    seed,
    *,
    mode="both",
    order="auto",
    method="feedback",
    trace=False,
    on_controller=None,
):
    start = perf_counter()
    port = cell.reset(seed, mode=mode, order=order, trace=trace)
    robot = Controller(port, kin, method)
    if on_controller is not None:
        on_controller(robot)
    stopped = None
    try:
        robot.run()
    except Stop as fail:
        stopped = str(fail)
    seconds = perf_counter() - start
    # The controller has finished. Only the evaluator reads object poses and contact identities.
    d = cell.d
    a_order = cell.recipe == "A"
    selected, other = ("dose", "extra") if a_order else ("extra", "dose")
    expected = [10, 0] if a_order else [0, 10]
    actual = contents(d)
    events = {s: t for t, s in cell.log}
    hold = len(cell.grasps) == 1 and cell.grasps[0]["both"] and cell.grasps[0]["z"] > 0.085
    share = None
    if hold:
        support = cell.grasps[0]["support_N"]
        if sum(support.values()) > 0.1:
            share = round(support[RECEIVER] / sum(support.values()), 4)
    stable = all(
        np.linalg.norm(d.joint(obj).qvel[:3]) < 0.015 and d.body(obj).xmat[-1] > 0.98
        for obj in ("bowl", selected)
    )
    bdist = distance(d.body("bowl").xpos, WEIGH)
    cdist = distance(d.body(selected).xpos, BACK)
    odist = distance(d.body(other).xpos, cell.other if a_order else cell.source)
    warnings = int(d.warning.number.sum())
    tests = {
        "scale_accepted": cell.stage == "ready",
        "finished": stopped is None,
        "correct_contents": actual == expected,
        "physical_handover": hold,
        "bowl_on_scale": bdist < 25,
        "cup_returned": cdist < 25,
        "other_not_moved": odist < 5,
        "stable": stable,
        "no_warnings": warnings == 0,
        "no_arm_or_table_contact": not cell.risk,
        "within_arm_limits": cell.joint_limits < 0.001,
    }
    failed = [k for k, v in tests.items() if not v]
    wait = round(events["release"] - events["transfer"], 4) if "release" in events else None
    shift = None
    if cell.before is not None:
        # Last pre-pickup camera measurement includes late disturbances.
        last = next(
            (v["bowl_xy"] for v in reversed(cell.camera_log) if v["stage"] == "weigh"),
            cell.discharge,
        )
        if last is not None:
            shift = distance(last, cell.before)
    readings = {}
    for side in [SUPPLY, RECEIVER]:
        _, travel, pressure = cell.read(side)
        readings[side] = {"travel_mm": round(travel * 1000, 3), "forces_N": pressure.tolist()}
    row = {
        "seed": seed,
        "order": cell.recipe,
        "mode": mode,
        "method": method,
        "light": cell.light,
        "success": not failed,
        "finish": cell.stage,
        "reason": stopped or (", ".join(failed) or "ok"),
        "stopped": stopped,
        "failed": failed,
        "seconds": round(cell.clock, 4),
        "wall_s": round(seconds, 3),
        "grams": robot.grams,
        "expected": expected,
        "actual": actual,
        "held": hold,
        "receiver_share": share,
        "wait_s": wait,
        "stable": stable,
        "adjusted": "realign" in events,
        "recovery": "clear_view" in events,
        "pull_back": "pull_back" in events,
        "bowl_mm": bdist,
        "empty_mm": cdist,
        "unused_mm": odist,
        "shift_mm": shift,
        "a_xy": cell.source.tolist(),
        "a_yaw": cell.yaw,
        "b_xy": cell.other.tolist(),
        "b_yaw": cell.yaw2,
        "start_xy": cell.target.tolist(),
        "blocked": cell.grip,
        "delay": cell.duration,
        "pushed": cell.touch,
        "force": cell.force,
        "when": cell.when,
        "delta_s": cell.delay,
        "onset": cell.force_time,
        "disturbances": cell.disturbances,
        "grasps": cell.grasps,
        "final_fingers": readings,
        "risk": cell.risk,
        "warnings": warnings,
        "joint_limit_rad": float(cell.joint_limits),
        "events": cell.log,
        "decisions": robot.decisions,
        "wrist_tare_N": robot.tare,
        "load_trace": robot.load_trace,
        "views": robot.views,
        "camera_truth": cell.camera_log,
        "vision_errors": vision_errors(robot.views, cell.camera_log),
        "tracking": tracking(robot.records),
    }
    return row, robot.records
