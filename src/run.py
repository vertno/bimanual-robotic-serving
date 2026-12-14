"""Run fresh MuJoCo episodes. There is no trajectory input."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
from PIL import Image

from controller import TIMERS
from evaluation import trial
from kinematics import LibraryIK
from simulation import Workcell
from station import VIDEO_SPEED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUMMARY = [
    "seed",
    "order",
    "mode",
    "method",
    "light",
    "success",
    "finish",
    "reason",
    "seconds",
    "wall_s",
    "grams",
    "actual",
    "held",
    "receiver_share",
    "wait_s",
    "blocked",
    "pushed",
    "adjusted",
    "recovery",
    "pull_back",
    "shift_mm",
    "bowl_mm",
    "empty_mm",
    "unused_mm",
    "warnings",
]
STATE = [
    "time_s",
    "stage",
    "supply_x",
    "supply_y",
    "supply_z",
    "receiver_x",
    "receiver_y",
    "receiver_z",
    "supply_finger_m",
    "receiver_finger_m",
    "supply_N1",
    "supply_N2",
    "receiver_N1",
    "receiver_N2",
    "scale_g",
    "supply_reference_m",
    "receiver_reference_m",
    "supply_wrist_load_N",
    "receiver_wrist_load_N",
]
GRIPPER = [
    "time_s",
    "stage",
    "supply_reference_m",
    "receiver_reference_m",
    "supply_span_m",
    "receiver_span_m",
    "supply_span_m_s",
    "receiver_span_m_s",
    "supply_N1",
    "supply_N2",
    "receiver_N1",
    "receiver_N2",
]
SERVO = [
    "time_s",
    "phase",
    "segment",
    "receiver",
    "tracking_m",
    "rotation_rad",
    "remaining_m",
    "actual_x",
    "actual_y",
    "actual_z",
    "reference_x",
    "reference_y",
    "reference_z",
    "target_x",
    "target_y",
    "target_z",
]


def save_csv(path, labels, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(labels)
        writer.writerows(rows)


def write_trace(dest, cell, row, records):
    wrist = {t: (s, r) for t, s, r in row["load_trace"]}
    save_csv(
        dest / "state.csv", STATE, (r + list(wrist.get(r[0], (None, None))) for r in cell.telemetry)
    )
    save_csv(dest / "servo.csv", SERVO, records)
    save_csv(dest / "gripper.csv", GRIPPER, cell.gripper_log)
    for i, (view, pixels) in enumerate(zip(row["views"], cell.captures, strict=True)):
        view["file"] = f"rgb-{i + 1:02d}-{view['purpose']}.png"
        Image.fromarray(pixels).save(dest / view["file"])


def progress(cell, stage):
    if stage is not None:
        print(f"  {cell.clock:6.3f} s   {stage}", flush=True)


def parse_args(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=506100)
    p.add_argument("--order", choices=["auto", "A", "B"], default="auto")
    p.add_argument(
        "--mode",
        choices=["both", "clean", "jam", "loss", "outage", "short", "late", "spill"],
        default="both",
    )
    p.add_argument(
        "--method",
        choices=["feedback", "no_recheck", "single_check", *TIMERS],
        default="feedback",
    )
    p.add_argument("--light", type=float, default=1.0)
    p.add_argument(
        "--trials",
        type=int,
        default=1,
        help="run consecutive seeds, save full trace for first trial",
    )
    p.add_argument(
        "--video",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="record the live first trial (default for a single trial)",
    )
    p.add_argument(
        "--watch", action="store_true", help="also show a read-only live window for the first trial"
    )
    p.add_argument(
        "--out",
        type=Path,
        help="new directory, defaults to a timestamp under runs/",
    )
    options = p.parse_args(args)
    if options.seed < 0 or options.trials < 1 or not 0 < options.light <= 2:
        p.error("Require seed >= 0, trials >= 1 and 0 < light <= 2.")
    if options.video is None:
        options.video = options.trials == 1
    return options


def manifest(options):
    paths = [*HERE.glob("*.py"), ROOT / "requirements.txt", ROOT / "reference" / "sources.json"]
    packages = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    names = [item.split("==")[0] for item in packages if item]
    return {
        "python": sys.version,
        "video_speed": VIDEO_SPEED,
        "packages": {name: importlib.metadata.version(name) for name in names},
        "sha256": {
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)
        },
        "arguments": {k: v for k, v in vars(options).items() if k != "out"},
    }


def main(args=None):
    o = parse_args(args)
    dest = o.out or ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if dest.exists():
        raise SystemExit(f"Output directory already exists: {dest}. Use a new path.")
    dest.mkdir(parents=True)
    (dest / "manifest.json").write_text(json.dumps(manifest(o), indent=2), encoding="utf-8")
    print(f"Results: {dest.resolve()}", flush=True)
    cv2.setNumThreads(1)
    kin = LibraryIK()
    cell = Workcell(light=o.light)
    rows = []
    try:
        for i in range(o.trials):
            seed = o.seed + i
            monitor = None
            if not i and (o.watch or o.video):
                from movie import Monitor

                monitor = Monitor(cell, dest / "episode.mp4" if o.video else None, o.watch)

            def observe(cell, stage, monitor=monitor):
                if o.trials == 1:
                    progress(cell, stage)
                if monitor is not None:
                    monitor.update(cell, stage)

            cell.observer = observe if o.trials == 1 or monitor is not None else None
            try:
                row, records = trial(
                    cell,
                    kin,
                    seed,
                    mode=o.mode,
                    method=o.method,
                    order=o.order,
                    trace=i == 0,
                    on_controller=monitor.attach if monitor is not None else None,
                )
            finally:
                if monitor is not None:
                    monitor.close()
                cell.observer = None
            if not i:
                write_trace(dest, cell, row, records)
            (dest / f"{seed}.json").write_text(
                json.dumps(row, indent=2, allow_nan=False), encoding="utf-8"
            )
            rows.append(row)
            save_csv(dest / "summary.csv", SUMMARY, ([r[k] for k in SUMMARY] for r in rows))
            label = "PASS" if row["success"] else "REJECT"
            mass = "no reading" if row["grams"] is None else f"{row['grams']:.2f} g"
            print(
                f"{seed}  {row['order']}  {label}  A/B={row['actual']}  {mass}  {row['reason']}",
                flush=True,
            )
    finally:
        cell.close()
    n = sum(r["success"] for r in rows)
    print(f"Accepted {n}/{len(rows)}", flush=True)
    return int(n != len(rows))


if __name__ == "__main__":
    sys.exit(main())
