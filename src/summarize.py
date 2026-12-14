"""Compare matched trials. Read the archived CSV or fresh JSON, with no simulator dependencies."""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[1] / "results" / "trials.csv"
# Inputs sampled before the trial. Actual push time and bowl drift depend on the policy.
SETUP = (
    "order",
    "light",
    "a_xy",
    "a_yaw",
    "b_xy",
    "b_yaw",
    "start_xy",
    "delay",
    "when",
    "delta_s",
    "force",
)
MEASURES = (
    "success",
    "seconds",
    "grams",
    "held",
    "wait_s",
    "receiver_share",
    "adjusted",
    "pull_back",
    "recovery",
    "bowl_mm",
    "empty_mm",
    "shift_mm",
    "reason",
)


def compact(row):
    """Keep enough data to check the pairing and reproduce the reported metrics."""
    out = {key: row[key] for key in ("mode", "method", "seed", *MEASURES, *SETUP)}
    for key in ("a_xy", "b_xy", "start_xy"):
        out[key] = json.dumps(out[key], separators=(",", ":"))
    out["count_a"], out["count_b"] = row["actual"]
    out["pick_mm"] = next(
        (v.get("position_mm") for v in row["vision_errors"] if v["purpose"] == "pick"), None
    )
    out["end_max_mm"] = max(
        (phase["last_sample_max_mm"] for phase in row["tracking"]), default=None
    )
    return {key: "" if value is None else str(value) for key, value in out.items()}


def read_run(path):
    args = json.loads((path / "manifest.json").read_bytes())["arguments"]
    for seed in range(args["seed"], args["seed"] + args["trials"]):
        r = json.loads((path / f"{seed}.json").read_bytes())
        if r["seed"] != seed or any(r[k] != args[k] for k in ("mode", "method", "light")):
            raise ValueError(f"Inconsistent run metadata in {path}/{seed}.json")
        yield compact(r)


def group(rows):
    if not rows:
        raise ValueError("No trials found")
    groups = defaultdict(dict)
    setups = {}
    for row in rows:
        mode, method, seed = row["mode"], row["method"], int(row["seed"])
        block = groups[mode, method]
        if seed in block:
            raise ValueError(f"Duplicate: {mode}/{method}/{seed}")
        setup = tuple(row[k] for k in SETUP)
        if setups.setdefault((mode, seed), setup) != setup:
            raise ValueError(f"Different scene parameters: {mode}/{seed}")
        block[seed] = row

    expected = {}
    for (mode, method), block in groups.items():
        if expected.setdefault(mode, set(block)) != set(block):
            raise ValueError(f"Different seed sets for {mode}/{method}")
    return groups


def metric(samples, key, fmt, fn=statistics.mean):
    values = [float(r[key]) for r in samples if r[key] != ""]
    return format(fn(values), fmt) if values else "-"


def summarize(rows):
    print("Mode        Method        Passed   Held    Mean time     Share   Pick error   Max end")
    for (mode, method), block in group(rows).items():
        samples = list(block.values())
        count = len(samples)
        passed = sum(r["success"] == "True" for r in samples)
        held = sum(r["held"] == "True" for r in samples)

        print(
            f"{mode:<12}{method:<14}{f'{passed}/{count}':<9}{f'{held}/{count}':<8}"
            f"{metric(samples, 'seconds', '.2f'):>6} s  {metric(samples, 'receiver_share', '.1%'):>8}"
            f"{metric(samples, 'pick_mm', '.3f'):>9} mm  {metric(samples, 'end_max_mm', '.3f', max):>6} mm"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--csv", type=Path, help="Trial table (default: results/trials.csv)")
    source.add_argument("--runs", type=Path, nargs="+", help="One or more run directories")
    p.add_argument("--save", type=Path, help="Also save a new CSV of the input trials")
    args = p.parse_args()
    if args.runs:
        rows = [row for path in args.runs for row in read_run(path)]
    else:
        with (args.csv or REFERENCE).open(encoding="utf-8-sig", newline="") as src:
            rows = list(csv.DictReader(src))
    summarize(rows)
    if args.save:
        with args.save.open("x", encoding="utf-8", newline="") as dst:
            writer = csv.DictWriter(dst, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
