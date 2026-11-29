#!/usr/bin/env python3
"""Summarize pen-to-command-to-robot position latency from an admittance CSV."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


def magnitude(values: tuple[float, float, float]) -> float:
    return math.sqrt(sum(value * value for value in values))


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return float("nan")
    values = sorted(values)
    index = round((len(values) - 1) * fraction)
    return values[index]


def read_rows(path: Path) -> list[dict[str, float]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {
            "rtos_state_rx_perf_ns",
            "win_pose_to_rtos_ms",
            "target_x_m",
            "target_y_m",
            "target_z_m",
            "cmd_x_m",
            "cmd_y_m",
            "cmd_z_m",
            "curr_x_m",
            "curr_y_m",
            "curr_z_m",
            "cmd_sent",
        }
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"{path} lacks instrumentation columns: {', '.join(sorted(missing))}"
            )

        rows = []
        for raw in reader:
            try:
                if int(raw["cmd_sent"]) != 1:
                    continue
                timestamp_ns = int(raw["rtos_state_rx_perf_ns"])
                target = tuple(float(raw[f"target_{axis}_m"]) for axis in "xyz")
                command = tuple(float(raw[f"cmd_{axis}_m"]) for axis in "xyz")
                current = tuple(float(raw[f"curr_{axis}_m"]) for axis in "xyz")
                wait_ms = float(raw["win_pose_to_rtos_ms"])
            except (KeyError, TypeError, ValueError):
                continue
            rows.append(
                {
                    "t_ns": timestamp_ns,
                    "target": target,
                    "command": command,
                    "current": current,
                    "wait_ms": wait_ms,
                }
            )
    return rows


def estimate_lag(rows: list[dict[str, float]], max_lag_ms: float) -> tuple[float, float]:
    """Return (lag_ms, mse) for current-vs-command nearest-sample alignment."""
    if len(rows) < 4:
        return float("nan"), float("nan")
    times = [row["t_ns"] for row in rows]
    signal_span = magnitude(rows[-1]["command"]) - magnitude(rows[0]["command"])
    if abs(signal_span) < 1e-5:
        return float("nan"), float("nan")

    period_ns = percentile(
        [float(b - a) for a, b in zip(times, times[1:]) if b > a], 0.5
    )
    if not math.isfinite(period_ns) or period_ns <= 0:
        return float("nan"), float("nan")

    best_lag_ns = 0
    best_mse = float("inf")
    max_lag_ns = max(0, int(max_lag_ms * 1_000_000.0))
    lag_ns = 0
    while lag_ns <= max_lag_ns:
        errors = []
        for index, row in enumerate(rows):
            desired_time = times[index] - lag_ns
            nearest = min(range(index + 1), key=lambda candidate: abs(times[candidate] - desired_time))
            if abs(times[nearest] - desired_time) <= period_ns:
                errors.append(
                    magnitude(
                        tuple(
                            row["current"][axis] - rows[nearest]["command"][axis]
                            for axis in range(3)
                        )
                    )
                )
        if errors:
            mse = sum(error * error for error in errors) / len(errors)
            if mse < best_mse:
                best_mse = mse
                best_lag_ns = lag_ns
        lag_ns += max(1, int(period_ns))
    return best_lag_ns / 1_000_000.0, best_mse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--max-lag-ms", type=float, default=1000.0)
    args = parser.parse_args()

    rows = read_rows(args.csv)
    if not rows:
        raise SystemExit("No cmd_sent=1 rows found; hold the pedal during the test.")

    periods_ms = [
        (b["t_ns"] - a["t_ns"]) / 1_000_000.0
        for a, b in zip(rows, rows[1:])
        if b["t_ns"] > a["t_ns"]
    ]
    target_command_mm = [
        magnitude(tuple(1000.0 * (row["target"][axis] - row["command"][axis]) for axis in range(3)))
        for row in rows
    ]
    command_current_mm = [
        magnitude(tuple(1000.0 * (row["command"][axis] - row["current"][axis]) for axis in range(3)))
        for row in rows
    ]
    waits = [row["wait_ms"] for row in rows if math.isfinite(row["wait_ms"])]
    lag_ms, lag_mse = estimate_lag(rows, args.max_lag_ms)

    print(f"rows={len(rows)}")
    print(
        "rtos_period_ms: "
        f"median={percentile(periods_ms, .50):.3f} "
        f"p95={percentile(periods_ms, .95):.3f} "
        f"rate={1000.0 / percentile(periods_ms, .50):.1f} Hz"
    )
    print(
        "win_pose_to_rtos_ms: "
        f"median={percentile(waits, .50):.3f} "
        f"p95={percentile(waits, .95):.3f}"
    )
    print(
        "target_to_command_error_mm: "
        f"median={percentile(target_command_mm, .50):.3f} "
        f"p95={percentile(target_command_mm, .95):.3f}"
    )
    print(
        "command_to_robot_error_mm: "
        f"median={percentile(command_current_mm, .50):.3f} "
        f"p95={percentile(command_current_mm, .95):.3f}"
    )
    if math.isfinite(lag_ms):
        print(f"estimated_command_to_robot_lag_ms={lag_ms:.1f} mse_m2={lag_mse:.6g}")
    else:
        print("estimated_command_to_robot_lag_ms=unavailable (insufficient motion)")


if __name__ == "__main__":
    main()
