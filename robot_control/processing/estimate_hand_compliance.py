#!/usr/bin/env python
"""Estimate task-specific HUMAN HAND COMPLIANCE from haptic teleoperation data.

Input : one or more raw FANUC recording dirs (each with episode_*/robot_control.csv).
Output: per-axis hand stiffness K_h (N/m), damping D_h (N.s/m), compliance C_h=1/K_h,
        fit quality R^2 -- aggregated per dataset, plus per-contact-segment ("edge")
        breakdown so square edges can be compared. Printed + saved to JSON.

Model (per axis, within haptic data only):
    The human hand is a mechanical impedance. Around the (slow) intended trajectory,
    the commanded master position (= robot `target`) deviates in response to the
    force the hand FEELS (relay-mapped robot force):
        F_felt = K_h * dx_cmd + D_h * d(dx_cmd)/dt
    where dx_cmd is the high-pass (detrended) command displacement during contact.
    Least-squares fit -> (K_h, D_h).  C_h = 1/K_h.

Key knobs (ALL configurable below or via CLI -- update and re-run, nothing hard-coded
that you cannot change):
    - Relay / haptic gain    (F_felt from F_robot)         : --relay-*
    - Robot admittance K,D    (series-compliance removal)   : --robot-k / --robot-d
    - Contact threshold        (|F|<thresh => not touching)  : --contact-thresh
    - Segment gap merge        (brief dips kept in one edge) : --gap-merge-sec
    - Detrend window           (removes slow intended motion): --detrend-win-sec
    - Reaction-lag sweep        (diagnostic for delayed peak) : --lags-ms

CAVEAT (honest): within haptic-only data the instantaneous command<->force coupling
mixes (a) feed-forward voluntary press and (b) the hand compliance we want; they cannot
be fully separated without an external reference. Numbers are best read RELATIVELY
(e.g. line vs square, edge vs edge) to test the task-specific-compliance hypothesis.
"""
from __future__ import annotations

import argparse
import csv
import json
import glob
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ===========================================================================
# DEFAULT CONFIG  (override any of these on the command line)
# ===========================================================================
HZ = 125.0
AXES = ("x", "y", "z")
NORMAL_AXIS = "z"                  # contact-normal (press) direction

# Relay / haptic-gain mapping: F_robot -> F_felt (the force the hand feels).
#   F_linear = RELAY_LINEAR_GAIN * F_robot
#   F_felt   = RELAY_NUM * F_linear / (RELAY_DEN + |F_linear|)   (sign preserved)
RELAY_LINEAR_GAIN = 0.75
RELAY_NUM = 2.0
RELAY_DEN = 2.0

# Robot admittance (per axis x,y,z). Used to model the robot's series compliance:
#   F_robot ~= K_r*(target-curr) + D_r*d(target-curr)/dt
ROBOT_K = (600.0, 600.0, 600.0)    # N/m
ROBOT_D = (20.0, 20.0, 20.0)       # N.s/m
REMOVE_ROBOT_SERIES = False        # subtract robot spring displacement (F/K_r) from command

# Contact segmentation
CONTACT_THRESH_N = 1.0             # |F_robot| below this => not touching
GAP_MERGE_SEC = 0.3               # merge contact runs separated by a shorter gap
MIN_SEGMENT_SEC = 0.5             # ignore contact runs shorter than this

# Estimation
DETREND_WIN_SEC = 0.5             # high-pass window to remove slow intended motion
LAGS_MS = (0, 40, 80, 120, 160, 200)   # reaction-lag sweep (diagnostic)

FORCE_COL = "corrected_F{a}_N"
TARGET_COL = "target_{a}_m"
CURR_COL = "curr_{a}_m"
TIME_COL = "t_perf_ns"
CMD_COL = "cmd_sent"


# ===========================================================================
@dataclass
class Cfg:
    hz: float = HZ
    relay_linear_gain: float = RELAY_LINEAR_GAIN
    relay_num: float = RELAY_NUM
    relay_den: float = RELAY_DEN
    robot_k: tuple = ROBOT_K
    robot_d: tuple = ROBOT_D
    remove_robot_series: bool = REMOVE_ROBOT_SERIES
    contact_thresh: float = CONTACT_THRESH_N
    gap_merge_sec: float = GAP_MERGE_SEC
    min_segment_sec: float = MIN_SEGMENT_SEC
    detrend_win_sec: float = DETREND_WIN_SEC
    lags_ms: tuple = LAGS_MS
    normal_axis: str = NORMAL_AXIS
    max_episodes: int | None = None
    complete_only: bool = True


def relay(F: np.ndarray, c: Cfg) -> np.ndarray:
    """F_robot -> F_felt, sign-preserving soft saturation."""
    Fl = c.relay_linear_gain * F
    return np.sign(F) * (c.relay_num * np.abs(Fl) / (c.relay_den + np.abs(Fl)))


def highpass(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1 or len(x) < win + 2:
        return x - x.mean()
    return x - np.convolve(x, np.ones(win) / win, mode="same")


def discover_episodes(dataset_dir: Path, complete_only: bool) -> list[Path]:
    meta = dataset_dir / "batch_metadata.json"
    if complete_only and meta.exists():
        m = json.load(open(meta))
        out = []
        for e in m.get("episodes", []):
            if str(e.get("status", "")) == "complete":
                ed = dataset_dir / str(e.get("episode_id", ""))
                if ed.is_dir():
                    out.append(ed)
        if out:
            return sorted(out)
    return sorted(p for p in dataset_dir.glob("episode_*") if p.is_dir())


def load_episode(ep: Path) -> dict[str, np.ndarray] | None:
    f = ep / "robot_control.csv"
    if not f.exists():
        return None
    rows = list(csv.DictReader(open(f)))
    if not rows:
        return None
    col = lambda n: np.array([float(r[n]) for r in rows], dtype=np.float64)
    d = {"t": col(TIME_COL) / 1e9, "cmd": col(CMD_COL)}
    for a in AXES:
        d[f"F{a}"] = col(FORCE_COL.format(a=a))
        d[f"t{a}"] = col(TARGET_COL.format(a=a))
        d[f"c{a}"] = col(CURR_COL.format(a=a))
    return d


def find_segments(contact: np.ndarray, gap_merge: int, min_len: int) -> list[tuple[int, int]]:
    """Contiguous contact runs, merging gaps shorter than `gap_merge`, dropping short ones."""
    idx = np.flatnonzero(contact)
    if idx.size == 0:
        return []
    runs = []
    start = prev = idx[0]
    for i in idx[1:]:
        if i - prev <= gap_merge + 1:   # within mergeable gap -> same segment
            prev = i
        else:
            runs.append((start, prev + 1))
            start = prev = i
    runs.append((start, prev + 1))
    return [(s, e) for (s, e) in runs if (e - s) >= min_len]


@dataclass
class Accum:
    # per axis: stacked [dx, ddx, F_felt] for impedance fit; and lag-sweep (dx, F_felt) pairs
    fit: dict = field(default_factory=lambda: {a: {"dx": [], "ddx": [], "F": []} for a in AXES})
    lag: dict = field(default_factory=lambda: {a: {} for a in AXES})  # axis->lag->(dx[],F[])
    n_segments: int = 0
    n_episodes: int = 0


def process_segment(seg_data: dict, c: Cfg, win: int, lags: list[int], acc: Accum, ki: dict, di: dict):
    """Detrend one contact segment, accumulate impedance-fit and lag-sweep samples."""
    dt = 1.0 / c.hz
    for ai, a in enumerate(AXES):
        cmd = seg_data[f"t{a}"].copy()
        if c.remove_robot_series:
            # remove robot series-spring displacement F/K_r from the command signal
            cmd = cmd - seg_data[f"F{a}"] / max(c.robot_k[ai], 1e-9)
        dx = highpass(cmd, win)
        ddx = np.gradient(dx) / dt
        Ff = highpass(relay(seg_data[f"F{a}"], c), win)
        acc.fit[a]["dx"].append(dx)
        acc.fit[a]["ddx"].append(ddx)
        acc.fit[a]["F"].append(Ff)
        for k in lags:
            if k == 0:
                xi, fi = dx, Ff
            else:
                xi, fi = dx[k:], Ff[:-k]
            acc.lag[a].setdefault(k, [[], []])
            acc.lag[a][k][0].append(xi)
            acc.lag[a][k][1].append(fi)


def fit_impedance(dx: np.ndarray, ddx: np.ndarray, F: np.ndarray) -> dict:
    """Least squares F = K*dx + D*ddx (no intercept). Returns K,D,C,R2."""
    A = np.stack([dx, ddx], axis=1)
    if A.shape[0] < 10:
        return {"K": float("nan"), "D": float("nan"), "C_mm_per_N": float("nan"), "R2": float("nan"), "n": int(A.shape[0])}
    coef, *_ = np.linalg.lstsq(A, F, rcond=None)
    K, D = float(coef[0]), float(coef[1])
    pred = A @ coef
    ss = float(((F - F.mean()) ** 2).sum())
    r2 = 1.0 - float(((F - pred) ** 2).sum()) / ss if ss > 0 else float("nan")
    C = (1.0 / K) if abs(K) > 1e-9 else float("nan")
    return {"K": K, "D": D, "C_mm_per_N": C * 1000.0, "R2": r2, "n": int(A.shape[0])}


def lag_slope(dx: np.ndarray, F: np.ndarray) -> tuple[float, float]:
    """Stiffness-only slope F=K*dx and R2, for the lag-sweep diagnostic."""
    d = float((dx * dx).sum())
    if d <= 0:
        return float("nan"), float("nan")
    K = float((dx * F).sum() / d)
    ss = float(((F - F.mean()) ** 2).sum())
    r2 = 1.0 - float(((F - K * dx) ** 2).sum()) / ss if ss > 0 else float("nan")
    return K, r2


def analyze_dataset(dataset_dir: Path, c: Cfg) -> dict:
    win = max(1, int(round(c.detrend_win_sec * c.hz)))
    gap = int(round(c.gap_merge_sec * c.hz))
    min_len = int(round(c.min_segment_sec * c.hz))
    lags = [int(round(t * c.hz / 1000.0)) for t in c.lags_ms]

    eps = discover_episodes(dataset_dir, c.complete_only)
    if c.max_episodes:
        eps = eps[: c.max_episodes]

    acc = Accum()
    edge_acc: dict[int, dict] = {}   # edge_index -> {axis: {dx,ddx,F}}
    ki = {a: i for i, a in enumerate(AXES)}
    di = ki

    for ep in eps:
        d = load_episode(ep)
        if d is None:
            continue
        sel = d["cmd"] == 1
        if sel.sum() < win + 30:
            sel = np.ones(len(d["t"]), bool)
        Fmag = np.sqrt(sum(d[f"F{a}"] ** 2 for a in AXES))
        contact = sel & (Fmag >= c.contact_thresh)
        segs = find_segments(contact, gap, min_len)
        if not segs:
            continue
        acc.n_episodes += 1
        for edge_i, (s, e) in enumerate(segs):
            acc.n_segments += 1
            seg = {k: d[k][s:e] for k in d}
            process_segment(seg, c, win, lags, acc, ki, di)
            # per-edge accumulation (normal axis only, to keep it focused)
            ea = edge_acc.setdefault(edge_i, {a: {"dx": [], "ddx": [], "F": []} for a in AXES})
            dt = 1.0 / c.hz
            for ai, a in enumerate(AXES):
                cmd = seg[f"t{a}"].copy()
                if c.remove_robot_series:
                    cmd = cmd - seg[f"F{a}"] / max(c.robot_k[ai], 1e-9)
                dx = highpass(cmd, win)
                ea[a]["dx"].append(dx)
                ea[a]["ddx"].append(np.gradient(dx) / dt)
                ea[a]["F"].append(highpass(relay(seg[f"F{a}"], c), win))

    # ---- aggregate impedance fit per axis ----
    result = {"dataset": dataset_dir.name, "n_episodes": acc.n_episodes,
              "n_segments": acc.n_segments, "axes": {}, "lag_sweep": {}, "edges": {}}
    for a in AXES:
        if not acc.fit[a]["dx"]:
            continue
        dx = np.concatenate(acc.fit[a]["dx"]); ddx = np.concatenate(acc.fit[a]["ddx"]); F = np.concatenate(acc.fit[a]["F"])
        result["axes"][a] = fit_impedance(dx, ddx, F)
        # lag sweep (stiffness-only) diagnostic
        sweep = {}
        for k in lags:
            xi = np.concatenate(acc.lag[a][k][0]); fi = np.concatenate(acc.lag[a][k][1])
            K, r2 = lag_slope(xi, fi)
            sweep[int(round(k * 1000.0 / c.hz))] = {"K": K, "C_mm_per_N": (1000.0 / K if abs(K) > 1e-9 else float("nan")), "R2": r2}
        result["lag_sweep"][a] = sweep
    # ---- per-edge (normal axis) ----
    for edge_i in sorted(edge_acc):
        ea = edge_acc[edge_i]
        per_axis = {}
        for a in AXES:
            dx = np.concatenate(ea[a]["dx"]); ddx = np.concatenate(ea[a]["ddx"]); F = np.concatenate(ea[a]["F"])
            per_axis[a] = fit_impedance(dx, ddx, F)
        result["edges"][edge_i] = per_axis
    return result


def print_result(res: dict, normal_axis: str) -> None:
    print("=" * 74)
    print(f" {res['dataset']}   episodes={res['n_episodes']}  contact_segments={res['n_segments']}")
    print("=" * 74)
    print(f"{'axis':<6}{'K_h (N/m)':>12}{'D_h (Ns/m)':>12}{'C_h (mm/N)':>12}{'R^2':>8}{'n':>9}")
    for a, v in res["axes"].items():
        print(f"{a:<6}{v['K']:>12.1f}{v['D']:>12.3f}{v['C_mm_per_N']:>12.2f}{v['R2']:>8.3f}{v['n']:>9}")
    na = normal_axis
    if na in res["lag_sweep"]:
        print(f"\n  reaction-lag sweep, NORMAL axis '{na}' (stiffness-only; peak at +lag => delayed reaction):")
        sweep = res["lag_sweep"][na]
        hdr = "  " + "".join(f"{f'{t}ms':>11}" for t in sorted(sweep))
        print(hdr)
        print("  C " + "".join(f"{sweep[t]['C_mm_per_N']:>11.1f}" for t in sorted(sweep)))
        print("  R2" + "".join(f"{sweep[t]['R2']:>11.3f}" for t in sorted(sweep)))
    if len(res["edges"]) > 1:
        print(f"\n  per-edge NORMAL-axis '{na}' (compare edges; tests task/edge-specific compliance):")
        print(f"  {'edge':<6}{'K_h (N/m)':>12}{'C_h (mm/N)':>12}{'R^2':>8}{'n':>9}")
        for ei in sorted(res["edges"]):
            v = res["edges"][ei][na]
            print(f"  {ei:<6}{v['K']:>12.1f}{v['C_mm_per_N']:>12.2f}{v['R2']:>8.3f}{v['n']:>9}")
    print()


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter, description=__doc__)
    p.add_argument("datasets", nargs="+", help="raw FANUC recording dir(s), e.g. /home/guanhua/line_haptic")
    p.add_argument("--hz", type=float, default=HZ)
    p.add_argument("--contact-thresh", type=float, default=CONTACT_THRESH_N)
    p.add_argument("--gap-merge-sec", type=float, default=GAP_MERGE_SEC)
    p.add_argument("--min-segment-sec", type=float, default=MIN_SEGMENT_SEC)
    p.add_argument("--detrend-win-sec", type=float, default=DETREND_WIN_SEC)
    p.add_argument("--relay-linear-gain", type=float, default=RELAY_LINEAR_GAIN)
    p.add_argument("--relay-num", type=float, default=RELAY_NUM)
    p.add_argument("--relay-den", type=float, default=RELAY_DEN)
    p.add_argument("--robot-k", type=float, nargs=3, default=list(ROBOT_K))
    p.add_argument("--robot-d", type=float, nargs=3, default=list(ROBOT_D))
    p.add_argument("--remove-robot-series", action="store_true", default=REMOVE_ROBOT_SERIES)
    p.add_argument("--normal-axis", default=NORMAL_AXIS, choices=list(AXES))
    p.add_argument("--lags-ms", type=int, nargs="+", default=list(LAGS_MS))
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--all-episodes", action="store_true", help="use all episode_* dirs (default: complete only)")
    p.add_argument("--out-json", default="", help="optional path to save results JSON")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    c = Cfg(
        hz=args.hz, relay_linear_gain=args.relay_linear_gain, relay_num=args.relay_num,
        relay_den=args.relay_den, robot_k=tuple(args.robot_k), robot_d=tuple(args.robot_d),
        remove_robot_series=bool(args.remove_robot_series), contact_thresh=args.contact_thresh,
        gap_merge_sec=args.gap_merge_sec, min_segment_sec=args.min_segment_sec,
        detrend_win_sec=args.detrend_win_sec, lags_ms=tuple(args.lags_ms),
        normal_axis=args.normal_axis, max_episodes=args.max_episodes,
        complete_only=not args.all_episodes,
    )
    print("CONFIG:", json.dumps({
        "relay": [c.relay_linear_gain, c.relay_num, c.relay_den], "robot_K": c.robot_k, "robot_D": c.robot_d,
        "remove_robot_series": c.remove_robot_series, "contact_thresh_N": c.contact_thresh,
        "gap_merge_sec": c.gap_merge_sec, "detrend_win_sec": c.detrend_win_sec, "normal_axis": c.normal_axis,
    }))
    print()
    all_res = []
    for ds in args.datasets:
        res = analyze_dataset(Path(ds), c)
        print_result(res, c.normal_axis)
        all_res.append(res)
    if args.out_json:
        json.dump({"config": vars(args), "results": all_res}, open(args.out_json, "w"), indent=2)
        print(f"Saved -> {args.out_json}")


if __name__ == "__main__":
    main()
