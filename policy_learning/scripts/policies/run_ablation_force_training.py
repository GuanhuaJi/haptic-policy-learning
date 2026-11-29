#!/usr/bin/env python
"""Scheduler for the FANUC force ablation: 16 trainings across 2 GPUs (2 jobs/GPU).

- Runs at most `--gpus` x `--per-gpu` trainings concurrently (default 2x2 = 4 slots).
- Each slot is pinned to a GPU via CUDA_VISIBLE_DEVICES.
- When a job finishes, the next queued job starts on the freed slot.
- Priority: more episodes first  ->  ep70 + dist002 (full, 8 jobs)  ->  ep50  ->  ep30.
- Live progress refresh in the terminal (step/total + loss parsed from each job's log).

You run this yourself; it launches the trainings as subprocesses. Nothing is run here.

Usage:
    cd /home/guanhua/robopolicy
    conda activate robopolicy
    python scripts/policies/run_ablation_force_training.py            # run all 16
    python scripts/policies/run_ablation_force_training.py --dry-run  # just print the plan
    python scripts/policies/run_ablation_force_training.py --gpus 0,1 --per-gpu 2
    python scripts/policies/run_ablation_force_training.py --only ep70,dist002   # subset by tier

Stop with Ctrl-C: running jobs are terminated, finished ones are kept.
"""
from __future__ import annotations

import argparse
import heapq
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

REPO = Path("/home/guanhua/robopolicy")
TRAINER = REPO / "scripts/policies/test_robot_flow_trainer_v2.py"
# These two are set from --config-dir in main(); defaults target the with-force set.
CONFIG_DIR = REPO / "src/policies/config/ablation_force"
SCHED_LOG_DIR = REPO / "runs/ablation_force/_scheduler_logs"

TASKS = ["line_haptic", "line_nonhaptic", "square_haptic", "square_nonhaptic"]
# (config suffix, nominal episode count used only for priority sorting)
TIERS = [("ep70", 70), ("dist002", 70), ("ep50", 50), ("ep30", 30)]

_PROG_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_LOSS_RE = re.compile(r"loss=([0-9.eE+\-]+)")


@dataclass
class Job:
    name: str
    config: Path
    episodes: int
    data_dir: Path | None = None
    # runtime state
    proc: subprocess.Popen | None = None
    gpu: int | None = None
    logpath: Path | None = None
    start: float | None = None
    end: float | None = None
    returncode: int | None = None


def _data_ready(job: Job) -> bool:
    """True if the job's dataset has been converted (dataset_manifest.json exists)."""
    return job.data_dir is not None and (job.data_dir / "dataset_manifest.json").exists()


def _episodes_of(stem: str) -> int:
    """Priority key parsed from a config filename stem (more episodes -> trained first)."""
    m = re.search(r"ep(\d+)", stem)
    if m:
        return int(m.group(1))
    if stem.endswith("_all") or "_all" in stem:
        return 100000          # full set -> highest priority
    if "dist002" in stem or "dist" in stem:
        return 70              # full-episode (resampled) tier, same as ep70
    return 0


def build_jobs(only_tiers: list[str] | None, config_dir: Path) -> list[Job]:
    """Auto-discover every *.json in config_dir; priority = episode count desc.

    Works for any config set (ablation ep30/50/70/dist002, draw ep20/40/60/80/all, ...).
    `only_tiers` is an optional substring filter on the filename (e.g. ep70,dist002 / ep80,all).
    """
    jobs: list[Job] = []
    for p in sorted(config_dir.glob("*.json")):
        stem = p.stem
        if only_tiers and not any(t in stem for t in only_tiers):
            continue
        data_dir = None
        try:
            cfg = json.loads(p.read_text())
            dd = cfg.get("dataset", {}).get("data_dir")
            data_dir = Path(dd) if dd else None
        except Exception:
            pass
        jobs.append(Job(name=stem, config=p, episodes=_episodes_of(stem), data_dir=data_dir))
    jobs.sort(key=lambda j: (-j.episodes, j.name))
    return jobs


def discover_new_jobs(only_tiers: list[str] | None, config_dir: Path, seen: set[str]) -> list[Job]:
    """Scan config_dir for *.json whose stem is not already known (in seen).

    Used for hot-reload: configs dropped into the folder while the scheduler is
    running are turned into new Jobs and enqueued. Names already queued/running/
    done are in `seen` and skipped.
    """
    new: list[Job] = []
    for p in sorted(config_dir.glob("*.json")):
        stem = p.stem
        if stem in seen:
            continue
        if only_tiers and not any(t in stem for t in only_tiers):
            continue
        data_dir = None
        try:
            cfg = json.loads(p.read_text())
            dd = cfg.get("dataset", {}).get("data_dir")
            data_dir = Path(dd) if dd else None
        except Exception:
            pass
        new.append(Job(name=stem, config=p, episodes=_episodes_of(stem), data_dir=data_dir))
    return new


def parse_progress(logpath: Path) -> tuple[int | None, int | None, str | None]:
    """Return (step, total, loss_str) parsed from the latest tqdm line, best-effort."""
    try:
        with open(logpath, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 8192))
            tail = f.read().decode("utf-8", errors="ignore")
    except OSError:
        return None, None, None
    # tqdm uses '\r' to update in place; split on both to find the most recent chunk.
    chunks = [c for c in re.split(r"[\r\n]", tail) if c.strip()]
    for line in reversed(chunks):
        m = _PROG_RE.search(line)
        if m and ("Training" in line or "step" in line or "%" in line):
            loss = _LOSS_RE.search(line)
            return int(m.group(1)), int(m.group(2)), (loss.group(1) if loss else None)
    return None, None, None


def fmt_dur(sec: float) -> str:
    if sec is None or sec != sec:  # None or NaN
        return "  --:--"
    sec = int(max(0, sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def job_remaining(job: Job) -> float | None:
    """Estimated seconds until THIS running job finishes, from its step rate."""
    step, total, _ = parse_progress(job.logpath)
    if not step or not total or step <= 0 or job.start is None:
        return None
    el = time.time() - job.start
    if el <= 1:
        return None
    rate = step / el                      # steps per second
    return max(0.0, (total - step) / rate)


def estimate_eta(slots: list[int], running: dict[int, Job], queue: list[Job], done: list[Job]) -> float | None:
    """Overall wall-clock ETA: simulate the queue over the parallel slots.

    Uses median completed-job duration (or running-job rate) as the per-job time,
    and per-running-job remaining from step rate.
    """
    now = time.time()
    durs = sorted((j.end - j.start) for j in done if j.end and j.start)
    tjob = durs[len(durs) // 2] if durs else None
    rem_by_slot: dict[int, float | None] = {}
    rate_full = []
    for s, j in running.items():
        step, total, _ = parse_progress(j.logpath)
        el = now - (j.start or now)
        if step and total and step > 0 and el > 1:
            rate = step / el
            rate_full.append(total / rate)
            rem_by_slot[s] = max(0.0, (total - step) / rate)
        else:
            rem_by_slot[s] = None
    if tjob is None and rate_full:
        rate_full.sort(); tjob = rate_full[len(rate_full) // 2]
    if tjob is None:
        return None
    free = []
    for s in range(len(slots)):
        if s in running:
            r = rem_by_slot.get(s)
            free.append(r if r is not None else max(0.0, tjob - (now - (running[s].start or now))))
        else:
            free.append(0.0)
    heapq.heapify(free)
    for _ in range(len(queue)):
        t = heapq.heappop(free)
        heapq.heappush(free, t + tjob)
    return max(free) if free else 0.0


def render(t0: float, slots: list[int], running: dict[int, Job], queue: list[Job], done: list[Job]) -> None:
    sys.stdout.write("\033[2J\033[H")  # clear screen, home
    total = len(running) + len(queue) + len(done)
    eta = estimate_eta(slots, running, queue, done)
    print("=" * 86)
    print(f" FANUC force ablation scheduler   elapsed {fmt_dur(time.time() - t0)}"
          f"   done {len(done)}/{total}   running {len(running)}   queued {len(queue)}"
          f"   ETA(all) ~ {fmt_dur(eta)}")
    print("=" * 86)
    print(f"{'SLOT':<5}{'GPU':<4}{'JOB':<28}{'STEP':>14}{'LOSS':>10}{'RUNNING':>10}{'ETA':>10}")
    print("-" * 86)
    for s in range(len(slots)):
        j = running.get(s)
        if j is None:
            print(f"g{slots[s]}s{s:<3}{slots[s]:<4}{'(idle)':<28}{'':>14}{'':>10}{'':>10}{'':>10}")
            continue
        step, tot, loss = parse_progress(j.logpath)
        step_s = f"{step}/{tot}" if step is not None else "starting..."
        loss_s = loss if loss else "-"
        rem = job_remaining(j)
        print(f"g{slots[s]}s{s:<3}{slots[s]:<4}{j.name:<28}{step_s:>14}{loss_s:>10}"
              f"{fmt_dur(time.time()-j.start):>10}{fmt_dur(rem):>10}")
    print("-" * 86)
    waiting = [j.name for j in queue if not _data_ready(j)]
    ready_q = [j.name for j in queue if _data_ready(j)]
    print("QUEUE (ready):", ", ".join(ready_q) if ready_q else "(none)")
    if waiting:
        print(f"WAITING for data ({len(waiting)}):", ", ".join(waiting))
    if done:
        print("DONE :", ", ".join(f"{j.name}{'' if j.returncode==0 else f'(FAIL rc={j.returncode})'}" for j in done))
    print("\n(Hot-reload ON: drop new *.json into the config dir and they auto-enqueue."
          " Ctrl-C stops running jobs, keeps finished ones.)", flush=True)


def launch(job: Job, gpu: int, resume: bool = False) -> None:
    SCHED_LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    job.logpath = SCHED_LOG_DIR / f"{job.name}.{ts}.log"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    logf = open(job.logpath, "w", buffering=1)
    cmd = [sys.executable, str(TRAINER), "--config", str(job.config)]
    if resume:
        cmd += ["--resume", "latest"]   # continue each job from its newest checkpoint
    job.proc = subprocess.Popen(
        cmd, cwd=str(REPO), env=env, stdout=logf, stderr=subprocess.STDOUT,
    )
    job.gpu = gpu
    job.start = time.time()


def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--gpus", default="0,1", help="comma-separated GPU ids to use from the start")
    ap.add_argument("--per-gpu", type=int, default=2, help="concurrent trainings per GPU")
    ap.add_argument("--add-gpus", default="", help="extra GPU ids to ADD after --add-after seconds (e.g. 0)")
    ap.add_argument("--add-after", type=float, default=3600.0, help="seconds before adding --add-gpus")
    ap.add_argument("--config-dir", default=str(CONFIG_DIR),
                    help="directory of run configs to schedule (e.g. .../ablation_force or .../ablation_noforce)")
    ap.add_argument("--only", default="", help="comma-separated tiers to run (ep70,dist002,ep50,ep30); default all")
    ap.add_argument("--first", default="",
                    help="comma-separated config names (exact stems) to run FIRST, in the given order. "
                         "They grab the earliest free slots (lowest GPU ids first).")
    ap.add_argument("--resume", action="store_true", help="resume each job from its latest checkpoint")
    ap.add_argument("--refresh", type=float, default=5.0, help="display refresh seconds")
    ap.add_argument("--watch", action="store_true",
                    help="stay alive after the queue drains, polling config-dir for newly added configs "
                         "(Ctrl-C to stop). Hot-reload of new configs is always on while jobs run.")
    ap.add_argument("--rescan-interval", type=float, default=60.0,
                    help="seconds between hot-reload scans of config-dir for newly added configs")
    ap.add_argument("--dry-run", action="store_true", help="print the planned schedule and exit")
    args = ap.parse_args()

    global SCHED_LOG_DIR
    config_dir = Path(args.config_dir)
    SCHED_LOG_DIR = REPO / "runs" / config_dir.name / "_scheduler_logs"
    gpus = [int(g) for g in str(args.gpus).split(",") if g.strip() != ""]
    only = [t for t in str(args.only).split(",") if t.strip()] or None
    first = [s.strip() for s in str(args.first).split(",") if s.strip()]

    def job_sort_key(j: Job) -> tuple:
        # --first names (exact stem match) rank ahead of everything, in the given order
        rank = first.index(j.name) if j.name in first else len(first)
        return (rank, -j.episodes, j.name)

    jobs = build_jobs(only, config_dir)
    jobs.sort(key=job_sort_key)

    # validate configs exist
    missing = [str(j.config) for j in jobs if not j.config.exists()]
    if missing:
        print("ERROR: missing config(s):\n  " + "\n  ".join(missing)); sys.exit(1)

    # slot -> gpu mapping, e.g. gpus=[0,1], per_gpu=2 -> [0,0,1,1]
    slots: list[int] = [g for g in gpus for _ in range(int(args.per_gpu))]
    add_gpus = [int(g) for g in str(args.add_gpus).split(",") if g.strip() != ""]
    later_slots: list[int] = [g for g in add_gpus for _ in range(int(args.per_gpu))]

    n_ready = sum(_data_ready(j) for j in jobs)
    print(f"Planned order ({len(jobs)} jobs; {n_ready} data-ready, {len(jobs)-n_ready} waiting for conversion):")
    for i, j in enumerate(jobs):
        flag = "" if _data_ready(j) else "  [WAITING FOR DATA]"
        print(f"  {i+1:>2}. {j.name:<28} ep~{j.episodes}  {j.config.name}{flag}")
    print(f"\nSlots ({len(slots)}): " + ", ".join(f"g{slots[s]}s{s}" for s in range(len(slots))))
    if later_slots:
        print(f"Will ADD GPUs {add_gpus} ({len(later_slots)} slots) after {args.add_after:.0f}s.")
    if args.dry_run:
        print("\n--dry-run: nothing launched."); return

    queue = list(jobs)
    seen: set[str] = {j.name for j in jobs}   # every name ever created (queued/running/done)
    running: dict[int, Job] = {}
    done: list[Job] = []
    t0 = time.time()
    last_rescan = t0
    try:
        while True:
            # hot-reload: pick up any NEW *.json dropped into config_dir while running.
            # Scanned at most once per --rescan-interval (not every display refresh).
            if (time.time() - last_rescan) >= float(args.rescan_interval):
                last_rescan = time.time()
                fresh = discover_new_jobs(only, config_dir, seen)
                if fresh:
                    for j in fresh:
                        seen.add(j.name)
                    queue.extend(fresh)
                    queue.sort(key=job_sort_key)
                    print(f"[+] Picked up {len(fresh)} new config(s): "
                          f"{', '.join(j.name for j in fresh)}", flush=True)
            # delayed GPU activation: add more slots after add_after seconds
            if later_slots and (time.time() - t0) >= float(args.add_after):
                slots.extend(later_slots)
                print(f"[+] Added GPUs {add_gpus} ({len(later_slots)} more slots) at "
                      f"{fmt_dur(time.time()-t0)}.", flush=True)
                later_slots = []
            # fill idle slots with the highest-priority job whose dataset is READY.
            # Jobs whose dataset hasn't been converted yet are left in the queue and
            # picked up automatically once conversion finishes (no crash, no manual reorder).
            for s in range(len(slots)):
                if s in running:
                    continue
                idx = next((i for i, j in enumerate(queue) if _data_ready(j)), None)
                if idx is None:
                    break  # nothing launchable right now (rest are waiting for data)
                job = queue.pop(idx)
                launch(job, slots[s], resume=bool(args.resume))
                running[s] = job
            # poll
            for s, job in list(running.items()):
                rc = job.proc.poll()
                if rc is not None:
                    job.returncode = rc
                    job.end = time.time()
                    done.append(job)
                    del running[s]
            render(t0, slots, running, queue, done)
            if not queue and not running:
                if args.watch:
                    time.sleep(float(args.refresh))
                    continue   # stay alive, keep polling config-dir for new configs
                break
            time.sleep(float(args.refresh))
    except KeyboardInterrupt:
        print("\nInterrupted - terminating running jobs...")
        for job in running.values():
            if job.proc and job.proc.poll() is None:
                job.proc.terminate()
        for job in running.values():
            try:
                job.proc.wait(timeout=20)
            except Exception:
                job.proc.kill()
        return

    render(t0, slots, running, queue, done)
    fails = [j for j in done if j.returncode != 0]
    print(f"\nALL DONE. {len(done)-len(fails)}/{len(done)} succeeded.")
    if fails:
        print("FAILED jobs (check their logs under runs/ablation_force/_scheduler_logs/):")
        for j in fails:
            print(f"  {j.name}  rc={j.returncode}  log={j.logpath}")


if __name__ == "__main__":
    main()
