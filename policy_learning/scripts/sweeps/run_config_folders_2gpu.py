#!/usr/bin/env python
"""Run configs from one or more folders with a small GPU worker pool."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _default_python() -> str:
    if (
        importlib.util.find_spec("numpy") is not None
        and importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("policies") is not None
    ):
        return sys.executable

    conda_env_python = Path.home() / "miniconda3" / "envs" / "robopolicy" / "bin" / "python"
    if conda_env_python.exists():
        return str(conda_env_python)
    return sys.executable


@dataclass(frozen=True)
class Job:
    config_path: Path
    out_dir: Path
    num_steps: int


@dataclass
class RunningJob:
    job: Job
    gpu: str
    process: subprocess.Popen[str]
    log_file: Any
    started_s: float


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument(
        "--config_dirs",
        nargs="+",
        default=[
            "src/policies/config/06_02_video_nearest_stride1",
            "src/policies/config/06_02_video_nearest_stride2",
        ],
        help="Config folders to scan.",
    )
    p.add_argument("--pattern", default="*.json", help="Glob pattern inside each config dir.")
    p.add_argument(
        "--gpus",
        nargs="+",
        default=["1"],
        help="GPU ids to use as workers. Each active job gets one CUDA_VISIBLE_DEVICES value.",
    )
    p.add_argument(
        "--max_per_gpu",
        type=int,
        default=2,
        help="Maximum number of training jobs to run concurrently on each GPU.",
    )
    p.add_argument(
        "--train_script",
        default="scripts/policies/test_robot_flow_trainer_v2.py",
        help="Training entrypoint.",
    )
    p.add_argument("--python", default=_default_python(), help="Python executable to use.")
    p.add_argument(
        "--skip_if_final_ckpt_exists",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip jobs whose <out_dir>/checkpoints/ckpt_final.pt already exists.",
    )
    p.add_argument(
        "--resume_latest",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pass --resume latest for each job.",
    )
    p.add_argument(
        "--allow_fresh",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow jobs without checkpoints to start from scratch.",
    )
    p.add_argument(
        "--status_every",
        type=float,
        default=30.0,
        help="Seconds between progress summaries for running jobs. Set <=0 to disable.",
    )
    p.add_argument("--dry_run", action="store_true", help="Print the schedule without launching.")
    return p


def _read_config_summary(cfg_path: Path) -> tuple[Path, int]:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    out_dir = cfg.get("logging", {}).get("out_dir")
    if not isinstance(out_dir, str) or not out_dir.strip():
        raise ValueError(f"Missing logging.out_dir in {cfg_path}")
    num_steps = cfg.get("train", {}).get("num_steps", None)
    if not isinstance(num_steps, int) or int(num_steps) <= 0:
        raise ValueError(f"Missing positive train.num_steps in {cfg_path}")
    return Path(out_dir), int(num_steps)


def _has_resume_checkpoint(out_dir: Path) -> bool:
    ckpt_dir = out_dir / "checkpoints"
    return bool(list(ckpt_dir.glob("ckpt_step_*.pt"))) or (ckpt_dir / "ckpt_final.pt").exists()


def _collect_jobs(
    config_dirs: list[str],
    pattern: str,
    *,
    skip_if_final_ckpt_exists: bool,
    resume_latest: bool,
    allow_fresh: bool,
) -> list[Job]:
    jobs: list[Job] = []
    seen: set[Path] = set()
    for config_dir_s in config_dirs:
        config_dir = Path(config_dir_s)
        for cfg_path in sorted(config_dir.glob(pattern)):
            cfg_path = cfg_path.resolve()
            if cfg_path in seen:
                continue
            seen.add(cfg_path)
            out_dir, num_steps = _read_config_summary(cfg_path)
            ckpt_final = out_dir / "checkpoints" / "ckpt_final.pt"
            if skip_if_final_ckpt_exists and ckpt_final.exists():
                print(f"[skip] {cfg_path} (found {ckpt_final})", flush=True)
                continue
            if resume_latest and not allow_fresh and not _has_resume_checkpoint(out_dir):
                print(f"[skip] {cfg_path} (no checkpoint to resume; pass --allow_fresh to train from scratch)", flush=True)
                continue
            jobs.append(Job(config_path=cfg_path, out_dir=out_dir, num_steps=num_steps))
    return jobs


def _latest_metrics(out_dir: Path) -> dict[str, Any]:
    metrics_path = out_dir / "metrics.jsonl"
    if not metrics_path.exists():
        return {}

    latest_train: dict[str, Any] = {}
    latest_val: dict[str, Any] = {}
    try:
        lines = metrics_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}

    for line in reversed(lines):
        if latest_train and latest_val:
            break
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not latest_train and "train/loss_window" in row:
            latest_train = row
        if not latest_val and "val/loss" in row:
            latest_val = row

    out: dict[str, Any] = {}
    if latest_train:
        out["step"] = int(latest_train.get("step", 0) or 0)
        out["train_loss_window"] = latest_train.get("train/loss_window")
        out["train_lr"] = latest_train.get("train/lr")
    if latest_val:
        out["val_step"] = int(latest_val.get("step", 0) or 0)
        out["val_loss"] = latest_val.get("val/loss")
    return out


def _format_float(value: Any, *, precision: int = 4) -> str:
    try:
        return f"{float(value):.{precision}g}"
    except (TypeError, ValueError):
        return "n/a"


def _print_status(running: dict[tuple[str, int], RunningJob], *, pending_count: int, done_count: int, total_jobs: int) -> None:
    if not running:
        return
    print(f"\n[status] done={done_count}/{total_jobs} pending={pending_count} running={len(running)}", flush=True)
    now = time.time()
    for (gpu, slot_idx), item in sorted(running.items()):
        metrics = _latest_metrics(item.job.out_dir)
        step = int(metrics.get("step", 0) or 0)
        progress = step / max(1, item.job.num_steps)
        elapsed_s = max(0.0, now - item.started_s)
        eta_s = (elapsed_s / max(progress, 1e-9)) - elapsed_s if step > 0 else None
        eta = "n/a" if eta_s is None else f"{eta_s / 60.0:.1f}m"
        print(
            f"  gpu={gpu} slot={slot_idx} "
            f"step={step}/{item.job.num_steps} ({progress*100.0:.1f}%) "
            f"loss_win={_format_float(metrics.get('train_loss_window'))} "
            f"val={_format_float(metrics.get('val_loss'))}@{metrics.get('val_step', 'n/a')} "
            f"eta={eta} "
            f"cfg={item.job.config_path.name}",
            flush=True,
        )


def _build_cmd(args: argparse.Namespace, job: Job) -> list[str]:
    cmd = [args.python, args.train_script, "--config", str(job.config_path)]
    if args.resume_latest:
        if not (job.out_dir / "checkpoints").exists():
            return cmd
        cmd.extend(["--resume", "latest"])
    return cmd


def _check_python(python_exe: str) -> None:
    cmd = [
        python_exe,
        "-c",
        "import sys, numpy, torch, policies; print(sys.executable)",
    ]
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise SystemExit(
            "Training Python preflight failed.\n"
            f"python: {python_exe}\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}\n"
            "Try: conda activate robopolicy, or pass "
            "--python /home/guanhua/miniconda3/envs/robopolicy/bin/python"
        )
    print(f"Using training python: {proc.stdout.strip()}", flush=True)


def _launch(args: argparse.Namespace, job: Job, gpu: str, *, slot_idx: int) -> RunningJob:
    job.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = job.out_dir / "train.stdout.log"
    log_file = log_path.open("a", encoding="utf-8", buffering=1)
    cmd = _build_cmd(args, job)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    print(f"[start gpu={gpu} slot={slot_idx}] {job.config_path}", flush=True)
    print(f"  log: {log_path}", flush=True)
    print(f"  cmd: CUDA_VISIBLE_DEVICES={gpu} {' '.join(cmd)}", flush=True)
    log_file.write(f"\n\n=== START {time.strftime('%Y-%m-%d %H:%M:%S')} gpu={gpu} slot={slot_idx} ===\n")
    log_file.write(f"cmd: CUDA_VISIBLE_DEVICES={gpu} {' '.join(cmd)}\n")
    process = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    return RunningJob(job=job, gpu=str(gpu), process=process, log_file=log_file, started_s=time.time())


def main() -> None:
    args = build_parser().parse_args()
    jobs = _collect_jobs(
        list(args.config_dirs),
        str(args.pattern),
        skip_if_final_ckpt_exists=bool(args.skip_if_final_ckpt_exists),
        resume_latest=bool(args.resume_latest),
        allow_fresh=bool(args.allow_fresh),
    )
    if not jobs:
        raise SystemExit("No jobs to run.")

    print(f"Found {len(jobs)} jobs.", flush=True)
    for i, job in enumerate(jobs, start=1):
        print(f"  {i:02d}. {job.config_path} -> {job.out_dir}", flush=True)
    if args.dry_run:
        return

    _check_python(str(args.python))

    pending = list(jobs)
    total_jobs = len(jobs)
    done_count = 0
    last_status_s = 0.0
    if int(args.max_per_gpu) <= 0:
        raise SystemExit("--max_per_gpu must be > 0")

    available_slots = [
        (str(gpu), slot_idx)
        for gpu in args.gpus
        for slot_idx in range(int(args.max_per_gpu))
    ]
    running: dict[tuple[str, int], RunningJob] = {}
    failures: list[dict[str, Any]] = []

    while pending or running:
        while pending and available_slots:
            gpu, slot_idx = available_slots.pop(0)
            running[(gpu, slot_idx)] = _launch(args, pending.pop(0), gpu, slot_idx=slot_idx)

        time.sleep(5.0)
        if float(args.status_every) > 0 and (time.time() - last_status_s) >= float(args.status_every):
            _print_status(running, pending_count=len(pending), done_count=done_count, total_jobs=total_jobs)
            last_status_s = time.time()

        for slot, item in list(running.items()):
            gpu, slot_idx = slot
            rc = item.process.poll()
            if rc is None:
                continue
            elapsed = time.time() - item.started_s
            item.log_file.write(f"=== END exit_code={rc} elapsed_s={elapsed:.1f} ===\n")
            item.log_file.close()
            (item.job.out_dir / "run_exit_code.txt").write_text(f"{int(rc)}\n", encoding="utf-8")
            print(f"[done gpu={gpu} slot={slot_idx} exit={rc} elapsed={elapsed/60.0:.1f}m] {item.job.config_path}", flush=True)
            if int(rc) != 0:
                failures.append({"config": str(item.job.config_path), "exit_code": int(rc)})
            del running[slot]
            available_slots.append(slot)
            done_count += 1

    if failures:
        print("\nFailures:", flush=True)
        for failure in failures:
            print(f"  - {failure['config']}: exit_code={failure['exit_code']}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
