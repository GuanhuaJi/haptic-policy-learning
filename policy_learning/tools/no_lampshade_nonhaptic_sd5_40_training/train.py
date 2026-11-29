#!/usr/bin/env python3
"""Train seeds 0/1/2 of the selected40 subset and automatically release final results."""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from common import HERE, ROOT, RUNS, SPEC, check_existing_assets, config_path, release, validate_new


def run_stage(seeds, gpu_ids, launch, finish, *, poll_interval=1.0):
    """One seed per GPU; refill freed slots, and drain running jobs on failure."""
    pending = deque(seeds)
    running = {}
    completed = []
    failures = []
    try:
        while pending or running:
            if not failures:
                for gpu in gpu_ids:
                    if gpu not in running and pending:
                        seed = pending.popleft()
                        running[gpu] = (seed, launch(seed, gpu))
            for gpu, (seed, process) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                try:
                    finish(seed, gpu, code)
                    if code:
                        failures.append(f"seed {seed}: process exit {code}")
                    else:
                        completed.append(seed)
                except Exception as exc:
                    failures.append(f"seed {seed}: {exc}")
                del running[gpu]
            if failures and not running:
                raise RuntimeError("Stage failed; later conditions were not started: " + "; ".join(failures))
            if running:
                time.sleep(poll_interval)
        return completed
    except BaseException:
        for _, process in running.values():
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for _, process in running.values():
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        raise


def gpu_uuids(requested):
    output = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"
    ], text=True)
    mapping = {}
    for line in output.strip().splitlines():
        index, uuid = [x.strip() for x in line.split(",")]
        mapping[index] = uuid
        mapping[uuid] = uuid
    result = [mapping[x] for x in requested]
    assert 1 <= len(set(result)) <= 3, "Select one to three distinct physical GPUs"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="0,1,2", help="One to three physical indices or GPU UUIDs, comma-separated")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without launching jobs or contacting GitHub")
    args = parser.parse_args()
    selected = [x.strip() for x in args.gpus.split(",") if x.strip()]
    if not (1 <= len(selected) <= 3) or len(set(selected)) != len(selected):
        parser.error("--gpus must select one to three distinct GPUs")
    if Path.cwd().resolve() != ROOT:
        parser.error("Run from repository root")
    if args.dry_run:
        print(json.dumps({"gpus": selected, "new_models": 3, "final_models": 3,
                          "stages": [{"group": g["id"], "seeds": g["new_seeds"]} for g in SPEC["groups"]]}, indent=2))
        return
    devices = gpu_uuids(selected)
    RUNS.mkdir(parents=True, exist_ok=True)
    lock = (RUNS / "scheduler.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not subprocess.check_output(["git", "diff", "--name-only", "HEAD"], cwd=ROOT, text=True).strip(), "Use a clean checkout/worktree"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    provenance = RUNS / "training_commit.txt"
    if provenance.exists():
        assert provenance.read_text().strip() == commit, "Use original code/config commit to resume"
    else:
        provenance.write_text(commit + "\n")
    check_existing_assets(release())
    # Config and prepared-data checks are done before reserving GPUs for training.
    from policies.config import load_run_config
    for g in SPEC["groups"]:
        report = json.loads((ROOT / g["data_dir"] / "conversion_report.json").read_text())
        assert len(report["episodes"]) == 40 and report["total_samples"] == g["expected_samples"]
        assert report["action_mode"] == "absolute" and not report["skipped_complete_episodes"]
        assert {e["source_episode_id"]: e["demo_key"] for e in report["episodes"]} == SPEC["original_demo_keys"]
        from policies.datasets.robot_datasetv2 import _stable_split_score
        assert sorted(e["demo_key"] for e in report["episodes"] if _stable_split_score(split_seed=5,task_slug=SPEC["task_slug"],shard_id=0,demo_key=e["demo_key"])<.1) == sorted(SPEC["val_demo_keys"])
        for seed in g["new_seeds"]:
            cfg = load_run_config(config_path(g["id"], seed))
            assert cfg.seed == seed and cfg.train.num_steps == 100000
            assert cfg.model.use_state and cfg.model.use_force and cfg.model.force_window == 64
    status = {"commit": commit, "pid": os.getpid(), "gpu_uuids": devices,
              "started_at_utc": datetime.now(timezone.utc).isoformat(), "stage": "starting", "jobs": {}}

    def save_status():
        temp = RUNS / "status.tmp"
        temp.write_text(json.dumps(status, indent=2) + "\n")
        temp.replace(RUNS / "status.json")

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    save_status()
    try:
        for g in SPEC["groups"]:
            group = g["id"]
            status["stage"] = group
            save_status()
            seeds = []
            for seed in g["new_seeds"]:
                run = ROOT / json.loads(config_path(group, seed).read_text())["logging"]["out_dir"]
                if (run / "checkpoints/ckpt_final.pt").exists():
                    validate_new(group, seed)
                    status["jobs"][f"{group}/seed{seed}"] = {"state": "verified_complete"}
                else:
                    seeds.append(seed)
            handles = {}

            def launch(seed, gpu):
                path = config_path(group, seed)
                run = ROOT / json.loads(path.read_text())["logging"]["out_dir"]
                run.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, "-u", "scripts/policies/test_robot_flow_trainer_v2.py", "--config", str(path.relative_to(ROOT))]
                if list((run / "checkpoints").glob("ckpt_step_*.pt")):
                    command.extend(["--resume", "latest"])
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES=gpu, PYTHONPATH=str(ROOT / "src"))
                for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                    env.setdefault(key, "4")
                log = (run / "train.log").open("a")
                handles[seed] = log
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                (run / "train.pid").write_text(str(process.pid) + "\n")
                status["jobs"][f"{group}/seed{seed}"] = {"state": "running", "pid": process.pid,
                    "gpu_uuid": gpu, "started_at_utc": datetime.now(timezone.utc).isoformat()}
                save_status()
                print(f"START {group} seed {seed} on {gpu}, PID {process.pid}", flush=True)
                return process

            def finish(seed, gpu, code):
                handles.pop(seed).close()
                entry = status["jobs"][f"{group}/seed{seed}"]
                entry.update(exit_code=code, ended_at_utc=datetime.now(timezone.utc).isoformat(), state="failed" if code else "checking")
                save_status()
                if not code:
                    validate_new(group, seed)
                    entry["state"] = "verified_complete"
                    save_status()

            try:
                run_stage(seeds, devices, launch, finish)
            finally:
                for f in handles.values():
                    f.close()
            # Entire condition must finish and be uploaded before the next one starts.
            status["stage"] = f"publishing:{group}"
            save_status()
            subprocess.run([sys.executable, str(HERE / "publish_results.py")], cwd=ROOT, check=True)
        status["stage"] = "complete"
    except BaseException as exc:
        status["stage"] = "stopped_or_failed"
        status["error"] = repr(exc)
        raise
    finally:
        status["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        save_status()


if __name__ == "__main__":
    main()
