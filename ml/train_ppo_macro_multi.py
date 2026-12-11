# 链路 4 · 多模型训练入口。每个任务复用宏 PPO 的训练函数，并发模式各自持有环境池；轮转模式按更新数切段，用续训检查点衔接。
"""Train multiple macro PPO models in one Python process.

Concurrent jobs own separate Node pools. Round-robin jobs release their pool
and model tensors after each turn and load the standard resume checkpoint on
their next turn. A turn boundary restarts the environments, just like a resume.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock

import torch

import train_ppo_macro as ppo


@dataclass
class Job:
    name: str
    flags: list[str]
    args: argparse.Namespace
    start_update: int
    resume: Path | None = None


def job_flags(overrides):
    flags = []
    for key, value in overrides.items():
        key = key.replace("_", "-")
        key = "updates" if key == "total-updates" else key
        if value is None:
            continue
        if isinstance(value, bool):
            if key in ("pipeline", "behavior-telemetry"):
                flags.append(f"--{key}" if value else f"--no-{key}")
            elif key in ("verify-parity", "reset-best-on-resume"):
                if value:
                    flags.append(f"--{key}")
            else:
                raise ValueError(f"{key} is not a boolean training flag")
        elif key == "opp-chars" and isinstance(value, list):
            flags.extend(("--opp-chars", ",".join(map(str, value))))
        elif isinstance(value, list):
            if not value or key not in ("anchor-models", "human-opp-models"):
                raise ValueError(f"{key} must use the single-trainer flag format")
            flags.extend((f"--{key}", *map(str, value)))
        elif isinstance(value, (str, float, int)):
            flags.append(f"--{key}={value}")
        else:
            raise ValueError(f"Invalid job override {key}")
    return flags


def load_jobs(config, defaults, schedule):
    entries = json.loads(config.read_text(encoding="utf-8-sig"))
    if (
        not isinstance(entries, list)
        or len(entries) < 2
        or (schedule == "concurrent" and len(entries) > 4)
    ):
        raise ValueError("Configure 2–4 concurrent jobs or at least 2 round-robin jobs")
    jobs, names, outputs = [], set(), set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each job must be an object")
        overrides = dict(entry)
        name = overrides.pop("name", None)
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Each job needs a unique, nonempty name")
        names.add(name)
        if overrides.get("out_tag") is None and overrides.get("out-tag") is None:
            overrides["out_tag"] = name
        flags = [*defaults, *job_flags(overrides)]
        disabled = {
            key
            for key in ("verify_parity", "reset_best_on_resume")
            if overrides.get(key, overrides.get(key.replace("_", "-"))) is False
        }
        disabled_flags = {f"--{key.replace('_', '-')}" for key in disabled}
        flags = [flag for flag in flags if flag not in disabled_flags]
        args = ppo.args_for_run(flags)
        for key in disabled:
            setattr(args, key, False)
        saved = getattr(args, "resume_state", None)
        start = saved["update"] if saved else 0
        if start >= args.total_updates:
            raise ValueError(f"{name} needs --updates above its last completed update {start}")
        # Reserve both possible stems before any actor writes its artifacts.
        paths = {
            os.path.normcase(str(args.out_dir.resolve() / f"{tag}{suffix}"))
            for tag in (args.out_tag, f"youmu_{args.out_tag}")
            for suffix in ("", "_final", "_metrics", "_resume", "_pool")
        }
        if paths & outputs:
            raise ValueError(f"Job output tags overlap for {name}")
        outputs.update(paths)
        if schedule == "round-robin" and saved is not None:
            del args.resume_state
        jobs.append(Job(name, flags, args, start))
    return jobs


def run_jobs(jobs, schedule, chunk_updates, device, stop, results):
    def turn(job, end=None, lock=None):
        args = job.args
        print(f"Macro PPO job: {job.name}", flush=True)
        continuing = job.resume is not None
        if continuing:
            args = ppo.args_for_run([*job.flags, "--resume-ckpt", str(job.resume)])
            args.reset_best_on_resume = False
        elif schedule == "round-robin" and args.resume_ckpt:
            args.resume_state = ppo.args_for_run(job.flags).resume_state
        report = ppo.run_training(
            args,
            device,
            stop,
            compute_lock=lock,
            end_update=end,
            force_resume=True,
            continuing=continuing,
        )
        stem = args.out_dir.resolve() / args.model_stem
        job.resume = stem.with_name(f"{stem.name}_resume.pt")
        rows = [row for row in report["updates"] if row["update"] > job.start_update]
        results[job.name] = {
            "metrics": str(stem.with_name(f"{stem.name}_metrics.json")),
            "resume": str(job.resume),
            "lastUpdate": rows[-1]["update"],
            "selectedUpdate": report["selectedUpdate"],
            "cleanWorkerShutdown": report["cleanWorkerShutdown"],
            "updates": [
                {
                    key: row[key]
                    for key in ("update", "updateSec", "macroSteps", "gameFrames", "gameFps")
                }
                for row in rows
            ],
        }
        return rows[-1]["update"]

    if schedule == "concurrent":
        lock = Lock()

        def run(job):
            if not stop.is_set():
                try:
                    turn(job, lock=lock)
                except BaseException:
                    stop.set()
                    raise

        with ThreadPoolExecutor(
            max_workers=len(jobs), thread_name_prefix="macro-train"
        ) as executor:
            futures = [executor.submit(run, job) for job in jobs]
            for future in as_completed(futures):
                future.result()
        return

    # 进度按任务单独推进；某个任务达到目标更新数后，后续轮次只调度尚未完成的任务。
    progress = {job.name: job.start_update for job in jobs}
    while not stop.is_set():
        for job in jobs:
            current = progress[job.name]
            if stop.is_set():
                return
            if current < job.args.total_updates:
                progress[job.name] = turn(job, current + chunk_updates)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        if all(progress[job.name] >= job.args.total_updates for job in jobs):
            return


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog="Other flags are shared defaults from train_ppo_macro.py.",
    )
    parser.add_argument(
        "--jobs-config",
        type=Path,
        required=True,
        help="JSON array of named jobs and single-trainer overrides. Updates are absolute on resume.",
    )
    parser.add_argument("--schedule", choices=("concurrent", "round-robin"), default="concurrent")
    parser.add_argument(
        "--round-robin-chunk",
        "--chunk-updates",
        dest="chunk_updates",
        type=ppo.positive_int,
        default=1,
        help="Updates per round-robin turn before saving and releasing its worker pool",
    )
    parser.add_argument("--out-dir", type=Path)
    opts, defaults = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    if opts.out_dir is not None:
        defaults[:0] = ["--out-dir", str(opts.out_dir)]
    try:
        jobs = load_jobs(opts.jobs_config, defaults, opts.schedule)
        device = ppo.training_device(jobs[0].args)
        limits = ("torch_threads", "gpu_mem_fraction", "process_priority")
        first = jobs[0].args
        if any(
            ppo.training_device(job.args) != device
            or any(getattr(job.args, key) != getattr(first, key) for key in limits)
            for job in jobs[1:]
        ):
            raise ValueError(
                "All jobs must share --device, --torch-threads, --gpu-mem-fraction and --process-priority"
            )
    except (ValueError, OSError) as error:
        parser.error(str(error))

    ppo.check_gae()
    ppo.configure_training(
        next((job.args for job in jobs if job.args.rollout_infer_device == "cpu"), first), device
    )
    stop, results = Event(), {}
    started = time.perf_counter()
    status = "failed"
    summary_dir = opts.out_dir if opts.out_dir is not None else first.out_dir
    summary_dir.mkdir(parents=True, exist_ok=True)
    try:
        with ppo.training_signals(stop):
            run_jobs(jobs, opts.schedule, opts.chunk_updates, device, stop, results)
        status = "interrupted" if stop.is_set() else "completed"
    finally:
        wall = time.perf_counter() - started
        rows = [row for result in results.values() for row in result["updates"]]
        ppo.json_atomic(
            summary_dir / "multi_run_summary.json",
            {
                "status": status,
                "schedule": opts.schedule,
                "chunkUpdates": opts.chunk_updates,
                "device": str(device),
                "pythonPid": os.getpid(),
                "wallSeconds": wall,
                "gameFps": sum(row["gameFrames"] for row in rows) / wall,
                "macroStepsPerSec": sum(row["macroSteps"] for row in rows) / wall,
                "jobs": {job.name: results.get(job.name) for job in jobs},
            },
        )


if __name__ == "__main__":
    main()
