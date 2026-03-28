#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from collections import deque
from datetime import datetime
from pathlib import Path


THIS_DIR = Path(__file__).resolve().parent
GENERATE_SCRIPT = THIS_DIR / "generate_from_json.py"
DEFAULT_RUNS_DIR = THIS_DIR / "runs"
DEFAULT_ERROR_TAIL_LINES = 80


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch 8 independent LTX2.3 generation workers, one per GPU."
    )
    parser.add_argument(
        "--gpus",
        default="0,1,2,3,4,5,6,7",
        help="Comma-separated GPU ids to use. Default: 0,1,2,3,4,5,6,7",
    )
    parser.add_argument(
        "--python-bin",
        default=sys.executable,
        help="Python binary used to launch generate_from_json.py. Default: current python",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=DEFAULT_RUNS_DIR,
        help="Directory used to store worker logs. Default: videogen/LTX2.3/runs",
    )
    parser.add_argument(
        "--label",
        default="",
        help="Optional run label used in the log directory name.",
    )
    parser.add_argument(
        "--error-tail-lines",
        type=int,
        default=DEFAULT_ERROR_TAIL_LINES,
        help="When a worker fails, print the last N log lines to stderr. Default: 80",
    )
    return parser


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = build_parser()
    args, passthrough = parser.parse_known_args()
    return args, passthrough


def build_run_dir(runs_dir: Path, label: str) -> Path:
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    if label:
        safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in label)
        name = f"{timestamp}__{safe}"
    else:
        name = timestamp
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def read_log_tail(path: Path, max_lines: int) -> list[str]:
    if max_lines <= 0 or not path.exists():
        return []

    tail: deque[str] = deque(maxlen=max_lines)
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            tail.append(line.rstrip("\n"))
    return list(tail)


def print_failure_details(gpu_id: str, log_path: Path, command: list[str], tail_lines: int) -> None:
    print(f"gpu{gpu_id} failed. command: {shlex.join(command)}", file=sys.stderr, flush=True)
    print(f"gpu{gpu_id} log: {log_path}", file=sys.stderr, flush=True)

    lines = read_log_tail(log_path, tail_lines)
    if not lines:
        print(f"gpu{gpu_id} log is empty or unavailable.", file=sys.stderr, flush=True)
        return

    print(f"----- gpu{gpu_id} last {len(lines)} log lines -----", file=sys.stderr, flush=True)
    for line in lines:
        print(line, file=sys.stderr, flush=True)
    print(f"----- end gpu{gpu_id} log -----", file=sys.stderr, flush=True)


def main() -> None:
    args, passthrough = parse_args()
    gpu_ids = [part.strip() for part in args.gpus.split(",") if part.strip()]
    if not gpu_ids:
        raise ValueError("No GPU ids were provided.")

    run_dir = build_run_dir(args.runs_dir, args.label)
    num_shards = len(gpu_ids)
    processes: list[tuple[str, subprocess.Popen, Path, list[str]]] = []

    for shard_index, gpu_id in enumerate(gpu_ids):
        log_path = run_dir / f"gpu{gpu_id}.log"
        command = [
            args.python_bin,
            str(GENERATE_SCRIPT),
            "--run",
            "--num-shards",
            str(num_shards),
            "--shard-index",
            str(shard_index),
            "--worker-label",
            f"gpu{gpu_id}",
            *passthrough,
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        env["PYTHONUNBUFFERED"] = "1"
        with log_path.open("w", encoding="utf-8") as handle:
            process = subprocess.Popen(
                command,
                stdout=handle,
                stderr=subprocess.STDOUT,
                cwd=THIS_DIR,
                env=env,
            )
        processes.append((gpu_id, process, log_path, command))
        print(f"launched gpu{gpu_id}: pid={process.pid} log={log_path}", flush=True)

    failed = False
    for gpu_id, process, log_path, command in processes:
        return_code = process.wait()
        if return_code != 0:
            failed = True
            print_failure_details(gpu_id, log_path, command, args.error_tail_lines)
        print(f"gpu{gpu_id} finished with code={return_code} log={log_path}", flush=True)

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
