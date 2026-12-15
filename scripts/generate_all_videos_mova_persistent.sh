#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MOVA_ROOT="${MOVA_ROOT:-$ROOT/videogen/MOVA}"
PYTHON_BIN="${PYTHON:-python3}"
CKPT_PATH="${CKPT_PATH:-${MOVA_ROOT}/checkpoints/MOVA-720p}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT}/data/videos/mova720}"
RUN_ROOT="${RUN_ROOT:-${ROOT}/outputs/mova_generation_20260726/full_persistent}"
WORKERS="${WORKERS:-8}"
SEED="${SEED:-42}"
SEED_STEP="${SEED_STEP:-1}"
OVERWRITE="${OVERWRITE:-0}"
MASTER_PORT="${MASTER_PORT:-6700}"

mkdir -p "${RUN_ROOT}/manifests" "${RUN_ROOT}/logs" "${RUN_ROOT}/status"

ROOT="${ROOT}" OUTPUT_ROOT="${OUTPUT_ROOT}" RUN_ROOT="${RUN_ROOT}" \
WORKERS="${WORKERS}" SEED="${SEED}" SEED_STEP="${SEED_STEP}" \
OVERWRITE="${OVERWRITE}" "${PYTHON_BIN}" - <<'PY'
from __future__ import annotations

import json
import os
from pathlib import Path

from PIL import Image

root = Path(os.environ["ROOT"])
output_root = Path(os.environ["OUTPUT_ROOT"])
run_root = Path(os.environ["RUN_ROOT"])
workers = int(os.environ["WORKERS"])
seed = int(os.environ["SEED"])
seed_step = int(os.environ["SEED_STEP"])
overwrite = os.environ["OVERWRITE"].lower() in {"1", "true", "yes"}
default_ref = root / "data/image/_mova_white_ref.png"
if not default_ref.is_file():
    default_ref.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (1280, 720), (255, 255, 255)).save(default_ref)

jobs = []
for path in sorted((root / "data/prompts").glob("*/*.json")):
    package = json.loads(path.read_text(encoding="utf-8"))
    metric_id = package["metric_id"]
    for sample in package["samples"]:
        target = output_root / sample["video_path"]
        if target.is_file() and target.stat().st_size > 0 and not overwrite:
            continue
        image_text = sample.get("image_path")
        if str(sample.get("generation_mode") or "").lower() == "ti2v" and image_text:
            ref_path = root / "data/image" / image_text
            if not ref_path.is_file():
                raise FileNotFoundError(ref_path)
        else:
            ref_path = default_ref
        prompt = sample.get("prompt_mova") or sample.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Missing MOVA prompt: {metric_id}/{sample['sample_id']}")
        jobs.append(
            {
                "metric_id": metric_id,
                "sample_id": sample["sample_id"],
                "prompt": prompt,
                "ref_path": str(ref_path),
                "output_path": str(target),
                "seed": seed + (int(sample["id"]) - 1) * seed_step,
            }
        )

shards = [[] for _ in range(workers)]
for index, job in enumerate(jobs):
    shards[index % workers].append(job)
for index, shard in enumerate(shards):
    path = run_root / "manifests" / f"worker_{index}.json"
    path.write_text(json.dumps(shard, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
summary = {
    "selected_jobs": len(jobs),
    "workers": workers,
    "jobs_per_worker": [len(shard) for shard in shards],
    "output_root": str(output_root),
    "overwrite": overwrite,
}
(run_root / "plan.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
print(json.dumps(summary, ensure_ascii=False))
PY

export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
export PYTHONPATH="${MOVA_ROOT}:${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

pids=()
for worker in $(seq 0 $((WORKERS - 1))); do
  (
    export CUDA_VISIBLE_DEVICES="${worker}"
    exec torchrun \
      --nproc_per_node=1 \
      --master_addr=127.0.0.1 \
      --master_port="$((MASTER_PORT + worker))" \
      "${ROOT}/src/video_generation/mova_batch_worker.py" \
      --manifest "${RUN_ROOT}/manifests/worker_${worker}.json" \
      --status-jsonl "${RUN_ROOT}/status/worker_${worker}.jsonl" \
      --ckpt-path "${CKPT_PATH}"
  ) >"${RUN_ROOT}/logs/worker_${worker}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done

date -u +"%Y-%m-%dT%H:%M:%SZ" >"${RUN_ROOT}/finished_at_utc.txt"
printf '%s\n' "${status}" >"${RUN_ROOT}/exit_code.txt"
exit "${status}"
