#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON:-/inspire/hdd/project/qproject-fundationmodel/public/zijin/miniconda3/envs/mova/bin/python}"

# Editable defaults. For normal use, change TARGET only: A1, A2, AV1, VT2, etc.
TARGET="${TARGET:-A1}"
if [[ "${1:-}" =~ ^[A-Z]+[0-9]+$ ]]; then
  TARGET="$1"
  shift
fi

MOVA_ROOT="${MOVA_ROOT:-/inspire/hdd/project/qproject-fundationmodel/public/zijin/videogen/MOVA}"
SGLANG_BIN="${SGLANG_BIN:-/inspire/hdd/project/qproject-fundationmodel/public/zijin/miniconda3/envs/mova/bin/sglang}"
MODEL_PATH="${MODEL_PATH:-/inspire/hdd/project/qproject-fundationmodel/public/zijin/checkpoints/MOVA-720p}"

TARGET_GROUP="${TARGET%%[0-9]*}"
PROMPT_JSON="${PROMPT_JSON:-}"
if [[ -z "$PROMPT_JSON" ]]; then
  mapfile -t prompt_matches < <(find "$ROOT/data/prompts/$TARGET_GROUP" -maxdepth 1 -type f -name "${TARGET}_*.json" | sort)
  if (( ${#prompt_matches[@]} != 1 )); then
    echo "Expected exactly one prompt JSON for TARGET=$TARGET, found ${#prompt_matches[@]}." >&2
    printf '  %s\n' "${prompt_matches[@]}" >&2
    exit 2
  fi
  PROMPT_JSON="${prompt_matches[0]#$ROOT/}"
fi

OUTPUT_ROOT="${OUTPUT_ROOT:-data/videos/mova720_sglang}"
IMAGE_ROOT="${IMAGE_ROOT:-data/image}"
PROMPT_FIELD="${PROMPT_FIELD:-prompt_mova}"
DEFAULT_REF_PATH="${DEFAULT_REF_PATH:-data/image/_mova_white_ref.png}"
MISSING_IMAGE_POLICY="${MISSING_IMAGE_POLICY:-default}"

IDS="${IDS:-}"
START_ID="${START_ID:-}"
END_ID="${END_ID:-}"
LIMIT="${LIMIT:-}"
OVERWRITE="${OVERWRITE:-1}"
DRY_RUN="${DRY_RUN:-0}"

# Native SGLang multi-GPU for one sample at a time. This is not 8 single-GPU replicas.
NUM_GPUS="${NUM_GPUS:-8}"
RING_DEGREE="${RING_DEGREE:-2}"
ULYSSES_DEGREE="${ULYSSES_DEGREE:-4}"
TP="${TP:-1}"

HEIGHT="${HEIGHT:-720}"
WIDTH="${WIDTH:-1280}"
NUM_FRAMES="${NUM_FRAMES:-193}"
FPS="${FPS:-24}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-25}"
SEED="${SEED:-42}"
SEED_STEP="${SEED_STEP:-1}"
ENABLE_TORCH_COMPILE="${ENABLE_TORCH_COMPILE:-true}"

export TARGET MOVA_ROOT SGLANG_BIN MODEL_PATH PROMPT_JSON OUTPUT_ROOT IMAGE_ROOT PROMPT_FIELD
export DEFAULT_REF_PATH MISSING_IMAGE_POLICY IDS START_ID END_ID LIMIT OVERWRITE DRY_RUN
export NUM_GPUS RING_DEGREE ULYSSES_DEGREE TP HEIGHT WIDTH NUM_FRAMES FPS
export NUM_INFERENCE_STEPS SEED SEED_STEP ENABLE_TORCH_COMPILE

echo "TARGET=$TARGET"
echo "PROMPT_JSON=$PROMPT_JSON"

cd "$ROOT"

exec "$PYTHON_BIN" - "$@" <<'PY'
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image


def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return default if value in (None, "") else int(value)


def repo_path(text: str) -> Path:
    path = Path(text)
    return path if path.is_absolute() else (Path.cwd() / path).resolve()


def child_path(root: Path, text: str | None) -> Path | None:
    if not text:
        return None
    path = Path(text)
    return path if path.is_absolute() else root / path


def parse_ids(text: str) -> set[int] | None:
    if not text:
        return None
    out: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = [int(x) for x in part.split("-", 1)]
            out.update(range(start, end + 1))
        else:
            out.add(int(part))
    return out


def load_samples(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    samples = data["samples"] if isinstance(data, dict) and isinstance(data.get("samples"), list) else data
    if not isinstance(samples, list):
        raise ValueError(f"{path} must be a list or contain a samples list")
    return samples


def ensure_ref(path: Path, width: int, height: int) -> Path:
    if path.exists():
        return path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (width, height), (255, 255, 255)).save(path)
        return path
    except OSError:
        fallback = Path(tempfile.gettempdir()) / f"havabench_mova_white_ref_{width}x{height}.png"
        if not fallback.exists():
            Image.new("RGB", (width, height), (255, 255, 255)).save(fallback)
        return fallback


prompt_json = repo_path(os.environ["PROMPT_JSON"])
output_root = repo_path(os.environ["OUTPUT_ROOT"])
image_root = repo_path(os.environ["IMAGE_ROOT"])
default_ref = ensure_ref(repo_path(os.environ["DEFAULT_REF_PATH"]), env_int("WIDTH", 1280), env_int("HEIGHT", 720))
selected_ids = parse_ids(os.getenv("IDS", ""))
start_id = os.getenv("START_ID")
end_id = os.getenv("END_ID")
limit = os.getenv("LIMIT")
start_id_i = int(start_id) if start_id else None
end_id_i = int(end_id) if end_id else None
limit_i = int(limit) if limit else None
prompt_field = os.environ["PROMPT_FIELD"]
overwrite = env_bool("OVERWRITE", True)
dry_run = env_bool("DRY_RUN", False)
missing_image_policy = os.environ["MISSING_IMAGE_POLICY"]

jobs = []
for sample in load_samples(prompt_json):
    sample_id = int(sample["id"])
    if selected_ids is not None and sample_id not in selected_ids:
        continue
    if start_id_i is not None and sample_id < start_id_i:
        continue
    if end_id_i is not None and sample_id > end_id_i:
        continue

    prompt = sample.get(prompt_field)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"sample {sample_id} has no non-empty {prompt_field}")

    video_text = sample.get("video_path") or sample.get("video_name")
    target = child_path(output_root, video_text)
    if target is None:
        raise ValueError(f"sample {sample_id} has no video_path/video_name")
    if target.exists() and not overwrite:
        continue

    mode = str(sample.get("generation_mode") or "").lower()
    image = child_path(image_root, sample.get("image_path"))
    if mode != "ti2v" and not image:
        image = default_ref
    if image is None or not image.exists():
        if missing_image_policy == "error":
            raise FileNotFoundError(f"sample {sample_id} image missing: {image}")
        if missing_image_policy == "skip":
            continue
        image = default_ref

    jobs.append((sample_id, prompt, image, target))
    if limit_i is not None and len(jobs) >= limit_i:
        break

print(f"[Plan] {len(jobs)} job(s) from {prompt_json}")
for sample_id, _, image, target in jobs[:20]:
    print(f"  - #{sample_id:03d} -> {target} ref={image}")
if len(jobs) > 20:
    print(f"  - ... {len(jobs) - 20} more")

sglang = os.environ["SGLANG_BIN"]
mova_root = os.environ["MOVA_ROOT"]
base = [
    sglang,
    "generate",
    "--model-path", os.environ["MODEL_PATH"],
    "--adjust-frames", "false",
    "--num-gpus", os.environ["NUM_GPUS"],
    "--ring-degree", os.environ["RING_DEGREE"],
    "--ulysses-degree", os.environ["ULYSSES_DEGREE"],
    "--tp-size", os.environ["TP"],
    "--num-frames", os.environ["NUM_FRAMES"],
    "--height", os.environ["HEIGHT"],
    "--width", os.environ["WIDTH"],
    "--fps", os.environ["FPS"],
    "--num-inference-steps", os.environ["NUM_INFERENCE_STEPS"],
    "--save-output",
]
if env_bool("ENABLE_TORCH_COMPILE", True):
    base.append("--enable-torch-compile")
extra = sys.argv[1:]

status = 0
for sample_id, prompt, image, target in jobs:
    target.parent.mkdir(parents=True, exist_ok=True)
    seed = env_int("SEED", 42) + (sample_id - 1) * env_int("SEED_STEP", 1)
    cmd = base + [
        "--prompt", prompt,
        "--image-path", str(image),
        "--seed", str(seed),
        "--output-path", str(target.parent),
        "--output-file-name", target.name,
    ] + extra
    print(f"[Run] #{sample_id:03d} seed={seed} -> {target}")
    print("      " + " ".join(shlex.quote(x) for x in cmd))
    if dry_run:
        continue
    proc = subprocess.run(cmd, cwd=mova_root)
    if proc.returncode != 0:
        status = proc.returncode
        print(f"[Fail] #{sample_id:03d} exit={proc.returncode}", file=sys.stderr)
        break
    if not target.exists():
        print(f"[Warn] #{sample_id:03d} finished but expected file not found: {target}", file=sys.stderr)

sys.exit(status)
PY
