from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image


DEFAULT_PROMPT_JSON = Path("data/prompts/A/A1_Speech_Naturalness.json")
DEFAULT_MOVA_DIR = Path(
    os.getenv(
        "MOVA_DIR",
        str(Path(__file__).resolve().parents[2] / "videogen" / "MOVA"),
    )
)
DEFAULT_VIDEO_MODEL_NAME = "mova720"
DEFAULT_WHITE_REF_PATH = Path("data/image/_mova_white_ref.png")


def read_log_tail(path: Path, lines: int) -> str:
    if lines <= 0 or not path.exists():
        return ""
    content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-lines:])


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_from_repo(path: Path) -> Path:
    if path.is_absolute():
        return path
    return (repo_root() / path).resolve()


def parse_id_selector(value: str | None) -> set[int] | None:
    if not value:
        return None
    selected: set[int] = set()
    for raw_part in value.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            start_raw, end_raw = part.split("-", 1)
            start = int(start_raw)
            end = int(end_raw)
            if end < start:
                raise ValueError(f"Invalid id range: {part}")
            selected.update(range(start, end + 1))
        else:
            selected.add(int(part))
    return selected


def load_prompt_samples(prompt_json: Path) -> list[dict[str, Any]]:
    data = json.loads(prompt_json.read_text(encoding="utf-8"))
    if isinstance(data, list):
        samples = data
    elif isinstance(data, dict) and isinstance(data.get("samples"), list):
        samples = data["samples"]
    else:
        raise ValueError(f"{prompt_json} must be a JSON list or an object with a samples list.")
    for index, sample in enumerate(samples, start=1):
        if not isinstance(sample, dict):
            raise ValueError(f"Sample {index} must be a JSON object.")
    return samples


def select_samples(samples: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    selected_ids = parse_id_selector(args.ids)
    selected: list[dict[str, Any]] = []
    for sample in samples:
        sample_id = int(sample.get("id"))
        if selected_ids is not None and sample_id not in selected_ids:
            continue
        if args.start_id is not None and sample_id < args.start_id:
            continue
        if args.end_id is not None and sample_id > args.end_id:
            continue
        selected.append(sample)
    if args.limit is not None:
        selected = selected[: args.limit]
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard-index must satisfy 0 <= shard_index < num_shards")
    if args.num_shards > 1:
        selected = [
            sample
            for position, sample in enumerate(selected)
            if position % args.num_shards == args.shard_index
        ]
    return selected


def resolve_relative_path(root: Path, path_text: str | None) -> Path | None:
    if not path_text:
        return None
    path = Path(path_text)
    if path.is_absolute():
        return path
    return root / path


def ensure_default_ref_image(path: Path, width: int, height: int) -> Path:
    if path.exists():
        return path
    image = Image.new("RGB", (width, height), color=(255, 255, 255))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
        return path
    except OSError as exc:
        fallback = Path(tempfile.gettempdir()) / f"havabench_mova_white_ref_{width}x{height}.png"
        if not fallback.exists():
            image.save(fallback)
        print(f"[Warn] failed to create {path}: {exc}; using {fallback}")
        return fallback


def sample_generation_mode(sample: dict[str, Any]) -> str:
    mode = str(sample.get("generation_mode") or "").strip().lower()
    if mode in {"t2v", "ti2v"}:
        return mode
    return "ti2v" if sample.get("image_path") else "t2v"


def build_jobs(args: argparse.Namespace) -> list[dict[str, Any]]:
    prompt_json = resolve_from_repo(args.prompt_json)
    output_root = resolve_from_repo(args.output_root)
    image_root = resolve_from_repo(args.image_root) if args.image_root else output_root
    default_ref_path = resolve_from_repo(args.default_ref_path)
    samples = select_samples(load_prompt_samples(prompt_json), args)
    jobs: list[dict[str, Any]] = []
    skipped: list[str] = []

    if not default_ref_path.exists():
        if args.create_default_ref:
            default_ref_path = ensure_default_ref_image(default_ref_path, args.width, args.height)
            print(f"[Info] created default white MOVA reference image: {default_ref_path}")
        else:
            raise FileNotFoundError(f"Default MOVA reference image does not exist: {default_ref_path}")

    for sample in samples:
        sample_id = int(sample.get("id"))
        prompt = sample.get(args.prompt_field)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Sample {sample_id} has no non-empty `{args.prompt_field}`.")

        video_path_text = sample.get("video_path") or sample.get("video_name")
        target_path = resolve_relative_path(output_root, video_path_text)
        if target_path is None:
            raise ValueError(f"Sample {sample_id} has no video_path or video_name.")

        if target_path.exists() and not args.overwrite:
            skipped.append(f"{sample_id}: exists {target_path}")
            continue

        mode = sample_generation_mode(sample)
        image_path = None
        if mode == "ti2v":
            image_path = resolve_relative_path(image_root, sample.get("image_path"))
            if image_path is None or not image_path.exists():
                if args.missing_image_policy == "error":
                    raise FileNotFoundError(
                        f"Sample {sample_id} is TI2V but image is missing: {image_path}. "
                        "Use --image-root, generate the images first, or set --missing-image-policy=default."
                    )
                if args.missing_image_policy == "skip":
                    skipped.append(f"{sample_id}: missing image {image_path}")
                    continue
                image_path = default_ref_path
                mode = "t2v_with_default_ref"
        else:
            image_path = default_ref_path
            mode = "t2v_with_default_ref"

        jobs.append(
            {
                "id": sample_id,
                "sample_id": sample.get("sample_id"),
                "mode": mode,
                "prompt": prompt,
                "image_path": str(image_path),
                "target_path": str(target_path),
                "seed": args.seed + (sample_id - 1) * args.seed_step,
            }
        )

    if skipped:
        print(f"[Plan] skipped {len(skipped)} sample(s):")
        for item in skipped[:20]:
            print(f"  - {item}")
        if len(skipped) > 20:
            print(f"  - ... {len(skipped) - 20} more")
    return jobs


def run_job(args: argparse.Namespace, job: dict[str, Any]) -> int:
    mova_dir = resolve_from_repo(args.mova_dir)
    target_path = Path(job["target_path"])
    target_path.parent.mkdir(parents=True, exist_ok=True)
    log_root = resolve_from_repo(args.log_root) if args.log_root else resolve_from_repo(args.output_root) / "_mova_logs"
    log_root.mkdir(parents=True, exist_ok=True)
    sample_name = str(job.get("sample_id") or job["id"]).replace("/", "_")
    log_path = log_root / f"{sample_name}.log"

    env = os.environ.copy()
    python_bin = Path(sys.executable).resolve()
    env["PATH"] = f"{python_bin.parent}:{env.get('PATH', '')}"
    env.setdefault("CUDA_VISIBLE_DEVICES", args.cuda_visible_devices)
    env["CP_SIZE"] = str(args.cp_size)
    env["CKPT_PATH"] = str(resolve_from_repo(args.ckpt_path))
    env["HEIGHT"] = str(args.height)
    env["WIDTH"] = str(args.width)
    env["NUM_FRAMES"] = str(args.num_frames)
    env["FPS"] = str(args.fps)
    env["NUM_INFERENCE_STEPS"] = str(args.num_inference_steps)
    env["CFG_SCALE"] = str(args.cfg_scale)
    env["SIGMA_SHIFT"] = str(args.sigma_shift)
    env["SEED"] = str(job["seed"])
    env["ATTN_TYPE"] = args.attn_type
    env["MASTER_PORT"] = str(args.master_port)
    env["REF_PATH"] = str(job["image_path"])
    env["OUTPUT_PATH"] = str(target_path)
    env["PROMPT"] = str(job["prompt"])
    env["OFFLOAD"] = args.offload
    env["REMOVE_VIDEO_DIT"] = str(args.remove_video_dit).lower()

    cmd = ["bash", str(mova_dir / args.run_script)]
    print(
        f"[Run] #{job['id']:03d} {job['mode']} -> {target_path} "
        f"gpu={env.get('CUDA_VISIBLE_DEVICES')} seed={job['seed']}"
    )
    if args.dry_run:
        print("      " + " ".join(shlex.quote(part) for part in cmd))
        return 0

    for attempt in range(1, args.attempts + 1):
        start = time.time()
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n===== attempt {attempt}/{args.attempts} job={job['id']} =====\n")
            proc = subprocess.run(cmd, cwd=mova_dir, env=env, stdout=log, stderr=subprocess.STDOUT)
        elapsed = time.time() - start
        if proc.returncode == 0 and target_path.exists():
            print(f"[Done] #{job['id']:03d} {target_path} ({elapsed:.1f}s)")
            return 0
        print(f"[Fail] #{job['id']:03d} attempt={attempt} exit={proc.returncode} log={log_path}")
        log_tail = read_log_tail(log_path, args.print_log_tail_lines)
        if log_tail:
            print(f"[LogTail] #{job['id']:03d} last {args.print_log_tail_lines} line(s):")
            print(log_tail)
        if attempt < args.attempts:
            time.sleep(args.retry_sleep)
    return 1


def run_controller(args: argparse.Namespace) -> int:
    jobs = build_jobs(args)
    print(f"[Plan] selected {len(jobs)} job(s)")
    for job in jobs[:20]:
        print(f"  - #{job['id']:03d} {job['mode']} -> {job['target_path']} ref={job['image_path']}")
    if len(jobs) > 20:
        print(f"  - ... {len(jobs) - 20} more")

    if args.dry_run or not jobs:
        return 0

    status = 0
    for job in jobs:
        if run_job(args, job) != 0:
            status = 1
    return status


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-json", type=Path, default=DEFAULT_PROMPT_JSON)
    parser.add_argument("--mova-dir", type=Path, default=DEFAULT_MOVA_DIR)
    parser.add_argument("--run-script", default="scripts/run_h200_single.sh")
    parser.add_argument("--output-root", type=Path, default=Path(f"data/videos/{DEFAULT_VIDEO_MODEL_NAME}"))
    parser.add_argument("--image-root", type=Path, default=Path("data/image"))
    parser.add_argument("--default-ref-path", type=Path, default=DEFAULT_WHITE_REF_PATH)
    parser.add_argument("--create-default-ref", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log-root", type=Path, default=None)
    parser.add_argument("--prompt-field", default="prompt_mova")
    parser.add_argument("--ids", default=None)
    parser.add_argument("--start-id", type=int, default=None)
    parser.add_argument("--end-id", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--missing-image-policy", choices=("error", "skip", "default"), default="default")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")

    parser.add_argument(
        "--ckpt-path",
        type=Path,
        default=Path(
            os.getenv(
                "MOVA_DIR",
                str(Path(__file__).resolve().parents[2] / "videogen" / "MOVA"),
            )
        )
        / "checkpoints"
        / "MOVA-720p",
    )
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--num-frames", type=int, default=193)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--num-inference-steps", type=int, default=25)
    parser.add_argument("--cfg-scale", type=float, default=5.0)
    parser.add_argument("--sigma-shift", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed-step", type=int, default=1)
    parser.add_argument("--attn-type", default="torch_flash")
    parser.add_argument("--offload", choices=("none", "cpu", "group"), default="none")
    parser.add_argument("--remove-video-dit", action="store_true")
    parser.add_argument("--cp-size", type=int, default=1)
    parser.add_argument("--master-port", type=int, default=6200)
    parser.add_argument("--cuda-visible-devices", default=os.getenv("CUDA_VISIBLE_DEVICES", "0"))
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--retry-sleep", type=float, default=10.0)
    parser.add_argument("--print-log-tail-lines", type=int, default=200)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return run_controller(args)


if __name__ == "__main__":
    raise SystemExit(main())
