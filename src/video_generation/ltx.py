from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


DEFAULT_PROMPT_JSON = Path("data/prompts/A/A1_SpeechNaturalness.json")
DEFAULT_LTX_DIR = Path(os.getenv("LTX_DIR", "/home/chatgpt9/repos/magi/LTX-2"))
DEFAULT_VIDEO_MODEL_NAME = "ltx23"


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


def sample_generation_mode(sample: dict[str, Any]) -> str:
    mode = str(sample.get("generation_mode") or "").strip().lower()
    if mode in {"t2v", "ti2v"}:
        return mode
    return "ti2v" if sample.get("image_path") else "t2v"


def build_jobs(args: argparse.Namespace) -> list[dict[str, Any]]:
    prompt_json = resolve_from_repo(args.prompt_json)
    output_root = resolve_from_repo(args.output_root)
    image_root = resolve_from_repo(args.image_root) if args.image_root else output_root
    tmp_root = resolve_from_repo(args.tmp_root) if args.tmp_root else output_root / "_ltx_tmp"
    samples = select_samples(load_prompt_samples(prompt_json), args)
    jobs: list[dict[str, Any]] = []
    skipped: list[str] = []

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
                        "Use --image-root, generate the images first, or set --missing-image-policy."
                    )
                if args.missing_image_policy == "skip":
                    skipped.append(f"{sample_id}: missing image {image_path}")
                    continue
                image_path = None
                mode = "t2v"

        temp_path = None
        if args.crop_to_1080:
            temp_path = tmp_root / Path(str(video_path_text)).with_suffix(".raw_1088.mp4")

        jobs.append(
            {
                "id": sample_id,
                "sample_id": sample.get("sample_id"),
                "mode": mode,
                "prompt": prompt,
                "image_path": str(image_path) if image_path else None,
                "target_path": str(target_path),
                "raw_output_path": str(temp_path) if temp_path else str(target_path),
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


def run_command(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("[Run] " + " ".join(shlex.quote(part) for part in cmd))
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def crop_raw_video(args: argparse.Namespace, raw_path: Path, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(raw_path),
        "-vf",
        f"crop={args.crop_width}:{args.crop_height}:{args.crop_x}:{args.crop_y}",
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-c:v",
        args.crop_codec,
        "-crf",
        str(args.crop_crf),
        "-preset",
        args.crop_preset,
        "-c:a",
        "copy",
        str(target_path),
    ]
    run_command(cmd)


def build_ltx_env(args: argparse.Namespace, job: dict[str, Any]) -> dict[str, str]:
    env = os.environ.copy()
    env["PROMPT"] = str(job["prompt"])
    env["OUTPUT_PATH"] = str(job["raw_output_path"])
    env["HEIGHT"] = str(args.height)
    env["WIDTH"] = str(args.width)
    env["NUM_FRAMES"] = str(args.num_frames)
    env["FRAME_RATE"] = str(args.frame_rate)
    env["SEED"] = str(job["seed"])
    env["ENHANCE_PROMPT"] = str(args.enhance_prompt).lower()
    env["USE_FP8_CAST"] = str(args.use_fp8_cast).lower()
    image_path = job.get("image_path")
    if image_path:
        env["IMAGE_PATH"] = str(image_path)
    else:
        env["IMAGE_PATH"] = ""

    optional_env = {
        "CHECKPOINT_ROOT": args.checkpoint_root,
        "DISTILLED_CHECKPOINT_PATH": args.distilled_checkpoint_path,
        "SPATIAL_UPSAMPLER_PATH": args.spatial_upsampler_path,
        "GEMMA_ROOT": args.gemma_root,
    }
    for name, value in optional_env.items():
        if value:
            env[name] = str(resolve_from_repo(value) if isinstance(value, Path) else value)
    return env


def run_job(args: argparse.Namespace, ltx_dir: Path, run_script: Path, job: dict[str, Any]) -> None:
    target_path = Path(job["target_path"])
    raw_output_path = Path(job["raw_output_path"])
    target_path.parent.mkdir(parents=True, exist_ok=True)
    raw_output_path.parent.mkdir(parents=True, exist_ok=True)

    if target_path.exists() and not args.overwrite:
        print(f"[Skip] #{job['id']:03d} exists: {target_path}")
        return
    if args.overwrite:
        for path in {target_path, raw_output_path}:
            if path.exists():
                path.unlink()

    env = build_ltx_env(args, job)
    cmd = ["bash", str(run_script)]
    last_error: Exception | None = None
    for attempt in range(1, args.attempts + 1):
        try:
            if args.attempts > 1:
                print(f"[Attempt] #{job['id']:03d} {attempt}/{args.attempts}")
            raw_output_path.unlink(missing_ok=True)
            if args.crop_to_1080:
                target_path.unlink(missing_ok=True)
            run_command(cmd, cwd=ltx_dir, env=env)
            if not raw_output_path.exists():
                raise FileNotFoundError(f"Expected LTX output was not found: {raw_output_path}")
            if args.crop_to_1080:
                crop_raw_video(args, raw_output_path, target_path)
                if not target_path.exists():
                    raise FileNotFoundError(f"Expected cropped output was not found: {target_path}")
                if args.delete_raw_after_crop and raw_output_path != target_path:
                    raw_output_path.unlink(missing_ok=True)
            last_error = None
            break
        except Exception as error:
            last_error = error
            if attempt >= args.attempts:
                break
            print(f"[Retry] #{job['id']:03d} failed: {error}; retry in {args.retry_sleep}s.")
            time.sleep(args.retry_sleep)
    if last_error is not None:
        raise last_error

    print(f"[Saved] #{job['id']:03d} {target_path}")


def run_controller(args: argparse.Namespace) -> int:
    jobs = build_jobs(args)
    print(f"[Plan] selected {len(jobs)} job(s)")
    for job in jobs[:20]:
        image_note = f", image={job['image_path']}" if job.get("image_path") else ""
        crop_note = f" -> crop {args.crop_width}x{args.crop_height}" if args.crop_to_1080 else ""
        print(f"  - #{job['id']:03d} {job['mode']} -> {job['target_path']}{image_note}{crop_note}")
    if len(jobs) > 20:
        print(f"  - ... {len(jobs) - 20} more")

    if args.dry_run or not jobs:
        return 0

    if (args.num_frames - 1) % 8 != 0:
        raise ValueError(f"LTX requires NUM_FRAMES = 8*K + 1, got {args.num_frames}.")

    ltx_dir = resolve_from_repo(args.ltx_dir)
    if not ltx_dir.is_dir():
        raise FileNotFoundError(f"LTX directory does not exist: {ltx_dir}")

    run_script = ltx_dir / args.run_script
    if not run_script.exists():
        raise FileNotFoundError(f"LTX run script does not exist: {run_script}")

    for index, job in enumerate(jobs, start=1):
        print(f"[Generate] {index}/{len(jobs)} #{job['id']:03d} mode={job['mode']}")
        run_job(args, ltx_dir, run_script, job)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate HAVABench videos with LTX from prompt JSON.")
    parser.add_argument("--prompt-json", type=Path, default=DEFAULT_PROMPT_JSON)
    parser.add_argument("--ltx-dir", type=Path, default=DEFAULT_LTX_DIR)
    parser.add_argument("--run-script", default="run_ltx2_distilled.sh")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/videos") / DEFAULT_VIDEO_MODEL_NAME,
        help="Root directory for generated videos. sample.video_path is appended under this root.",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=Path("data/image"),
        help="Root directory for TI2V reference images. sample.image_path is appended under this root.",
    )
    parser.add_argument("--tmp-root", type=Path, help="Temporary raw output root. Defaults to <output-root>/_ltx_tmp.")
    parser.add_argument("--prompt-field", default="prompt")
    parser.add_argument("--ids", help="Comma-separated ids or ranges, e.g. 1,3,10-12.")
    parser.add_argument("--start-id", type=int)
    parser.add_argument("--end-id", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--missing-image-policy", choices=("error", "skip", "t2v"), default="error")
    parser.add_argument("--height", type=int, default=1088)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--num-frames", type=int, default=193)
    parser.add_argument("--frame-rate", type=int, default=24)
    parser.add_argument("--crop-to-1080", action="store_true")
    parser.add_argument("--crop-width", type=int, default=1920)
    parser.add_argument("--crop-height", type=int, default=1080)
    parser.add_argument("--crop-x", type=int, default=0)
    parser.add_argument("--crop-y", type=int, default=4)
    parser.add_argument("--crop-codec", default="libx264")
    parser.add_argument("--crop-crf", type=int, default=18)
    parser.add_argument("--crop-preset", default="slow")
    parser.add_argument("--delete-raw-after-crop", action="store_true")
    parser.add_argument("--enhance-prompt", action="store_true")
    parser.add_argument("--use-fp8-cast", action="store_true")
    parser.add_argument("--checkpoint-root", type=Path)
    parser.add_argument("--distilled-checkpoint-path", type=Path)
    parser.add_argument("--spatial-upsampler-path", type=Path)
    parser.add_argument("--gemma-root", type=Path)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--seed-step", type=int, default=1)
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--retry-sleep", type=float, default=10.0)
    parser.add_argument(
        "--num-shards",
        type=int,
        default=int(os.getenv("NUM_SHARDS", "1")),
        help="Split selected samples into this many data-parallel shards.",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=int(os.getenv("SHARD_INDEX", "0")),
        help="0-based shard index for data-parallel sample splitting.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.attempts < 1:
        raise ValueError("--attempts must be >= 1")
    return run_controller(args)


if __name__ == "__main__":
    raise SystemExit(main())
