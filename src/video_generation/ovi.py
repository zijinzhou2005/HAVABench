from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from video_generation.generation_receipt import (
    remove_generation_receipt,
    write_generation_receipt,
)


DEFAULT_PROMPT_JSON = Path("data/prompts/A/A1_Speech_Naturalness.json")
DEFAULT_OVI_DIR = Path(
    os.getenv("OVI_DIR", str(Path(__file__).resolve().parents[2] / "videogen" / "Ovi"))
)
DEFAULT_VIDEO_MODEL_NAME = "ovi"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_from_repo(path: Path) -> Path:
    if path.is_absolute():
        return path
    return (repo_root() / path).resolve()


def resolve_relative_path(root: Path, path_text: str | None) -> Path | None:
    if not path_text:
        return None
    path = Path(path_text)
    if path.is_absolute():
        return path
    return root / path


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


def sample_generation_mode(sample: dict[str, Any]) -> str:
    mode = str(sample.get("generation_mode") or "").strip().lower()
    if mode in {"t2v", "ti2v", "i2v"}:
        return "i2v" if mode in {"ti2v", "i2v"} else "t2v"
    return "i2v" if sample.get("image_path") else "t2v"


def build_jobs(args: argparse.Namespace) -> list[dict[str, Any]]:
    prompt_json = resolve_from_repo(args.prompt_json)
    output_root = resolve_from_repo(args.output_root)
    image_root = resolve_from_repo(args.image_root) if args.image_root else output_root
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
        if mode == "i2v":
            image_path = resolve_relative_path(image_root, sample.get("image_path"))
            if image_path is None or not image_path.exists():
                if args.missing_image_policy == "error":
                    raise FileNotFoundError(
                        f"Sample {sample_id} is I2V but image is missing: {image_path}. "
                        "Use --image-root, generate images first, or set --missing-image-policy."
                    )
                if args.missing_image_policy == "skip":
                    skipped.append(f"{sample_id}: missing image {image_path}")
                    continue
                image_path = None
                mode = "t2v"

        jobs.append(
            {
                "id": sample_id,
                "sample_id": sample.get("sample_id"),
                "mode": mode,
                "prompt": prompt,
                "prompt_field": args.prompt_field,
                "image_path": str(image_path) if image_path else None,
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


def build_ovi_config(args: argparse.Namespace):
    from omegaconf import OmegaConf

    config_path = resolve_from_ovi(args.ovi_dir, args.config_file)
    cfg = OmegaConf.load(config_path)
    cfg.ckpt_dir = str(resolve_from_ovi(args.ovi_dir, args.ckpt_dir))
    cfg.output_dir = str(resolve_from_repo(args.output_root))
    cfg.model_name = args.model_name
    cfg.mode = "t2v"
    cfg.video_frame_height_width = [args.height, args.width]
    cfg.sample_steps = args.sample_steps
    cfg.solver_name = args.solver_name
    cfg.shift = args.shift
    cfg.sp_size = 1
    cfg.audio_guidance_scale = args.audio_guidance_scale
    cfg.video_guidance_scale = args.video_guidance_scale
    cfg.slg_layer = args.slg_layer
    cfg.cpu_offload = args.cpu_offload
    cfg.fp8 = args.fp8
    cfg.qint8 = args.qint8
    cfg.each_example_n_times = 1
    cfg.video_negative_prompt = args.video_negative_prompt
    cfg.audio_negative_prompt = args.audio_negative_prompt
    return cfg


def resolve_from_ovi(ovi_dir: Path, path: Path) -> Path:
    if path.is_absolute():
        return path
    return (resolve_from_repo(ovi_dir) / path).resolve()


def prepare_ovi_imports(ovi_dir: Path) -> Path:
    resolved = resolve_from_repo(ovi_dir)
    if not resolved.is_dir():
        raise FileNotFoundError(f"Ovi directory does not exist: {resolved}")
    if str(resolved) not in sys.path:
        sys.path.insert(0, str(resolved))
    return resolved


def init_ovi_engine(args: argparse.Namespace):
    import torch
    from ovi.distributed_comms.parallel_states import initialize_sequence_parallel_state
    from ovi.ovi_fusion_engine import OviFusionEngine

    torch.cuda.set_device(0)
    initialize_sequence_parallel_state(1)
    cfg = build_ovi_config(args)
    return OviFusionEngine(config=cfg, device=0, target_dtype=torch.bfloat16)


def run_job(args: argparse.Namespace, engine: Any, job: dict[str, Any]) -> None:
    from ovi.utils.io_utils import save_video

    target_path = Path(job["target_path"])
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists() and not args.overwrite:
        print(f"[Skip] #{job['id']:03d} exists: {target_path}")
        return
    if args.overwrite:
        target_path.unlink(missing_ok=True)
        remove_generation_receipt(target_path)

    video_frame_height_width = [args.height, args.width] if job["mode"] == "t2v" else None
    print(
        f"[Run] #{job['id']:03d} {job['mode']} -> {target_path} "
        f"gpu={os.getenv('CUDA_VISIBLE_DEVICES', 'all')} seed={job['seed']}"
    )
    start = time.time()
    generated_video, generated_audio, generated_image = engine.generate(
        text_prompt=job["prompt"],
        image_path=job.get("image_path"),
        video_frame_height_width=video_frame_height_width,
        seed=int(job["seed"]),
        solver_name=args.solver_name,
        sample_steps=args.sample_steps,
        shift=args.shift,
        video_guidance_scale=args.video_guidance_scale,
        audio_guidance_scale=args.audio_guidance_scale,
        slg_layer=args.slg_layer,
        video_negative_prompt=args.video_negative_prompt,
        audio_negative_prompt=args.audio_negative_prompt,
    )
    save_video(str(target_path), generated_video, generated_audio, fps=args.fps, sample_rate=args.sample_rate)
    if generated_image is not None and args.save_generated_image:
        generated_image.save(target_path.with_suffix(".png"))
    write_generation_receipt(
        media_path=target_path,
        job=job,
        model="ovi",
        generator_config={
            "height": args.height,
            "width": args.width,
            "fps": args.fps,
            "sample_steps": args.sample_steps,
            "seed": job["seed"],
        },
    )
    elapsed = time.time() - start
    print(f"[Saved] #{job['id']:03d} {target_path} ({elapsed:.1f}s)")


def run_controller(args: argparse.Namespace) -> int:
    jobs = build_jobs(args)
    print(f"[Plan] selected {len(jobs)} job(s)")
    for job in jobs[:20]:
        image_note = f", image={job['image_path']}" if job.get("image_path") else ""
        print(f"  - #{job['id']:03d} {job['mode']} -> {job['target_path']}{image_note}")
    if len(jobs) > 20:
        print(f"  - ... {len(jobs) - 20} more")

    if args.dry_run or not jobs:
        return 0

    ovi_dir = prepare_ovi_imports(args.ovi_dir)
    os.chdir(ovi_dir)
    engine = init_ovi_engine(args)

    status = 0
    for index, job in enumerate(jobs, start=1):
        print(f"[Generate] {index}/{len(jobs)} #{job['id']:03d}")
        last_error: Exception | None = None
        for attempt in range(1, args.attempts + 1):
            try:
                if args.attempts > 1:
                    print(f"[Attempt] #{job['id']:03d} {attempt}/{args.attempts}")
                run_job(args, engine, job)
                last_error = None
                break
            except Exception as error:
                last_error = error
                if attempt < args.attempts:
                    print(f"[Retry] #{job['id']:03d} failed: {error}; retry in {args.retry_sleep}s.")
                    time.sleep(args.retry_sleep)
        if last_error is not None:
            status = 1
            print(f"[Fail] #{job['id']:03d}: {last_error}")
    return status


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate HAVABench videos with Ovi from prompt JSON.")
    parser.add_argument("--prompt-json", type=Path, default=DEFAULT_PROMPT_JSON)
    parser.add_argument("--ovi-dir", type=Path, default=DEFAULT_OVI_DIR)
    parser.add_argument("--config-file", type=Path, default=Path("ovi/configs/inference/inference_fusion.yaml"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("ckpts"))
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
        help="Root directory for I2V reference images. sample.image_path is appended under this root.",
    )
    parser.add_argument("--prompt-field", default="prompt_ovi")
    parser.add_argument("--ids", help="Comma-separated ids or ranges, e.g. 1,3,10-12.")
    parser.add_argument("--start-id", type=int)
    parser.add_argument("--end-id", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--missing-image-policy", choices=("error", "skip", "t2v"), default="error")
    parser.add_argument("--model-name", default="960x960_10s")
    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--sample-steps", type=int, default=50)
    parser.add_argument("--solver-name", default="unipc")
    parser.add_argument("--shift", type=float, default=5.0)
    parser.add_argument("--audio-guidance-scale", type=float, default=3.0)
    parser.add_argument("--video-guidance-scale", type=float, default=4.0)
    parser.add_argument("--slg-layer", type=int, default=11)
    parser.add_argument("--video-negative-prompt", default="jitter, bad hands, blur, distortion")
    parser.add_argument("--audio-negative-prompt", default="robotic, muffled, echo, distorted")
    parser.add_argument("--seed", type=int, default=103)
    parser.add_argument("--seed-step", type=int, default=1)
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--fp8", action="store_true")
    parser.add_argument("--qint8", action="store_true")
    parser.add_argument("--save-generated-image", action="store_true")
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
