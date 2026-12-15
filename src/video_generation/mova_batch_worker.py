from __future__ import annotations

import argparse
import gc
import json
import os
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from PIL import Image
from torch.distributed.device_mesh import DeviceMesh

from mova.datasets.transforms.custom import crop_and_resize
from mova.diffusion.pipelines.pipeline_mova import MOVA
from mova.utils.data import save_video_with_audio


NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
    "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--status-jsonl", type=Path, required=True)
    parser.add_argument("--ckpt-path", type=Path, required=True)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--num-frames", type=int, default=193)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--num-inference-steps", type=int, default=25)
    parser.add_argument("--cfg-scale", type=float, default=5.0)
    parser.add_argument("--sigma-shift", type=float, default=5.0)
    return parser.parse_args()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_status(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        handle.flush()


def load_manifest(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Manifest must be a JSON list: {path}")
    return payload


def main() -> int:
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    dist.init_process_group(
        backend="nccl",
        device_id=torch.device("cuda", local_rank),
    )
    torch.cuda.set_device(local_rank)
    mesh = DeviceMesh(
        "cuda",
        torch.arange(dist.get_world_size()).view(1, 1),
        mesh_dim_names=("dp", "cp"),
    )

    jobs = load_manifest(args.manifest)
    append_status(
        args.status_jsonl,
        {
            "event": "worker_start",
            "time": now(),
            "manifest": str(args.manifest),
            "jobs": len(jobs),
        },
    )
    pipe = MOVA.from_pretrained(args.ckpt_path, torch_dtype=torch.bfloat16)
    pipe.to(torch.device("cuda", local_rank))
    append_status(
        args.status_jsonl,
        {"event": "model_loaded", "time": now(), "jobs": len(jobs)},
    )

    failures = 0
    for index, job in enumerate(jobs, start=1):
        target = Path(job["output_path"])
        if target.is_file() and target.stat().st_size > 0:
            append_status(
                args.status_jsonl,
                {
                    "event": "skip_existing",
                    "time": now(),
                    "index": index,
                    "total": len(jobs),
                    "sample_id": job["sample_id"],
                    "output_path": str(target),
                },
            )
            continue
        started = now()
        try:
            image = Image.open(job["ref_path"]).convert("RGB")
            ref_image = crop_and_resize(
                image,
                height=args.height,
                width=args.width,
            )
            video, audio = pipe(
                prompt=job["prompt"],
                negative_prompt=NEGATIVE_PROMPT,
                num_frames=args.num_frames,
                image=ref_image,
                height=args.height,
                width=args.width,
                video_fps=args.fps,
                num_inference_steps=args.num_inference_steps,
                sigma_shift=args.sigma_shift,
                cfg_scale=args.cfg_scale,
                seed=int(job["seed"]),
                cp_mesh=mesh["cp"],
                remove_video_dit=False,
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.stem + ".partial.mp4")
            temporary.unlink(missing_ok=True)
            save_video_with_audio(
                video[0],
                audio[0].cpu().squeeze(),
                str(temporary),
                fps=args.fps,
                sample_rate=pipe.audio_sample_rate,
                quality=9,
            )
            temporary.replace(target)
            append_status(
                args.status_jsonl,
                {
                    "event": "completed",
                    "time": now(),
                    "started": started,
                    "index": index,
                    "total": len(jobs),
                    "sample_id": job["sample_id"],
                    "metric_id": job["metric_id"],
                    "output_path": str(target),
                    "size_bytes": target.stat().st_size,
                },
            )
            del video, audio, ref_image, image
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            failures += 1
            append_status(
                args.status_jsonl,
                {
                    "event": "failed",
                    "time": now(),
                    "started": started,
                    "index": index,
                    "total": len(jobs),
                    "sample_id": job["sample_id"],
                    "metric_id": job["metric_id"],
                    "output_path": str(target),
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                },
            )
            gc.collect()
            torch.cuda.empty_cache()

    append_status(
        args.status_jsonl,
        {
            "event": "worker_done",
            "time": now(),
            "jobs": len(jobs),
            "failures": failures,
        },
    )
    dist.barrier()
    dist.destroy_process_group()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
