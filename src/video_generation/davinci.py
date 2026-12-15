from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from video_generation.generation_receipt import (
    remove_generation_receipt,
    write_generation_receipt,
)


DEFAULT_PROMPT_JSON = Path("data/prompts/A/A1_Speech_Naturalness.json")
DEFAULT_DAVINCI_DIR = Path(
    os.getenv(
        "DAVINCI_MAGIHUMAN_DIR",
        str(Path(__file__).resolve().parents[2] / "videogen" / "daVinci-MagiHuman" / "daVinci-MagiHuman"),
    )
)
DEFAULT_VIDEO_MODEL_NAME = "daVinci-MagiHuman"
PROFILE_CONFIGS = {
    "base": "example/base/config.json",
    "distill": "example/distill/config.json",
    "sr_540p": "example/sr_540p/config.json",
    "sr_1080p": "example/sr_1080p/config.json",
}
PROFILE_DEFAULTS = {
    "base": {"br_width": 448, "br_height": 256, "sr_width": None, "sr_height": None},
    "distill": {"br_width": 448, "br_height": 256, "sr_width": None, "sr_height": None},
    "sr_540p": {"br_width": 448, "br_height": 256, "sr_width": 896, "sr_height": 512},
    "sr_1080p": {"br_width": 448, "br_height": 256, "sr_width": 1920, "sr_height": 1088},
}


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
    tmp_root = resolve_from_repo(args.tmp_root) if args.tmp_root else output_root / "_davinci_tmp"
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

        image_path = None
        mode = sample_generation_mode(sample)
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

        save_prefix = tmp_root / Path(str(video_path_text)).with_suffix("")
        jobs.append(
            {
                "id": sample_id,
                "sample_id": sample.get("sample_id"),
                "mode": mode,
                "prompt": prompt,
                "prompt_field": args.prompt_field,
                "image_path": str(image_path) if image_path else None,
                "target_path": str(target_path),
                "save_path_prefix": str(save_prefix),
                "seed": args.seed + (sample_id - 1) * args.seed_step,
                "seconds": args.seconds,
                "br_width": args.br_width,
                "br_height": args.br_height,
                "sr_width": args.sr_width,
                "sr_height": args.sr_height,
                "output_width": args.output_width,
                "output_height": args.output_height,
                "upsample_mode": args.upsample_mode,
                "overwrite": args.overwrite,
            }
        )

    if skipped:
        print(f"[Plan] skipped {len(skipped)} sample(s):")
        for item in skipped[:20]:
            print(f"  - {item}")
        if len(skipped) > 20:
            print(f"  - ... {len(skipped) - 20} more")
    return jobs


def build_launch_env(args: argparse.Namespace, davinci_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("MASTER_ADDR", args.master_addr)
    env.setdefault("MASTER_PORT", str(args.master_port))
    env.setdefault("NNODES", str(args.nnodes))
    env.setdefault("NODE_RANK", str(args.node_rank))
    env.setdefault("GPUS_PER_NODE", str(args.gpus_per_node))
    env["WORLD_SIZE"] = str(int(env["GPUS_PER_NODE"]) * int(env["NNODES"]))
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("NCCL_ALGO", "^NVLS")
    if args.profile == "sr_1080p":
        env.setdefault("SR2_1080", "true")
    current_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{davinci_dir}{os.pathsep}{current_pythonpath}" if current_pythonpath else str(davinci_dir)
    return env


def build_torchrun_command(
    args: argparse.Namespace,
    job_file: Path,
    config_path: Path,
    passthrough_args: list[str],
) -> list[str]:
    cmd = [
        args.python_bin,
        "-m",
        "torch.distributed.run",
        f"--nnodes={args.nnodes}",
        f"--node_rank={args.node_rank}",
        f"--nproc_per_node={args.gpus_per_node}",
        "--rdzv-backend=c10d",
        f"--rdzv-endpoint={args.master_addr}:{args.master_port}",
        str(Path(__file__).resolve()),
        "--worker",
        "--job-file",
        str(job_file),
        "--davinci-dir",
        str(resolve_from_repo(args.davinci_dir)),
        "--config-load-path",
        str(config_path),
        *passthrough_args,
        "--engine_config.cp_size",
        str(args.cp_size),
    ]
    if str(os.getenv("ENABLE_MAGI_COMPILER_OFFLOAD", "false")).lower() in {"1", "true", "yes", "y", "on"}:
        cmd.extend(
            [
                "--offload_config.model_cpu_offload",
                "--offload_config.gpu_resident_weight_ratio",
                os.getenv("GPU_RESIDENT_WEIGHT_RATIO", "0.35"),
                "--offload_config.offload_policy",
                os.getenv("OFFLOAD_POLICY", "HEURISTIC"),
            ]
        )
    return shlex.split(args.launch_prefix) + cmd if args.launch_prefix else cmd


def run_controller(args: argparse.Namespace, passthrough_args: list[str]) -> int:
    profile_defaults = PROFILE_DEFAULTS[args.profile]
    for key, value in profile_defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)

    jobs = build_jobs(args)
    print(f"[Plan] selected {len(jobs)} job(s)")
    for job in jobs[:20]:
        image_note = f", image={job['image_path']}" if job.get("image_path") else ""
        print(f"  - #{job['id']:03d} {job['mode']} -> {job['target_path']}{image_note}")
    if len(jobs) > 20:
        print(f"  - ... {len(jobs) - 20} more")

    if args.dry_run or not jobs:
        return 0

    davinci_dir = resolve_from_repo(args.davinci_dir)
    if not davinci_dir.is_dir():
        raise FileNotFoundError(f"daVinci-MagiHuman directory does not exist: {davinci_dir}")

    config_path = resolve_from_repo(args.config_path) if args.config_path else davinci_dir / PROFILE_CONFIGS[args.profile]
    if not config_path.exists():
        raise FileNotFoundError(f"Config file does not exist: {config_path}")

    tmp_root = resolve_from_repo(args.tmp_root) if args.tmp_root else resolve_from_repo(args.output_root) / "_davinci_tmp"
    job_dir = tmp_root / "jobs"
    job_dir.mkdir(parents=True, exist_ok=True)
    shard_suffix = f"shard{args.shard_index}-of-{args.num_shards}"
    job_file = job_dir / f"davinci_jobs_{shard_suffix}_{os.getpid()}_{time.time_ns()}.json"
    job_file.write_text(json.dumps({"jobs": jobs}, ensure_ascii=False, indent=2), encoding="utf-8")

    env = build_launch_env(args, davinci_dir)
    cmd = build_torchrun_command(args, job_file, config_path, passthrough_args)
    print("[Run] " + " ".join(shlex.quote(part) for part in cmd))
    return subprocess.run(cmd, cwd=davinci_dir, env=env, check=False).returncode


def is_writer_rank() -> bool:
    try:
        import torch

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank() == torch.distributed.get_world_size() - 1
    except Exception:
        return True
    return True


def barrier() -> None:
    try:
        import torch

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
    except Exception:
        return


def run_worker(args: argparse.Namespace) -> int:
    davinci_dir = Path(args.davinci_dir).resolve()
    os.chdir(davinci_dir)
    if str(davinci_dir) not in sys.path:
        sys.path.insert(0, str(davinci_dir))

    from inference.common import parse_config
    from inference.infra import initialize_infra
    from inference.model.dit import get_dit
    from inference.pipeline import MagiPipeline
    from inference.utils import print_rank_0, print_rank_last

    initialize_infra()
    config = parse_config()
    model = get_dit(config.arch_config, config.engine_config)
    pipeline = MagiPipeline(model, config.evaluation_config)
    jobs = json.loads(Path(args.job_file).read_text(encoding="utf-8"))["jobs"]
    print_rank_0(f"Loaded {len(jobs)} HAVABench generation job(s).")

    # daVinci writes intermediate wav/mp4 files in the current working directory
    # using prompt-prefix names. Isolate each data-parallel worker to prevent
    # concurrent workers from corrupting each other's temporary media files.
    worker_cwd = Path(args.job_file).resolve().parent.parent / "worker_cwd" / Path(args.job_file).stem
    if is_writer_rank():
        worker_cwd.mkdir(parents=True, exist_ok=True)
    barrier()
    os.chdir(worker_cwd)

    for index, job in enumerate(jobs, start=1):
        target_path = Path(job["target_path"])
        save_path_prefix = Path(job["save_path_prefix"])
        if is_writer_rank():
            target_path.parent.mkdir(parents=True, exist_ok=True)
            save_path_prefix.parent.mkdir(parents=True, exist_ok=True)
            if target_path.exists() and not job.get("overwrite", False):
                print_rank_last(f"[Skip] #{job['id']:03d} exists: {target_path}")
        barrier()
        if target_path.exists() and not job.get("overwrite", False):
            continue

        print_rank_0(f"[Generate] {index}/{len(jobs)} #{job['id']:03d} mode={job['mode']}")
        generated_path = pipeline.run_offline(
            prompt=job["prompt"],
            image=job.get("image_path"),
            audio=None,
            save_path_prefix=str(save_path_prefix),
            seed=int(job["seed"]),
            seconds=int(job["seconds"]),
            br_width=int(job["br_width"]),
            br_height=int(job["br_height"]),
            sr_width=job.get("sr_width"),
            sr_height=job.get("sr_height"),
            output_width=job.get("output_width"),
            output_height=job.get("output_height"),
            upsample_mode=job.get("upsample_mode"),
        )
        barrier()
        if is_writer_rank():
            generated = Path(generated_path)
            if not generated.exists():
                raise FileNotFoundError(f"Expected generated video was not found: {generated}")
            if target_path.exists() and job.get("overwrite", False):
                target_path.unlink()
            if job.get("overwrite", False):
                remove_generation_receipt(target_path)
            shutil.move(str(generated), str(target_path))
            write_generation_receipt(
                media_path=target_path,
                job=job,
                model="magi",
                generator_config={
                    "seconds": job["seconds"],
                    "br_width": job["br_width"],
                    "br_height": job["br_height"],
                    "seed": job["seed"],
                },
            )
            print_rank_last(f"[Saved] #{job['id']:03d} {target_path}")
        barrier()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate HAVABench videos with daVinci-MagiHuman from prompt JSON.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--job-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--prompt-json", type=Path, default=DEFAULT_PROMPT_JSON)
    parser.add_argument("--davinci-dir", type=Path, default=DEFAULT_DAVINCI_DIR)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/videos") / DEFAULT_VIDEO_MODEL_NAME,
        help="Root directory for generated videos. sample.video_path is appended under this root.",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        help="Root directory for TI2V reference images. Defaults to --output-root.",
    )
    parser.add_argument("--tmp-root", type=Path, help="Temporary daVinci output prefix root. Defaults to <output-root>/_davinci_tmp.")
    parser.add_argument("--profile", choices=sorted(PROFILE_CONFIGS), default="base")
    parser.add_argument("--config-path", type=Path, help="Override daVinci config.json path.")
    parser.add_argument("--prompt-field", default="prompt_magi")
    parser.add_argument("--ids", help="Comma-separated ids or ranges, e.g. 1,3,10-12.")
    parser.add_argument("--start-id", type=int)
    parser.add_argument("--end-id", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--missing-image-policy", choices=("error", "skip", "t2v"), default="error")
    parser.add_argument("--seconds", type=int, default=4)
    parser.add_argument("--br-width", type=int)
    parser.add_argument("--br-height", type=int)
    parser.add_argument("--sr-width", type=int)
    parser.add_argument("--sr-height", type=int)
    parser.add_argument("--output-width", type=int)
    parser.add_argument("--output-height", type=int)
    parser.add_argument("--upsample-mode")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed-step", type=int, default=1)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--master-addr", default=os.getenv("MASTER_ADDR", "localhost"))
    parser.add_argument("--master-port", type=int, default=int(os.getenv("MASTER_PORT", "6013")))
    parser.add_argument("--nnodes", type=int, default=int(os.getenv("NNODES", "1")))
    parser.add_argument("--node-rank", type=int, default=int(os.getenv("NODE_RANK", "0")))
    parser.add_argument("--gpus-per-node", type=int, default=int(os.getenv("GPUS_PER_NODE", "1")))
    parser.add_argument("--cp-size", type=int, default=int(os.getenv("CP_SIZE", os.getenv("GPUS_PER_NODE", "1"))))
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
    parser.add_argument("--launch-prefix", default=os.getenv("LAUNCH_PREFIX", ""))
    return parser


def main() -> int:
    parser = build_parser()
    args, passthrough_args = parser.parse_known_args()
    if args.worker:
        if not args.job_file:
            parser.error("--worker requires --job-file")
        return run_worker(args)
    return run_controller(args, passthrough_args)


if __name__ == "__main__":
    raise SystemExit(main())
