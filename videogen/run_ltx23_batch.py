#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from eval_lib.common import (  # noqa: E402
    DEFAULT_PROMPT_ROOT,
    DEFAULT_VIDEO_MODEL_NAME,
    DEFAULT_VIDEO_ROOT,
    SUPPORTED_DIMENSIONS,
    build_run_label,
    ensure_dir,
    normalize_target,
)
from eval_lib.discovery import (  # noqa: E402
    PromptSpec,
    discover_prompt_specs,
    load_samples,
    resolve_selected_specs,
)
from ltx23_adapter import build_ltx23_command, resolve_working_directory  # noqa: E402


DEFAULT_MANIFEST_ROOT = REPO_ROOT / "videogen" / "manifests"


def build_parser(prompt_root: Path, prompt_specs: list[PromptSpec]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate videos from benchmark prompt JSON files using a local LTX2.3-style upstream repo."
        )
    )
    parser.add_argument(
        "--prompt-root",
        type=Path,
        default=prompt_root,
        help="Prompt root directory. Default: data/prompts",
    )
    parser.add_argument(
        "--video-root",
        type=Path,
        default=DEFAULT_VIDEO_ROOT,
        help="Directory that contains generated model folders. Default: data/videos",
    )
    parser.add_argument(
        "--video-dir",
        type=Path,
        help="Override the full output video directory. Default: <video-root>/<model-name>",
    )
    parser.add_argument(
        "--model-name",
        default="ltx23",
        help="Generated model folder name under --video-root. Default: ltx23",
    )
    parser.add_argument(
        "--manifest-root",
        type=Path,
        default=DEFAULT_MANIFEST_ROOT,
        help="Directory used to save generated job manifests. Default: videogen/manifests",
    )
    parser.add_argument(
        "--run",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Actually run the upstream generator. Default: disabled (manifest only).",
    )
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Overwrite existing videos. Default: skip existing outputs.",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Split the selected jobs into N shards and only run one shard at a time. Default: 1",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="0-based shard index used together with --num-shards. Default: 0",
    )
    parser.add_argument(
        "--worker-label",
        default="",
        help="Optional suffix used in manifest names and console logs, e.g. gpu0.",
    )
    parser.add_argument("--offset", type=int, default=0, help="Start from this job offset.")
    parser.add_argument("--limit", type=int, help="Only keep this many jobs after offset.")
    parser.add_argument(
        "--seed-base",
        type=int,
        default=1000,
        help="First seed used for generation. Each sample increments by 1. Default: 1000",
    )
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--num-frames", type=int, default=97)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--guidance-scale", type=float, default=3.5)
    parser.add_argument("--num-inference-steps", type=int, default=40)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument(
        "--ltx-root",
        type=Path,
        help="Local clone root of the upstream LTX2.3 repo. Example: videogen/vendor/LTX-Video-2.3",
    )
    parser.add_argument(
        "--entry-script",
        type=Path,
        help="One-prompt inference entry inside the upstream LTX repo.",
    )
    parser.add_argument(
        "--pipeline-module",
        help=(
            "Alternative upstream entry invoked as `python -m <module>`, "
            "for example ltx_pipelines.ti2vid_two_stages."
        ),
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        help="Checkpoint path used by --pipeline-module mode.",
    )
    parser.add_argument(
        "--distilled-lora-path",
        type=Path,
        help="Distilled LoRA path used by --pipeline-module mode.",
    )
    parser.add_argument(
        "--distilled-lora-scale",
        type=float,
        default=0.8,
        help="Distilled LoRA scale paired with --distilled-lora-path. Default: 0.8",
    )
    parser.add_argument(
        "--spatial-upsampler-path",
        type=Path,
        help="Spatial upsampler checkpoint path used by --pipeline-module mode.",
    )
    parser.add_argument(
        "--gemma-root",
        type=Path,
        help="Gemma root path used by --pipeline-module mode.",
    )
    parser.add_argument(
        "--python-bin",
        default=sys.executable,
        help="Python binary used to execute the upstream entry script. Default: current python",
    )
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Extra raw arg appended to the upstream command. Repeatable.",
    )
    parser.add_argument(
        "--target",
        dest="target_tokens",
        action="append",
        help="Repeatable selector. Use a metric name, a dimension name, or all.",
    )
    parser.add_argument(
        "-all",
        dest="target_tokens",
        action="append_const",
        const="all",
        help="Generate for all discovered metrics.",
    )

    for dimension in SUPPORTED_DIMENSIONS:
        if any(spec.dimension == dimension for spec in prompt_specs):
            parser.add_argument(
                f"-{dimension}",
                dest="target_tokens",
                action="append_const",
                const=dimension,
                help=f"Generate all metrics under dimension {dimension}.",
            )

    for spec in prompt_specs:
        parser.add_argument(
            f"-{spec.metric}",
            dest="target_tokens",
            action="append_const",
            const=spec.metric,
            help=argparse.SUPPRESS,
        )

    return parser


def parse_args() -> argparse.Namespace:
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--prompt-root", type=Path, default=DEFAULT_PROMPT_ROOT)
    known_args, _ = bootstrap.parse_known_args()
    prompt_specs = discover_prompt_specs(known_args.prompt_root)

    parser = build_parser(known_args.prompt_root, prompt_specs)
    args = parser.parse_args()
    args.prompt_specs = prompt_specs
    if not args.target_tokens:
        args.target_tokens = ["all"]
    return args


def build_jobs(args: argparse.Namespace) -> list[dict]:
    if args.num_shards < 1:
        raise ValueError("--num-shards must be at least 1.")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard-index must satisfy 0 <= shard-index < num-shards.")

    selected_specs = resolve_selected_specs(args.prompt_specs, args.target_tokens)
    samples = load_samples(selected_specs)
    samples.sort(key=lambda item: (item["dimension"], item["metric"], int(item["id"])))

    video_dir = args.video_dir or (args.video_root / args.model_name)
    ensure_dir(video_dir)

    jobs = []
    for idx, sample in enumerate(samples, start=0):
        output_path = video_dir / sample["video_name"]
        jobs.append(
            {
                "dimension": sample["dimension"],
                "metric": sample["metric"],
                "id": int(sample["id"]),
                "prompt": sample["prompt"],
                "video_name": sample["video_name"],
                "output_path": str(output_path),
                "seed": args.seed_base + idx,
                "width": args.width,
                "height": args.height,
                "num_frames": args.num_frames,
                "fps": args.fps,
                "guidance_scale": args.guidance_scale,
                "num_inference_steps": args.num_inference_steps,
            }
        )

    if args.offset:
        jobs = jobs[args.offset :]
    if args.limit is not None:
        jobs = jobs[: args.limit]
    if args.num_shards > 1:
        jobs = [job for index, job in enumerate(jobs) if index % args.num_shards == args.shard_index]
    return jobs


def write_manifest(args: argparse.Namespace, jobs: list[dict]) -> Path:
    run_label = build_run_label(args.target_tokens)
    suffix_parts: list[str] = []
    if args.num_shards > 1:
        suffix_parts.append(f"shard{args.shard_index:02d}of{args.num_shards:02d}")
    if args.worker_label:
        suffix_parts.append(sanitize_label(args.worker_label))
    if suffix_parts:
        run_label = f"{run_label}__{'__'.join(suffix_parts)}"
    manifest_dir = args.manifest_root / args.model_name
    ensure_dir(manifest_dir)
    manifest_path = manifest_dir / f"{run_label}.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for job in jobs:
            handle.write(json.dumps(job, ensure_ascii=False) + "\n")
    return manifest_path


def run_jobs(args: argparse.Namespace, jobs: list[dict]) -> None:
    workdir = resolve_working_directory(args)
    total = len(jobs)
    for index, job in enumerate(jobs, start=1):
        output_path = Path(job["output_path"])
        if output_path.exists() and not args.overwrite:
            print(f"{build_log_prefix(args, index, total)} skip existing {output_path}")
            continue

        ensure_dir(output_path.parent)
        command = build_ltx23_command(args, job)
        print(f"{build_log_prefix(args, index, total)} run {' '.join(command)}")
        subprocess.run(command, cwd=workdir, check=True)


def sanitize_label(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value)
    return cleaned.strip("_") or "worker"


def build_log_prefix(args: argparse.Namespace, index: int, total: int) -> str:
    prefix = f"[{index}/{total}]"
    if args.worker_label:
        prefix = f"[{args.worker_label}] {prefix}"
    return prefix


def main() -> None:
    args = parse_args()
    jobs = build_jobs(args)
    manifest_path = write_manifest(args, jobs)

    print(f"jobs: {len(jobs)}")
    print(f"manifest: {manifest_path}")
    if args.num_shards > 1:
        print(f"shard: {args.shard_index}/{args.num_shards}")
    if jobs:
        print(f"first output: {jobs[0]['output_path']}")
        print(f"last output:  {jobs[-1]['output_path']}")

    if args.run:
        run_jobs(args, jobs)


if __name__ == "__main__":
    main()
