#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_REPO_ROOT = THIS_DIR / "repo"
DEFAULT_PIPELINE_CONFIG = "configs/ltxv-13b-0.9.8-distilled.yaml"
DEFAULT_NEGATIVE_PROMPT = "worst quality, inconsistent motion, blurry, jittery, distorted"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Thin wrapper around the official LTX-Video inference.py so benchmark jobs can "
            "target one explicit output .mp4 path."
        )
    )
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--num-frames", type=int, required=True)
    parser.add_argument("--fps", type=int, required=True)
    parser.add_argument("--guidance-scale", type=float)
    parser.add_argument("--num-inference-steps", type=int)
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--pipeline-config", default=DEFAULT_PIPELINE_CONFIG)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument(
        "--offload-to-cpu",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    return parser


def resolve_generated_video(temp_dir: Path) -> Path:
    candidates = sorted(temp_dir.glob("*.mp4"), key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No mp4 output was produced under {temp_dir}")
    return candidates[-1]


def build_official_command(args: argparse.Namespace, temp_dir: Path) -> list[str]:
    repo_root = args.repo_root.resolve()
    inference_entry = repo_root / "inference.py"
    if not inference_entry.is_file():
        raise FileNotFoundError(f"Official LTX inference entry not found: {inference_entry}")

    command = [
        args.python_bin,
        str(inference_entry),
        "--prompt",
        args.prompt,
        "--output_path",
        str(temp_dir),
        "--pipeline_config",
        args.pipeline_config,
        "--seed",
        str(args.seed),
        "--height",
        str(args.height),
        "--width",
        str(args.width),
        "--num_frames",
        str(args.num_frames),
        "--frame_rate",
        str(args.fps),
        "--negative_prompt",
        args.negative_prompt,
    ]
    if args.offload_to_cpu:
        command.append("--offload_to_cpu")
    return command


def main() -> None:
    args = build_parser().parse_args()

    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Official LTX inference writes into a directory and chooses its own filename.
    # We isolate one run in a temp folder and then rename the resulting mp4 to the
    # benchmark's required <metric>_<id>.mp4 target.
    with tempfile.TemporaryDirectory(prefix="ltx23_one_", dir=str(output_path.parent)) as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        command = build_official_command(args, temp_dir)
        subprocess.run(command, cwd=args.repo_root.resolve(), check=True)
        generated = resolve_generated_video(temp_dir)
        shutil.move(str(generated), str(output_path))
        print(output_path)


if __name__ == "__main__":
    main()
