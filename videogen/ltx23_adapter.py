from __future__ import annotations

from pathlib import Path


def build_ltx23_command(args, job: dict) -> list[str]:
    if args.ltx_root is None:
        raise ValueError(
            "--run requires --ltx-root pointing at the local LTX2.3 clone, "
            "or the LTX23_ROOT environment variable."
        )

    if args.entry_script is None:
        raise ValueError(
            "--run requires --entry-script. Point it to the upstream one-prompt inference entry."
        )

    ltx_root = Path(args.ltx_root).resolve()
    entry_script = Path(args.entry_script).resolve()
    if not ltx_root.is_dir():
        raise FileNotFoundError(f"LTX root does not exist: {ltx_root}")
    if not entry_script.is_file():
        raise FileNotFoundError(f"Entry script does not exist: {entry_script}")

    command = [
        args.python_bin,
        str(entry_script),
        "--prompt",
        job["prompt"],
        "--output",
        str(job["output_path"]),
        "--seed",
        str(job["seed"]),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--num-frames",
        str(args.num_frames),
        "--fps",
        str(args.fps),
        "--guidance-scale",
        str(args.guidance_scale),
        "--num-inference-steps",
        str(args.num_inference_steps),
    ]

    if args.negative_prompt:
        command.extend(["--negative-prompt", args.negative_prompt])

    if entry_script.name == "infer_one.py":
        command.extend(["--repo-root", str(ltx_root)])

    for extra_arg in args.extra_arg:
        command.append(extra_arg)

    return command


def resolve_working_directory(args) -> Path | None:
    if args.ltx_root is None:
        return None
    return Path(args.ltx_root).resolve()
