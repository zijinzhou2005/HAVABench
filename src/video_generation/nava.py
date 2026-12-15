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
DEFAULT_NAVA_DIR = Path(
    os.getenv("NAVA_DIR", str(Path(__file__).resolve().parents[2] / "videogen" / "NAVA"))
)
DEFAULT_VIDEO_MODEL_NAME = "nava"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_from_repo(path: Path) -> Path:
    if path.is_absolute():
        return path
    return (repo_root() / path).resolve()


def resolve_from_nava(nava_dir: Path, path: Path) -> Path:
    if path.is_absolute():
        return path
    return (resolve_from_repo(nava_dir) / path).resolve()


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
    return selected


def sample_generation_mode(sample: dict[str, Any]) -> str:
    mode = str(sample.get("generation_mode") or "").strip().lower()
    if mode in {"t2v", "ti2v", "i2v"}:
        return "i2v" if mode in {"ti2v", "i2v"} else "t2v"
    return "i2v" if sample.get("image_path") else "t2v"


def split_csv_paths(value: str | None) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def nava_save_stem(prompt: str, line_index: int) -> str:
    prompt_slug = prompt[:20].replace(" ", "_").replace("/", "_")
    return f"idx{line_index}_{prompt_slug}"


def choose_prompt(sample: dict[str, Any], args: argparse.Namespace) -> str:
    prompt = sample.get(args.prompt_field)
    if not isinstance(prompt, str) or not prompt.strip():
        for field in args.fallback_prompt_fields:
            fallback = sample.get(field)
            if isinstance(fallback, str) and fallback.strip():
                prompt = fallback
                break
    if not isinstance(prompt, str) or not prompt.strip():
        sample_id = int(sample.get("id"))
        fields = ", ".join([args.prompt_field, *args.fallback_prompt_fields])
        raise ValueError(f"Sample {sample_id} has no non-empty prompt in: {fields}.")
    return prompt.strip()


def build_jobs(args: argparse.Namespace) -> list[dict[str, Any]]:
    prompt_json = resolve_from_repo(args.prompt_json)
    output_root = resolve_from_repo(args.output_root)
    image_root = resolve_from_repo(args.image_root) if args.image_root else output_root
    samples = select_samples(load_prompt_samples(prompt_json), args)
    jobs: list[dict[str, Any]] = []
    skipped: list[str] = []
    global_spk_wavs = split_csv_paths(args.spk_wavs)

    for sample in samples:
        sample_id = int(sample.get("id"))
        prompt = choose_prompt(sample, args)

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

        sample_spk_wavs = sample.get("nava_spk_wavs", sample.get("spk_wavs", global_spk_wavs))
        if isinstance(sample_spk_wavs, str):
            sample_spk_wavs = split_csv_paths(sample_spk_wavs)
        if sample_spk_wavs is None:
            sample_spk_wavs = []
        if not isinstance(sample_spk_wavs, list):
            raise ValueError(f"Sample {sample_id} spk_wavs must be a list or comma-separated string.")

        jobs.append(
            {
                "id": sample_id,
                "sample_id": sample.get("sample_id"),
                "mode": mode,
                "prompt": prompt,
                "prompt_field": args.prompt_field,
                "image_path": str(image_path.resolve()) if image_path else None,
                "spk_wavs": [str(Path(path).expanduser()) for path in sample_spk_wavs],
                "target_path": str(target_path),
                "video_path": str(video_path_text),
            }
        )

    if skipped:
        print(f"[Plan] skipped {len(skipped)} sample(s):")
        for item in skipped[:20]:
            print(f"  - {item}")
        if len(skipped) > 20:
            print(f"  - ... {len(skipped) - 20} more")
    return jobs


def json_record_for_job(job: dict[str, Any]) -> dict[str, Any]:
    record: dict[str, Any] = {
        "prompt": job["prompt"],
        "havabench_id": job["id"],
        "havabench_sample_id": job.get("sample_id"),
        "havabench_video_path": job["video_path"],
    }
    if job.get("image_path"):
        record["image_path"] = job["image_path"]
    if job.get("spk_wavs"):
        record["spk_wavs"] = job["spk_wavs"]
    return record


def write_jsonl(path: Path, jobs: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for job in jobs:
            handle.write(json.dumps(json_record_for_job(job), ensure_ascii=False) + "\n")


def patch_nava_config(
    source: Path,
    target: Path,
    *,
    ckpt_root: Path,
    audio_vae_root: Path,
    seed: int | None = None,
) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = source.read_text(encoding="utf-8").splitlines()
    section: str | None = None
    patched: list[str] = []
    saw_ckpt_dir = False
    saw_audio_vae = False
    saw_seed = False

    for line in lines:
        stripped = line.lstrip()
        indent = line[: len(line) - len(stripped)]
        if not indent and stripped.startswith("seed:") and seed is not None:
            patched.append(f"seed: {seed}")
            saw_seed = True
            continue
        if stripped and not stripped.startswith("#") and not indent:
            section = stripped.split(":", 1)[0] if stripped.endswith(":") else None
        if section == "model" and stripped.startswith("ckpt_dir:"):
            patched.append(f"{indent}ckpt_dir: {ckpt_root}")
            saw_ckpt_dir = True
            continue
        if section == "model" and stripped.startswith("audio_vae_ckpt_dir:"):
            patched.append(f"{indent}audio_vae_ckpt_dir: {audio_vae_root}")
            saw_audio_vae = True
            continue
        patched.append(line)

    if not saw_ckpt_dir or not saw_audio_vae:
        patched.append("")
        patched.append("model:")
        if not saw_ckpt_dir:
            patched.append(f"  ckpt_dir: {ckpt_root}")
        if not saw_audio_vae:
            patched.append(f"  audio_vae_ckpt_dir: {audio_vae_root}")
    if seed is not None and not saw_seed:
        patched.append(f"seed: {seed}")
    target.write_text("\n".join(patched) + "\n", encoding="utf-8")
    return target


def build_launch_env(args: argparse.Namespace, nava_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("SETUPTOOLS_USE_DISTUTILS", "stdlib")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("MASTER_ADDR", args.master_addr)
    env.setdefault("MASTER_PORT", str(args.master_port))
    current_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{nava_dir}{os.pathsep}{current_pythonpath}" if current_pythonpath else str(nava_dir)
    return env


def build_torchrun_command(
    args: argparse.Namespace,
    *,
    nava_dir: Path,
    config_path: Path,
    ckpt_path: Path,
    data_file: Path,
    out_dir: Path,
    passthrough_args: list[str],
) -> list[str]:
    cmd = [
        args.python_bin,
        "-m",
        "torch.distributed.run",
        f"--nnodes={args.nnodes}",
        f"--nproc_per_node={args.nproc_per_node}",
        f"--node_rank={args.node_rank}",
        f"--master_addr={args.master_addr}",
        f"--master_port={args.master_port}",
        str(nava_dir / "inference_nava.py"),
        "--config",
        str(config_path),
        "--ckpt",
        str(ckpt_path),
        "--out_dir",
        str(out_dir),
        "--data_format",
        "json",
        "--data_file",
        str(data_file),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--frames",
        str(args.frames),
        "--fps",
        str(args.fps),
        "--steps",
        str(args.steps),
        "--save_sample",
        "--gen_turn",
        "1",
    ]
    if args.parallel_mode == "sp":
        cmd.append("--use_sp")
    if args.timbre_cfg:
        cmd.extend(["--timbre_cfg", "--timbre_align_guidance_scale", str(args.timbre_align_guidance_scale)])
    if args.rewrite:
        cmd.extend(["--rewrite", "--rewrite_model", str(resolve_from_nava(args.nava_dir, args.rewrite_model))])
    if args.t5_offload:
        cmd.append("--t5_offload")
    if args.group_offload:
        cmd.extend(["--group_offload", "--offload_group_size", str(args.offload_group_size)])
    if args.vae_tiling:
        cmd.extend(
            [
                "--vae_tiling",
                "--vae_tile_size",
                str(args.vae_tile_size[0]),
                str(args.vae_tile_size[1]),
                "--vae_tile_stride",
                str(args.vae_tile_stride[0]),
                str(args.vae_tile_stride[1]),
            ]
        )
    return [*cmd, *passthrough_args]


def expected_raw_outputs(raw_out_dir: Path, jobs: list[dict[str, Any]]) -> dict[int, Path]:
    return {
        int(job["id"]): raw_out_dir / f"{nava_save_stem(str(job['prompt']), line_index)}-av-0.mp4"
        for line_index, job in enumerate(jobs)
    }


def collect_outputs(
    args: argparse.Namespace,
    jobs: list[dict[str, Any]],
    raw_outputs: dict[int, Path],
) -> int:
    status = 0
    for job in jobs:
        source = raw_outputs[int(job["id"])]
        target = Path(job["target_path"])
        if not source.exists():
            status = 1
            print(f"[Missing] #{job['id']:03d} expected NAVA output was not found: {source}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if args.overwrite:
                target.unlink()
                remove_generation_receipt(target)
            else:
                print(f"[Skip] #{job['id']:03d} exists: {target}")
                continue
        shutil.move(str(source), str(target))
        write_generation_receipt(
            media_path=target,
            job=job,
            model="nava",
            generator_config={
                "height": args.height,
                "width": args.width,
                "frames": args.frames,
                "fps": args.fps,
                "steps": args.steps,
                "seed": args.seed,
            },
        )
        print(f"[Saved] #{job['id']:03d} {target}")
    return status


def validate_runtime_paths(args: argparse.Namespace, nava_dir: Path, config_path: Path, ckpt_path: Path) -> None:
    missing = []
    if not nava_dir.is_dir():
        missing.append(f"NAVA directory does not exist: {nava_dir}")
    if not (nava_dir / "inference_nava.py").exists():
        missing.append(f"inference_nava.py does not exist under: {nava_dir}")
    if not config_path.exists():
        missing.append(f"NAVA config does not exist: {config_path}")
    if not ckpt_path.exists():
        fallback = ckpt_path.with_suffix(".ckpt") if ckpt_path.suffix != ".ckpt" else ckpt_path.with_suffix(".safetensors")
        if not fallback.exists():
            missing.append(f"NAVA checkpoint does not exist: {ckpt_path}")
    if missing:
        raise FileNotFoundError("NAVA runtime paths are incomplete:\n  - " + "\n  - ".join(missing))

def resolve_ckpt_with_fallback(ckpt_path: Path) -> Path:
    if ckpt_path.exists():
        return ckpt_path
    fallback = ckpt_path.with_suffix(".ckpt") if ckpt_path.suffix != ".ckpt" else ckpt_path.with_suffix(".safetensors")
    return fallback if fallback.exists() else ckpt_path


def run_controller(args: argparse.Namespace, passthrough_args: list[str]) -> int:
    if args.gen_turn != 1:
        raise ValueError("HAVABench NAVA wrapper expects --gen-turn 1 so one output maps to one sample.")
    if args.nproc_per_node < 1:
        raise ValueError("--nproc-per-node must be >= 1")
    if args.parallel_mode == "sp" and args.nproc_per_node < 2:
        raise ValueError("--parallel-mode sp requires --nproc-per-node >= 2. Use --parallel-mode ddp for single GPU.")

    jobs = build_jobs(args)
    print(f"[Plan] selected {len(jobs)} job(s)")
    for line_index, job in enumerate(jobs[:20]):
        image_note = f", image={job['image_path']}" if job.get("image_path") else ""
        spk_note = f", spk_wavs={len(job['spk_wavs'])}" if job.get("spk_wavs") else ""
        raw_name = f"{nava_save_stem(str(job['prompt']), line_index)}-av-0.mp4"
        print(f"  - #{job['id']:03d} {job['mode']} -> {job['target_path']}{image_note}{spk_note} raw={raw_name}")
    if len(jobs) > 20:
        print(f"  - ... {len(jobs) - 20} more")

    nava_dir = resolve_from_repo(args.nava_dir)
    tmp_root = resolve_from_repo(args.tmp_root) if args.tmp_root else resolve_from_repo(args.output_root) / "_nava_tmp"
    raw_out_dir = tmp_root / "raw" / f"run_{os.getpid()}_{time.time_ns()}"
    job_file = tmp_root / "jobs" / f"nava_jobs_{os.getpid()}_{time.time_ns()}.jsonl"
    config_path = resolve_from_nava(args.nava_dir, args.config)
    ckpt_path = resolve_ckpt_with_fallback(resolve_from_nava(args.nava_dir, args.ckpt))
    if args.patch_config_paths:
        config_path = tmp_root / "configs" / f"nava_havabench_{os.getpid()}_{time.time_ns()}.yaml"
    raw_outputs = expected_raw_outputs(raw_out_dir, jobs)

    cmd = build_torchrun_command(
        args,
        nava_dir=nava_dir,
        config_path=config_path,
        ckpt_path=ckpt_path,
        data_file=job_file,
        out_dir=raw_out_dir,
        passthrough_args=passthrough_args,
    )

    print(
        f"[NAVA] parallel_mode={args.parallel_mode} nproc_per_node={args.nproc_per_node} "
        f"height={args.height} width={args.width} frames={args.frames} fps={args.fps} steps={args.steps}"
    )
    print(f"[NAVA] dir={nava_dir}")
    print(f"[NAVA] ckpt={ckpt_path}")
    print(f"[NAVA] config={config_path}")
    print(f"[NAVA] jsonl={job_file}")
    print("[Run] " + " ".join(shlex.quote(part) for part in cmd))

    if args.dry_run or not jobs:
        if jobs:
            preview = json.dumps(json_record_for_job(jobs[0]), ensure_ascii=False)
            print(f"[DryRun] first JSONL record: {preview}")
        if args.patch_config_paths:
            print("[DryRun] config paths would be patched to:")
            print(f"  model.ckpt_dir: {nava_dir}")
            print(f"  model.audio_vae_ckpt_dir: {nava_dir / 'params'}")
            if args.seed is not None:
                print(f"  seed: {args.seed}")
        return 0

    validate_runtime_paths(args, nava_dir, resolve_from_nava(args.nava_dir, args.config), ckpt_path)
    raw_out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(job_file, jobs)

    if args.patch_config_paths:
        patch_nava_config(
            resolve_from_nava(args.nava_dir, args.config),
            config_path,
            ckpt_root=nava_dir,
            audio_vae_root=nava_dir / "params",
            seed=args.seed,
        )

    if args.overwrite:
        for job in jobs:
            target_path = Path(job["target_path"])
            target_path.unlink(missing_ok=True)
            remove_generation_receipt(target_path)
        for path in raw_outputs.values():
            path.unlink(missing_ok=True)

    env = build_launch_env(args, nava_dir)
    result = subprocess.run(cmd, cwd=nava_dir, env=env, check=False)
    collect_status = collect_outputs(args, jobs, raw_outputs)
    return result.returncode or collect_status


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate HAVABench videos with NAVA from prompt JSON.")
    parser.add_argument("--prompt-json", type=Path, default=DEFAULT_PROMPT_JSON)
    parser.add_argument("--nava-dir", type=Path, default=DEFAULT_NAVA_DIR)
    parser.add_argument("--config", type=Path, default=Path("configs/nava.yaml"))
    parser.add_argument("--ckpt", type=Path, default=Path("NAVA.safetensors"))
    parser.add_argument("--patch-config-paths", action=argparse.BooleanOptionalAction, default=True)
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
    parser.add_argument("--tmp-root", type=Path, help="Temporary NAVA JSONL/raw output root. Defaults to <output-root>/_nava_tmp.")
    parser.add_argument("--prompt-field", default="prompt_ovi")
    parser.add_argument("--fallback-prompt-fields", nargs="*", default=["prompt", "prompt_mova", "prompt_ltx"])
    parser.add_argument("--ids", help="Comma-separated ids or ranges, e.g. 1,3,10-12.")
    parser.add_argument("--start-id", type=int)
    parser.add_argument("--end-id", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--missing-image-policy", choices=("error", "skip", "t2v"), default="error")
    parser.add_argument("--spk-wavs", help="Comma-separated global speaker reference WAVs for timbre control.")

    parser.add_argument("--parallel-mode", choices=("sp", "ddp"), default="ddp")
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--master-addr", default=os.getenv("MASTER_ADDR", "127.0.0.1"))
    parser.add_argument("--master-port", type=int, default=int(os.getenv("MASTER_PORT", "29507")))
    parser.add_argument("--nnodes", type=int, default=int(os.getenv("NNODES", "1")))
    parser.add_argument("--node-rank", type=int, default=int(os.getenv("NODE_RANK", "0")))
    parser.add_argument("--nproc-per-node", type=int, default=int(os.getenv("NPROC_PER_NODE", "8")))

    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--frames", type=int, default=37)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gen-turn", type=int, default=1)
    parser.add_argument("--rewrite", action="store_true")
    parser.add_argument("--rewrite-model", type=Path, default=Path("pe_src/Qwen3-4B-Thinking-2507"))
    parser.add_argument("--timbre-cfg", action="store_true")
    parser.add_argument("--timbre-align-guidance-scale", type=float, default=3.0)
    parser.add_argument("--t5-offload", action="store_true")
    parser.add_argument("--group-offload", action="store_true")
    parser.add_argument("--offload-group-size", type=int, default=10)
    parser.add_argument("--vae-tiling", action="store_true")
    parser.add_argument("--vae-tile-size", type=int, nargs=2, default=[22, 40])
    parser.add_argument("--vae-tile-stride", type=int, nargs=2, default=[14, 26])
    return parser


def main() -> int:
    parser = build_parser()
    args, passthrough_args = parser.parse_known_args()
    return run_controller(args, passthrough_args)


if __name__ == "__main__":
    raise SystemExit(main())
