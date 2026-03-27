from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


SUPPORTED_DIMENSIONS = ("A", "V", "AV", "AT", "VT", "AVT")
DEFAULT_PROMPT_ROOT = Path("data/prompts")
DEFAULT_VIDEO_ROOT = Path("data/videos")
DEFAULT_OUTPUT_ROOT = Path("outputs")
DEFAULT_MODEL_NAME = "seed"
DNSMOS_SR = 16000
DNSMOS_PERSONALIZED = False


@dataclass(frozen=True)
class PromptSpec:
    dimension: str
    metric: str
    path: Path


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def extract_audio(video_path: Path, wav_path: Path, sr: int = 16000) -> Path:
    ensure_dir(wav_path.parent)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-ac",
        "1",
        "-ar",
        str(sr),
        str(wav_path),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return wav_path


@lru_cache(maxsize=1)
def load_audio_runtime():
    import torch
    import torchaudio
    from torchmetrics.audio.dnsmos import DeepNoiseSuppressionMeanOpinionScore

    metric = DeepNoiseSuppressionMeanOpinionScore(
        fs=DNSMOS_SR,
        personalized=DNSMOS_PERSONALIZED,
    )
    return torch, torchaudio, metric


def discover_prompt_specs(prompt_root: Path) -> list[PromptSpec]:
    specs: list[PromptSpec] = []
    for dimension in SUPPORTED_DIMENSIONS:
        dimension_dir = prompt_root / dimension
        if not dimension_dir.is_dir():
            continue
        for path in sorted(dimension_dir.glob("*.json")):
            specs.append(PromptSpec(dimension=dimension, metric=path.stem, path=path))
    return specs


def build_parser(prompt_root: Path, prompt_specs: list[PromptSpec]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate text-to-audio-video benchmark outputs.\n"
            "Prompt files stay separated by dimension/metric, but videos may be mixed in one folder as long as they follow <metric>_<id>.mp4."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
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
        help="Directory that contains model folders. Default: data/videos",
    )
    parser.add_argument(
        "--video-dir",
        type=Path,
        help=(
            "Override the full video directory. If unset, evaluate from "
            "<video-root>/<model-name>. Videos may all live directly in this folder."
        ),
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL_NAME,
        help="Model folder name under --video-root. Default: seed",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Output root directory. Default: outputs",
    )
    parser.add_argument(
        "--save-per-sample",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to save one JSON per sample. Default: enabled",
    )
    parser.add_argument(
        "--run-expert",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to run expert models. Default: enabled",
    )
    parser.add_argument(
        "--run-mllm",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to run MLLM evaluators. Default: disabled",
    )
    parser.add_argument(
        "--strict-missing-video",
        action="store_true",
        help="Stop immediately if an expected video file is missing.",
    )
    parser.add_argument(
        "--target",
        dest="target_tokens",
        action="append",
        help=(
            "Repeatable selector. Use a metric name, a dimension name, or all. "
            "Example: --target A --target A_Speech_Naturalness_Artifact"
        ),
    )
    parser.add_argument(
        "-all",
        dest="target_tokens",
        action="append_const",
        const="all",
        help="Evaluate all discovered metrics.",
    )

    for dimension in SUPPORTED_DIMENSIONS:
        if any(spec.dimension == dimension for spec in prompt_specs):
            parser.add_argument(
                f"-{dimension}",
                dest="target_tokens",
                action="append_const",
                const=dimension,
                help=f"Evaluate all metrics under dimension {dimension}.",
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


def normalize_target(token: str) -> str:
    return token.strip().lstrip("-")


def resolve_selected_specs(prompt_specs: list[PromptSpec], target_tokens: list[str]) -> list[PromptSpec]:
    if not prompt_specs:
        raise ValueError("No prompt files were discovered under the prompt root.")

    by_metric = {spec.metric: spec for spec in prompt_specs}
    by_dimension: dict[str, list[PromptSpec]] = {dimension: [] for dimension in SUPPORTED_DIMENSIONS}
    for spec in prompt_specs:
        by_dimension.setdefault(spec.dimension, []).append(spec)

    selected: list[PromptSpec] = []
    seen_metrics: set[str] = set()

    def add_spec(spec: PromptSpec) -> None:
        if spec.metric in seen_metrics:
            return
        seen_metrics.add(spec.metric)
        selected.append(spec)

    for raw_token in target_tokens:
        token = normalize_target(raw_token)
        if not token:
            continue

        if token.lower() == "all":
            for spec in prompt_specs:
                add_spec(spec)
            continue

        if token in SUPPORTED_DIMENSIONS:
            for spec in by_dimension.get(token, []):
                add_spec(spec)
            continue

        metric_spec = by_metric.get(token)
        if metric_spec is not None:
            add_spec(metric_spec)
            continue

        available = sorted(by_metric)
        raise ValueError(
            f"Unknown selector '{raw_token}'. Use all, one of {SUPPORTED_DIMENSIONS}, "
            f"or one of the discovered metrics: {available}"
        )

    if not selected:
        raise ValueError("No metrics were selected for evaluation.")

    return selected


def load_samples(prompt_specs: list[PromptSpec]) -> list[dict]:
    samples: list[dict] = []
    for spec in prompt_specs:
        data = load_json(spec.path)
        if not isinstance(data, list):
            raise ValueError(f"{spec.path} must contain a JSON list.")

        for index, item in enumerate(data, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"Item {index} in {spec.path} must be a JSON object.")

            sample = dict(item)
            sample_id = sample.get("id")
            if sample_id in (None, ""):
                sample_id = index

            sample["id"] = sample_id
            sample["dimension"] = spec.dimension
            sample["metric"] = spec.metric
            sample["prompt_file"] = str(spec.path)
            samples.append(sample)

    return samples


def resolve_video_base_dir(args: argparse.Namespace) -> Path:
    if args.video_dir is not None:
        return args.video_dir
    return args.video_root / args.model_name


def resolve_video_path(video_base_dir: Path, sample: dict) -> Path:
    stem = f"{sample['metric']}_{sample['id']}"
    for suffix in (".mp4", ".MP4"):
        candidate = video_base_dir / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return video_base_dir / f"{stem}.mp4"


def build_run_label(target_tokens: list[str]) -> str:
    normalized = [normalize_target(token) for token in target_tokens if normalize_target(token)]
    if not normalized:
        return "all"
    return "__".join(normalized)


def build_sample_key(sample: dict) -> str:
    return f"{sample['metric']}_{sample['id']}"


# =========================
# DNSMOS
# =========================
def run_dnsmos(wav_path: Path) -> dict:
    torch, torchaudio, dnsmos_metric = load_audio_runtime()
    wav, sr = torchaudio.load(str(wav_path))

    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)

    if sr != DNSMOS_SR:
        wav = torchaudio.functional.resample(wav, sr, DNSMOS_SR)

    wav = wav.squeeze(0)

    with torch.no_grad():
        score = dnsmos_metric(wav)

    return {
        "p808_mos": float(score[0]),
        "mos_sig": float(score[1]),
        "mos_bak": float(score[2]),
        "mos_ovr": float(score[3]),
    }


# =========================
# Expert pipeline
# =========================
def run_expert_pipeline(sample: dict, video_path: Path, tmp_audio_dir: Path) -> dict:
    result: dict = {}
    dimension = sample["dimension"]

    if dimension == "A":
        result["A"] = run_audio_experts(sample, video_path, tmp_audio_dir)
    elif dimension == "V":
        result["V"] = run_video_experts(sample, video_path)
    elif dimension == "AV":
        result["AV"] = run_av_experts(sample, video_path)
    elif dimension == "AT":
        result["AT"] = run_at_experts(sample, video_path)
    elif dimension == "VT":
        result["VT"] = run_vt_experts(sample, video_path)
    elif dimension == "AVT":
        result["AVT"] = run_avt_experts(sample, video_path)

    return result


def run_audio_experts(sample: dict, video_path: Path, tmp_audio_dir: Path) -> dict:
    wav_path = tmp_audio_dir / f"{build_sample_key(sample)}.wav"
    extract_audio(video_path, wav_path, sr=DNSMOS_SR)
    return {"dnsmos": run_dnsmos(wav_path)}


def run_video_experts(sample: dict, video_path: Path) -> dict:
    return {"status": "not_implemented"}


def run_av_experts(sample: dict, video_path: Path) -> dict:
    return {"status": "not_implemented"}


def run_at_experts(sample: dict, video_path: Path) -> dict:
    return {"status": "not_implemented"}


def run_vt_experts(sample: dict, video_path: Path) -> dict:
    return {"status": "not_implemented"}


def run_avt_experts(sample: dict, video_path: Path) -> dict:
    return {"status": "not_implemented"}


# =========================
# MLLM pipeline
# =========================
def run_mllm_pipeline(sample: dict, video_path: Path) -> dict:
    return {"status": "not_implemented"}


# =========================
# Summary
# =========================
def summarize_results(all_results: list[dict], prompt_specs: list[PromptSpec]) -> dict:
    summary = {
        "num_metrics": len(prompt_specs),
        "metrics": [spec.metric for spec in prompt_specs],
        "dimensions": sorted({spec.dimension for spec in prompt_specs}),
        "num_samples": len(all_results),
        "num_completed": sum(1 for item in all_results if item.get("status") == "ok"),
        "num_missing_videos": sum(1 for item in all_results if item.get("status") == "missing_video"),
        "missing_videos": [
            item["expected_video_path"]
            for item in all_results
            if item.get("status") == "missing_video"
        ],
    }

    dnsmos_values = {
        "p808_mos": [],
        "mos_sig": [],
        "mos_bak": [],
        "mos_ovr": [],
    }
    for item in all_results:
        dnsmos = item.get("expert", {}).get("A", {}).get("dnsmos")
        if dnsmos is None:
            continue
        for key in dnsmos_values:
            if key in dnsmos:
                dnsmos_values[key].append(dnsmos[key])

    if any(dnsmos_values.values()):
        summary["A"] = {"dnsmos_mean": {}}
        for key, values in dnsmos_values.items():
            summary["A"]["dnsmos_mean"][key] = sum(values) / len(values) if values else None

    return summary


# =========================
# Main
# =========================
def main() -> None:
    args = parse_args()
    selected_specs = resolve_selected_specs(args.prompt_specs, args.target_tokens)
    samples = load_samples(selected_specs)

    video_base_dir = resolve_video_base_dir(args)
    result_dir = args.output_root / args.model_name / build_run_label(args.target_tokens)
    tmp_audio_dir = result_dir / "_tmp_audio"

    ensure_dir(result_dir)
    ensure_dir(tmp_audio_dir)

    save_json(
        {
            "model_name": args.model_name,
            "prompt_root": str(args.prompt_root),
            "video_base_dir": str(video_base_dir),
            "selected_targets": [normalize_target(token) for token in args.target_tokens],
            "metrics": [spec.metric for spec in selected_specs],
            "dimensions": sorted({spec.dimension for spec in selected_specs}),
            "naming_rule": "<metric>_<id>.mp4 (or .MP4)",
            "video_layout": "all selected videos may be mixed directly in one folder",
        },
        result_dir / "run_config.json",
    )

    all_results: list[dict] = []

    for sample in samples:
        sample_key = build_sample_key(sample)
        video_path = resolve_video_path(video_base_dir, sample)
        one_result = {
            "id": sample["id"],
            "sample_key": sample_key,
            "metric": sample["metric"],
            "dimension": sample["dimension"],
            "prompt": sample.get("prompt"),
            "questions": {
                key: value
                for key, value in sample.items()
                if key.startswith("Q")
            },
            "prompt_file": sample["prompt_file"],
            "expected_video_path": str(video_path),
        }

        if not video_path.exists():
            one_result["status"] = "missing_video"
            all_results.append(one_result)
            if args.save_per_sample:
                save_json(one_result, result_dir / "per_sample" / f"{sample_key}.json")
            print(f"[Skip] video not found: {video_path}")
            if args.strict_missing_video:
                raise FileNotFoundError(f"Missing required video: {video_path}")
            continue

        one_result["status"] = "ok"
        one_result["video_path"] = str(video_path)

        if args.run_expert:
            one_result["expert"] = run_expert_pipeline(sample, video_path, tmp_audio_dir)

        if args.run_mllm:
            one_result["mllm"] = run_mllm_pipeline(sample, video_path)

        all_results.append(one_result)

        if args.save_per_sample:
            save_json(one_result, result_dir / "per_sample" / f"{sample_key}.json")

        print(f"[Done] {sample_key}")

    save_json(all_results, result_dir / "all_results.json")
    save_json(summarize_results(all_results, selected_specs), result_dir / "summary.json")

    print(f"[Finished] results saved to: {result_dir}")


if __name__ == "__main__":
    main()
