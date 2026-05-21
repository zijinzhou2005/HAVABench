from __future__ import annotations

import argparse
import os
import platform
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from eval_lib.common import (
    DEFAULT_EXPERT_CACHE_DIR,
    DEFAULT_MLLM_MODEL,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_PROMPT_ROOT,
    DEFAULT_VIDEO_MODEL_NAME,
    DEFAULT_VIDEO_ROOT,
    SUPPORTED_DIMENSIONS,
    build_run_label,
    build_sample_key,
    ensure_dir,
    normalize_target,
    sanitize_name,
    save_json,
)
from eval_lib.discovery import PromptSpec, discover_prompt_specs, load_samples, resolve_selected_specs
from eval_lib.expert_registry import build_expert_registry, run_registered_experts
from eval_lib.experts.insightface_runtime import build_default_insightface_runtime
from eval_lib.mllm_qwen import QwenOmniClient, QwenOmniConfig, run_qwen3_omni
from eval_lib.summary import summarize_results
from eval_lib.video_io import prepare_sample_media, resolve_video_base_dir, resolve_video_path


def build_parser(prompt_root: Path, prompt_specs: list[PromptSpec]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate text-to-audio-video benchmark outputs.\n"
            "Prompt files stay separated by dimension/metric, but videos may be mixed "
            "in one folder as long as they follow the official metric/id naming."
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
        help="Directory that contains evaluated video model folders. Default: data/videos",
    )
    parser.add_argument(
        "--video-dir",
        type=Path,
        help=(
            "Override the full video directory. If unset, evaluate from "
            "<video-root>/<video-model-name>."
        ),
    )
    parser.add_argument(
        "--model-name",
        "--video-model-name",
        dest="video_model_name",
        default=DEFAULT_VIDEO_MODEL_NAME,
        help="Evaluated video model folder name under --video-root. Default: seed",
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
        help="Whether to run registered expert models. Default: enabled",
    )
    parser.add_argument(
        "--run-mllm",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to run the OpenAI-compatible MLLM evaluator. Default: disabled",
    )
    parser.add_argument(
        "--mllm-base-url",
        default=os.getenv("MLLM_BASE_URL", os.getenv("QWEN_BASE_URL")),
        help=(
            "Base URL for one OpenAI-compatible MLLM endpoint. Can also be comma-separated. "
            "Default: $MLLM_BASE_URL or $QWEN_BASE_URL"
        ),
    )
    parser.add_argument(
        "--mllm-base-urls",
        action="append",
        help=(
            "Comma-separated MLLM endpoint base URLs. Repeatable. "
            "Default: $MLLM_BASE_URLS or $QWEN_BASE_URLS"
        ),
    )
    parser.add_argument(
        "--mllm-model",
        default=os.getenv("MLLM_MODEL", os.getenv("QWEN_MODEL", DEFAULT_MLLM_MODEL)),
        help=(
            "Judge model name sent to the endpoint. Default: $MLLM_MODEL, $QWEN_MODEL, or "
            "qwen3-omni-30b-a3b-instruct"
        ),
    )
    parser.add_argument(
        "--mllm-api-format",
        choices=("openai_chat", "judge_http"),
        default=os.getenv("MLLM_API_FORMAT", os.getenv("QWEN_API_FORMAT", "openai_chat")),
        help=(
            "MLLM API format. Use openai_chat for vLLM/OpenAI-compatible "
            "/v1/chat/completions, or judge_http for the legacy HAVABench /judge wrapper. "
            "Default: $MLLM_API_FORMAT, $QWEN_API_FORMAT, or openai_chat"
        ),
    )
    parser.add_argument(
        "--mllm-endpoint-path",
        default=os.getenv("MLLM_ENDPOINT_PATH", os.getenv("QWEN_ENDPOINT_PATH")),
        help=(
            "Endpoint path under --mllm-base-url. Default: /v1/chat/completions "
            "for openai_chat, /judge for judge_http."
        ),
    )
    parser.add_argument(
        "--mllm-timeout-sec",
        type=int,
        default=int(os.getenv("MLLM_TIMEOUT_SEC", os.getenv("QWEN_TIMEOUT_SEC", "300"))),
        help="Timeout for one MLLM HTTP request. Default: 300",
    )
    parser.add_argument(
        "--mllm-max-tokens",
        type=int,
        default=int(os.getenv("MLLM_MAX_TOKENS", os.getenv("QWEN_MAX_TOKENS", "2048"))),
        help="Maximum text tokens for one MLLM judge response. Default: 2048",
    )
    parser.add_argument(
        "--mllm-temperature",
        type=float,
        default=float(os.getenv("MLLM_TEMPERATURE", os.getenv("QWEN_TEMPERATURE", "0"))),
        help="Sampling temperature for the MLLM judge. Default: 0",
    )
    parser.add_argument(
        "--mllm-video-num-frames",
        type=int,
        default=int(os.getenv("MLLM_VIDEO_NUM_FRAMES", os.getenv("QWEN_VIDEO_NUM_FRAMES", "32"))),
        help="Number of video frames requested from vLLM for video_url inputs. Default: 32",
    )
    parser.add_argument(
        "--mllm-workers",
        type=int,
        default=int(os.getenv("MLLM_WORKERS", os.getenv("QWEN_WORKERS", "0"))),
        help=(
            "Concurrent MLLM requests. 0 means one worker per configured endpoint. "
            "Default: $MLLM_WORKERS, $QWEN_WORKERS, or 0"
        ),
    )
    parser.add_argument(
        "--ids",
        help="Comma-separated sample numeric ids or ranges to evaluate, e.g. 1,2,13-16.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Evaluate at most this many selected samples after target/id filtering.",
    )
    parser.add_argument(
        "--auto-download-experts",
        action=argparse.BooleanOptionalAction,
        default=os.getenv("HAVA_AUTO_DOWNLOAD_EXPERTS", "1") != "0",
        help="Automatically download supported expert assets when paths are missing. Default: enabled",
    )
    parser.add_argument(
        "--expert-asset-dir",
        "--expert-cache-dir",
        dest="expert_asset_dir",
        type=Path,
        default=Path(os.getenv("HAVA_EXPERT_CACHE_DIR", str(DEFAULT_EXPERT_CACHE_DIR))),
        help="Local directory for local expert repos and weights. Default: models/expert_model",
    )
    parser.add_argument(
        "--insightface-model-pack",
        default=os.getenv("INSIGHTFACE_MODEL_PACK", "buffalo_l"),
        help="InsightFace model pack used for V1_Visual_Temporal_Consistency. Default: buffalo_l",
    )
    parser.add_argument(
        "--insightface-det-size",
        type=int,
        default=int(os.getenv("INSIGHTFACE_DET_SIZE", "640")),
        help="Square detection size passed to InsightFace FaceAnalysis.prepare(). Default: 640",
    )
    parser.add_argument(
        "--insightface-det-thresh",
        type=float,
        default=float(os.getenv("INSIGHTFACE_DET_THRESH", "0.50")),
        help="Detection threshold for InsightFace FaceAnalysis.prepare(). Default: 0.50",
    )
    parser.add_argument(
        "--insightface-max-sampled-frames",
        type=int,
        default=int(os.getenv("INSIGHTFACE_MAX_SAMPLED_FRAMES", "24")),
        help="Maximum uniformly sampled frames per video for V1_Visual_Temporal_Consistency. Default: 24",
    )
    parser.add_argument(
        "--insightface-min-valid-frames",
        type=int,
        default=int(os.getenv("INSIGHTFACE_MIN_VALID_FRAMES", "3")),
        help="Minimum valid tracked face frames required to score V1_Visual_Temporal_Consistency. Default: 3",
    )
    parser.add_argument(
        "--asr-model",
        default=os.getenv("HAVA_ASR_MODEL", "small"),
        help="OpenAI Whisper model used by ASR expert diagnostics. Default: small",
    )
    parser.add_argument(
        "--asr-device",
        default=os.getenv("HAVA_ASR_DEVICE", "cuda"),
        help="Device for ASR expert diagnostics. Use cuda or cpu. Default: cuda",
    )
    parser.add_argument(
        "--asr-fp16",
        action=argparse.BooleanOptionalAction,
        default=os.getenv("HAVA_ASR_FP16", "1") != "0",
        help="Use fp16 for Whisper ASR when supported. Default: enabled",
    )
    parser.add_argument(
        "--run-nisqa",
        action=argparse.BooleanOptionalAction,
        default=os.getenv("HAVA_RUN_NISQA", "0") == "1",
        help="Also run NISQA/NISQA-TTS for A1 when assets are available. Default: disabled",
    )
    parser.add_argument(
        "--nisqa-python-bin",
        default=os.getenv("NISQA_PYTHON_BIN", sys.executable),
        help="Python binary used to execute NISQA run_predict.py. Default: current Python",
    )
    parser.add_argument(
        "--nisqa-repo-dir",
        type=Path,
        default=Path(os.getenv("NISQA_REPO_DIR", "")) if os.getenv("NISQA_REPO_DIR") else None,
        help="Local NISQA repo directory. If omitted and --run-nisqa is enabled, auto-download may be used.",
    )
    parser.add_argument(
        "--nisqa-quality-model-path",
        type=Path,
        default=Path(os.getenv("NISQA_QUALITY_MODEL_PATH", "")) if os.getenv("NISQA_QUALITY_MODEL_PATH") else None,
        help="Path to NISQA quality model, usually weights/nisqa.tar.",
    )
    parser.add_argument(
        "--nisqa-tts-model-path",
        type=Path,
        default=Path(os.getenv("NISQA_TTS_MODEL_PATH", "")) if os.getenv("NISQA_TTS_MODEL_PATH") else None,
        help="Path to NISQA-TTS model, usually weights/nisqa_tts.tar.",
    )
    parser.add_argument(
        "--nisqa-auto-download",
        action=argparse.BooleanOptionalAction,
        default=os.getenv("NISQA_AUTO_DOWNLOAD", "1") != "0",
        help="Auto-download NISQA repo/weights when --run-nisqa is enabled. Default: enabled",
    )
    parser.add_argument(
        "--ocr-lang",
        default=os.getenv("HAVA_OCR_LANG", "ch"),
        help="PaddleOCR language pack for visible-text diagnostics. Default: ch",
    )
    parser.add_argument(
        "--ocr-gpu",
        action=argparse.BooleanOptionalAction,
        default=os.getenv("HAVA_OCR_GPU", "1") != "0",
        help="Use GPU for PaddleOCR when available. Default: enabled",
    )
    parser.add_argument(
        "--ocr-max-frames",
        type=int,
        default=int(os.getenv("HAVA_OCR_MAX_FRAMES", "12")),
        help="Maximum sampled frames per video for OCR. Default: 12",
    )
    parser.add_argument(
        "--ocr-min-confidence",
        type=float,
        default=float(os.getenv("HAVA_OCR_MIN_CONF", "0.35")),
        help="Minimum OCR confidence kept for text matching. Default: 0.35",
    )
    parser.add_argument(
        "--strict-missing-video",
        action="store_true",
        help="Stop immediately if an expected video file is missing.",
    )
    parser.add_argument(
        "--run-name",
        help=(
            "Optional run folder name under outputs/<video_model>/<judge>/<targets>/. "
            "If unset, use a timestamp like 20260328_153000."
        ),
    )
    parser.add_argument(
        "--target",
        dest="target_tokens",
        action="append",
        help=(
            "Repeatable selector. Use a metric name, a dimension name, or all. "
            "Example: --target A --target A1_Speech_Naturalness"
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


def filter_samples(samples: list[dict], args: argparse.Namespace) -> list[dict]:
    selected_ids = parse_id_selector(args.ids)
    filtered: list[dict] = []
    for sample in samples:
        if selected_ids is not None:
            try:
                sample_id = int(sample.get("id"))
            except (TypeError, ValueError):
                continue
            if sample_id not in selected_ids:
                continue
        filtered.append(sample)
        if args.limit is not None and len(filtered) >= args.limit:
            break
    return filtered


def build_judge_label(args: argparse.Namespace) -> str:
    labels: list[str] = []
    if args.run_expert:
        labels.append("expert")
    if args.run_mllm:
        labels.append(f"mllm_{sanitize_name(args.mllm_model)}")
    if not labels:
        labels.append("metadata_only")
    return "__".join(labels)


def build_run_name(args: argparse.Namespace) -> str:
    if args.run_name:
        return sanitize_name(args.run_name)
    return datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")


def reserve_result_dir(base_dir: Path, run_name: str) -> tuple[str, Path]:
    candidate_name = run_name
    candidate_dir = base_dir / candidate_name
    suffix = 2
    while candidate_dir.exists():
        candidate_name = f"{run_name}_{suffix:02d}"
        candidate_dir = base_dir / candidate_name
        suffix += 1
    return candidate_name, candidate_dir


def split_csv_values(values: list[str | None]) -> list[str]:
    result: list[str] = []
    for value in values:
        if not value:
            continue
        for part in str(value).split(","):
            stripped = part.strip()
            if stripped:
                result.append(stripped)
    return result


def get_mllm_base_urls(args: argparse.Namespace) -> list[str]:
    explicit_values = args.mllm_base_urls or []
    env_values = [os.getenv("MLLM_BASE_URLS"), os.getenv("QWEN_BASE_URLS")]
    if explicit_values:
        urls = split_csv_values(explicit_values)
    else:
        urls = split_csv_values(env_values)
    if urls:
        return urls
    return split_csv_values([args.mllm_base_url])


def get_mllm_api_key() -> str | None:
    return os.getenv("MLLM_API_KEY") or os.getenv("QWEN_API_KEY")


def build_mllm_clients(args: argparse.Namespace) -> list[QwenOmniClient]:
    if not args.run_mllm:
        return []
    base_urls = get_mllm_base_urls(args)
    if not base_urls:
        raise ValueError(
            "--run-mllm is enabled, but no MLLM base URL was provided. "
            "Set --mllm-base-url, --mllm-base-urls, $MLLM_BASE_URLS, or $QWEN_BASE_URLS."
        )
    api_key = get_mllm_api_key()
    return [
        QwenOmniClient(
            QwenOmniConfig(
                base_url=base_url,
                model=args.mllm_model,
                endpoint_path=args.mllm_endpoint_path,
                timeout_sec=args.mllm_timeout_sec,
                api_key=api_key,
                api_format=args.mllm_api_format,
                max_tokens=args.mllm_max_tokens,
                temperature=args.mllm_temperature,
                video_num_frames=args.mllm_video_num_frames,
            )
        )
        for base_url in base_urls
    ]


def resolve_mllm_workers(args: argparse.Namespace, client_count: int) -> int:
    if client_count <= 0:
        return 0
    if args.mllm_workers > 0:
        return args.mllm_workers
    return client_count


def selected_dimensions_need_audio(selected_specs: list[PromptSpec], run_expert: bool, run_mllm: bool) -> bool:
    if not (run_expert or run_mllm):
        return False
    return any(spec.dimension in {"A", "AV", "AT", "AVT"} for spec in selected_specs)


def build_expert_runtime(args: argparse.Namespace, result_dir: Path, tmp_audio_dir: Path | None) -> dict:
    insightface_runtime = build_default_insightface_runtime(args.expert_asset_dir)
    insightface_runtime.update(
        {
            "model_pack": args.insightface_model_pack,
            "det_size": args.insightface_det_size,
            "det_thresh": args.insightface_det_thresh,
            "max_sampled_frames": args.insightface_max_sampled_frames,
            "min_valid_frames": args.insightface_min_valid_frames,
        }
    )
    return {
        "result_dir": result_dir,
        "tmp_audio_dir": tmp_audio_dir,
        "insightface": insightface_runtime,
        "asr": {
            "backend": "whisper",
            "model_name": args.asr_model,
            "device": args.asr_device,
            "fp16": args.asr_fp16,
        },
        "nisqa": {
            "enabled": args.run_nisqa,
            "python_bin": args.nisqa_python_bin,
            "repo_dir": str(args.nisqa_repo_dir) if args.nisqa_repo_dir else "",
            "quality_model_path": (
                str(args.nisqa_quality_model_path) if args.nisqa_quality_model_path else ""
            ),
            "tts_model_path": str(args.nisqa_tts_model_path) if args.nisqa_tts_model_path else "",
            "auto_download": args.nisqa_auto_download,
            "cache_dir": args.expert_asset_dir,
        },
        "ocr": {
            "backend": "paddleocr",
            "lang": args.ocr_lang,
            "use_gpu": args.ocr_gpu,
            "max_frames": args.ocr_max_frames,
            "min_confidence": args.ocr_min_confidence,
        },
    }


def build_initial_result(sample: dict, sample_key: str, video_path: Path) -> dict:
    return {
        "id": sample["id"],
        "sample_key": sample_key,
        "metric": sample["metric"],
        "dimension": sample["dimension"],
        "prompt": sample.get("prompt"),
        "declared_video_path": sample.get("video_path"),
        "video_name": sample.get("video_name"),
        "declared_image_path": sample.get("image_path"),
        "judge_input_modality": sample.get("judge_input_modality"),
        "questions": sample["questions"],
        "prompt_file": sample["prompt_file"],
        "expected_video_path": str(video_path),
    }


def prepare_metric_records(
    *,
    metric_samples: list[dict],
    video_base_dir: Path,
    tmp_audio_dir: Path | None,
    needs_audio_dir: bool,
    prepare_media: bool,
    strict_missing_video: bool,
) -> list[dict]:
    records: list[dict] = []
    for sample in metric_samples:
        sample_key = build_sample_key(sample["metric"], sample["id"])
        video_path = resolve_video_path(video_base_dir, sample)
        one_result = build_initial_result(sample, sample_key, video_path)
        record = {
            "sample": sample,
            "sample_key": sample_key,
            "result": one_result,
            "media": None,
        }

        if not video_path.exists():
            one_result["status"] = "missing_video"
            records.append(record)
            print(f"[Skip] video not found: {video_path}")
            if strict_missing_video:
                raise FileNotFoundError(f"Missing required video: {video_path}")
            continue

        one_result["status"] = "ok"
        one_result["video_path"] = str(video_path)
        if not prepare_media:
            records.append(record)
            continue
        prepared_media = prepare_sample_media(
            sample=sample,
            video_path=video_path,
            tmp_audio_dir=tmp_audio_dir if needs_audio_dir else None,
        )
        record["media"] = prepared_media
        if prepared_media.audio_path is not None:
            one_result["audio_path"] = str(prepared_media.audio_path)
        records.append(record)

    return records


def ready_records(records: list[dict]) -> list[dict]:
    return [
        record
        for record in records
        if record["result"].get("status") == "ok" and record.get("media") is not None
    ]


def run_expert_stage(
    *,
    records: list[dict],
    expert_runtime: dict,
    expert_registry: dict,
) -> None:
    for record in ready_records(records):
        sample = record["sample"]
        record["result"]["expert"] = run_registered_experts(
            sample=sample,
            media=record["media"],
            runtime=expert_runtime,
            registry=expert_registry,
        )
        print(f"[Expert] {record['sample_key']}")


def run_mllm_stage(
    *,
    records: list[dict],
    clients: list[QwenOmniClient],
    workers: int,
) -> None:
    mllm_records = ready_records(records)
    if not clients or not mllm_records:
        return

    max_workers = max(1, min(workers, len(mllm_records)))

    def evaluate_one(index: int, record: dict) -> tuple[dict, dict]:
        client = clients[index % len(clients)]
        return record, run_qwen3_omni(client, record["sample"], record["media"])

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(evaluate_one, index, record): record
            for index, record in enumerate(mllm_records)
        }
        for future in as_completed(futures):
            record, mllm_result = future.result()
            record["result"]["mllm"] = mllm_result
            print(f"[MLLM] {record['sample_key']} status={mllm_result.get('status')}")


def save_records(records: list[dict], result_dir: Path, save_per_sample: bool) -> list[dict]:
    results: list[dict] = []
    for record in records:
        result = record["result"]
        results.append(result)
        if save_per_sample:
            save_json(result, result_dir / "per_sample" / f"{record['sample_key']}.json")
        print(f"[Done] {record['sample_key']}")
    return results


def main() -> None:
    args = parse_args()
    selected_specs = resolve_selected_specs(args.prompt_specs, args.target_tokens)
    samples = filter_samples(load_samples(selected_specs), args)

    expert_registry = build_expert_registry()
    mllm_clients = build_mllm_clients(args)
    mllm_workers = resolve_mllm_workers(args, len(mllm_clients))

    video_base_dir = resolve_video_base_dir(args.video_dir, args.video_root, args.video_model_name)
    judge_label = build_judge_label(args)
    run_name = build_run_name(args)
    result_base_dir = (
        args.output_root
        / args.video_model_name
        / judge_label
        / build_run_label(args.target_tokens)
    )
    run_name, result_dir = reserve_result_dir(result_base_dir, run_name)
    tmp_audio_dir = result_dir / "_tmp_audio"
    needs_audio_dir = selected_dimensions_need_audio(
        selected_specs=selected_specs,
        run_expert=args.run_expert,
        run_mllm=bool(mllm_clients),
    )
    run_started_local = datetime.now().astimezone()
    run_started_utc = run_started_local.astimezone(timezone.utc)

    ensure_dir(result_dir)
    if needs_audio_dir:
        ensure_dir(tmp_audio_dir)
    expert_runtime = build_expert_runtime(args, result_dir, tmp_audio_dir if needs_audio_dir else None)
    save_json(
        {
            "video_model_name": args.video_model_name,
            "prompt_root": str(args.prompt_root),
            "video_base_dir": str(video_base_dir),
            "selected_targets": [normalize_target(token) for token in args.target_tokens],
            "selected_ids": args.ids,
            "limit": args.limit,
            "metrics": [spec.metric for spec in selected_specs],
            "dimensions": sorted({spec.dimension for spec in selected_specs}),
            "run_name": run_name,
            "run_started_at_local": run_started_local.isoformat(),
            "run_started_at_utc": run_started_utc.isoformat(),
            "output_layout": "outputs/<video_model_name>/<judge_label>/<targets>/<run_name>/",
            "naming_rule": "Prefer sample.video_path relative to the model video directory, fallback to sample.video_name, then <metric>_<id>.mp4.",
            "video_layout": "videos are expected under data/videos/<model_name>/<sample.video_path>; reused metrics may point to another metric folder",
            "judge_label": judge_label,
            "a_dimension_rule": "All A-dimension evaluators must consume audio only after extracting waveform from the source video.",
            "expert_registry": {
                metric: [registration.name for registration in registrations]
                for metric, registrations in sorted(expert_registry.items())
            },
            "expert_runtime": expert_runtime,
            "mllm": (
                {
                    "enabled": True,
                    "model": args.mllm_model,
                    "base_urls": [client.config.base_url for client in mllm_clients],
                    "endpoints": [client.config.endpoint_url for client in mllm_clients],
                    "workers": mllm_workers,
                    "api_format": args.mllm_api_format,
                    "endpoint_path": (
                        mllm_clients[0].config.resolved_endpoint_path
                        if mllm_clients
                        else args.mllm_endpoint_path
                    ),
                    "timeout_sec": args.mllm_timeout_sec,
                    "max_tokens": args.mllm_max_tokens,
                    "temperature": args.mllm_temperature,
                    "video_num_frames": args.mllm_video_num_frames,
                    "api_key_env": "MLLM_API_KEY or QWEN_API_KEY",
                    "question_batching": "All judge questions for one sample are sent in one request.",
                }
                if args.run_mllm
                else {"enabled": False}
            ),
            "python_version": platform.python_version(),
            "argv": sys.argv,
        },
        result_dir / "run_config.json",
    )

    all_results: list[dict] = []

    print(f"[Config] model={args.video_model_name}")
    print(f"[Config] targets={', '.join(normalize_target(token) for token in args.target_tokens)}")
    print(f"[Config] video_base_dir={video_base_dir}")
    print("[Config] video lookup: use sample.video_path first, relative to video_base_dir; fallback to video_name.")
    if mllm_clients:
        print(
            f"[Config] mllm_endpoints={len(mllm_clients)} workers={mllm_workers} "
            "(one sample request contains all judge questions)"
        )

    samples_by_metric: dict[str, list[dict]] = defaultdict(list)
    for sample in samples:
        samples_by_metric[sample["metric"]].append(sample)

    for spec in selected_specs:
        metric_samples = samples_by_metric.get(spec.metric, [])
        print(f"[Metric] {spec.metric}: preparing {len(metric_samples)} sample(s)")
        records = prepare_metric_records(
            metric_samples=metric_samples,
            video_base_dir=video_base_dir,
            tmp_audio_dir=tmp_audio_dir if needs_audio_dir else None,
            needs_audio_dir=needs_audio_dir,
            prepare_media=args.run_expert or bool(mllm_clients),
            strict_missing_video=args.strict_missing_video,
        )

        if args.run_expert:
            print(f"[Metric] {spec.metric}: expert stage")
            run_expert_stage(
                records=records,
                expert_runtime=expert_runtime,
                expert_registry=expert_registry,
            )

        if mllm_clients:
            print(f"[Metric] {spec.metric}: MLLM stage")
            run_mllm_stage(
                records=records,
                clients=mllm_clients,
                workers=mllm_workers,
            )

        all_results.extend(save_records(records, result_dir, args.save_per_sample))

    save_json(all_results, result_dir / "all_results.json")
    save_json(summarize_results(all_results, selected_specs), result_dir / "summary.json")

    print(f"[Finished] results saved to: {result_dir}")


if __name__ == "__main__":
    main()
