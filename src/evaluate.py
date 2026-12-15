from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from eval_lib.common import (
    DEFAULT_EXPERT_CACHE_DIR,
    DEFAULT_IMAGE_ROOT,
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
from eval_lib.expert_evidence import build_expert_observation_bundle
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
        "--image-root",
        type=Path,
        default=DEFAULT_IMAGE_ROOT,
        help="Directory that contains generated reference images. Default: data/image",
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
        choices=("openai_chat", "gemini_native", "judge_http"),
        default=os.getenv("MLLM_API_FORMAT", os.getenv("QWEN_API_FORMAT", "openai_chat")),
        help=(
            "MLLM API format. Use openai_chat for vLLM/OpenAI-compatible "
            "/v1/chat/completions, gemini_native for Gemini generateContent with inlineData, "
            "or judge_http for the legacy HAVABench /judge wrapper. "
            "Default: $MLLM_API_FORMAT, $QWEN_API_FORMAT, or openai_chat"
        ),
    )
    parser.add_argument(
        "--mllm-endpoint-path",
        default=os.getenv("MLLM_ENDPOINT_PATH", os.getenv("QWEN_ENDPOINT_PATH")),
        help=(
            "Endpoint path under --mllm-base-url. Default: /v1/chat/completions "
            "for openai_chat, /v1beta/models/{model}:generateContent for gemini_native, "
            "or /judge for judge_http."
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
        "--mllm-audio-as-image-url",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Send audio data URLs in an image_url content block for compatible relays. "
            "Keep disabled for native Qwen/vLLM audio_url inputs. Default: disabled"
        ),
    )
    parser.add_argument(
        "--mllm-chat-template-kwargs",
        default=os.getenv("MLLM_CHAT_TEMPLATE_KWARGS", os.getenv("QWEN_CHAT_TEMPLATE_KWARGS")),
        help=(
            "Optional JSON object passed as chat_template_kwargs to OpenAI-compatible vLLM. "
            "For Qwen3 thinking models, use '{\"enable_thinking\": false}' to request "
            "non-thinking output. Default: $MLLM_CHAT_TEMPLATE_KWARGS or $QWEN_CHAT_TEMPLATE_KWARGS"
        ),
    )
    parser.add_argument(
        "--mllm-retry-unparsed",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Retry one MLLM request if any question is missing/unparsed or the request errors. "
            "Default: disabled"
        ),
    )
    parser.add_argument(
        "--mllm-retry-chat-template-kwargs",
        default=os.getenv("MLLM_RETRY_CHAT_TEMPLATE_KWARGS", '{"enable_thinking": false}'),
        help=(
            "JSON chat_template_kwargs used only for --mllm-retry-unparsed fallback requests. "
            "Default disables Qwen thinking: '{\"enable_thinking\": false}'"
        ),
    )
    parser.add_argument(
        "--mllm-retry-max-tokens",
        type=int,
        default=int(os.getenv("MLLM_RETRY_MAX_TOKENS", "1024")),
        help="Max tokens for --mllm-retry-unparsed fallback requests. Default: 1024",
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
        "--mllm-expert-evidence-mode",
        choices=("none", "observations"),
        default="none",
        help=(
            "Optionally provide score-free specialist observations to the MLLM after "
            "the expert stage. Requires --run-expert and --run-mllm. Default: none"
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
        "--run-nisqa",
        action=argparse.BooleanOptionalAction,
        default=os.getenv("HAVA_RUN_NISQA", "0") == "1",
        help=(
            "Run optional NISQA and NISQA-TTS A1 audio experts in addition to DNSMOS. "
            "Default: disabled unless HAVA_RUN_NISQA=1"
        ),
    )
    parser.add_argument(
        "--nisqa-python-bin",
        default=os.getenv("NISQA_PYTHON_BIN", sys.executable),
        help="Python executable for NISQA run_predict.py. Default: current Python or $NISQA_PYTHON_BIN",
    )
    parser.add_argument(
        "--nisqa-repo-dir",
        type=Path,
        default=Path(os.getenv("NISQA_REPO_DIR")) if os.getenv("NISQA_REPO_DIR") else None,
        help=(
            "Local NISQA repo directory containing run_predict.py. If unset and "
            "--auto-download-experts is enabled, cached/downloaded assets under "
            "--expert-asset-dir are used."
        ),
    )
    parser.add_argument(
        "--nisqa-quality-model",
        type=Path,
        default=Path(os.getenv("NISQA_MODEL_PATH")) if os.getenv("NISQA_MODEL_PATH") else None,
        help="Path to NISQA quality model weights, typically weights/nisqa.tar.",
    )
    parser.add_argument(
        "--nisqa-tts-model",
        type=Path,
        default=Path(os.getenv("NISQA_TTS_MODEL_PATH")) if os.getenv("NISQA_TTS_MODEL_PATH") else None,
        help="Path to NISQA-TTS model weights, typically weights/nisqa_tts.tar.",
    )
    parser.add_argument(
        "--nisqa-repo-ref",
        default=os.getenv("NISQA_REPO_REF", "master"),
        help="NISQA GitHub ref used when auto-downloading assets. Default: master",
    )
    parser.add_argument(
        "--nisqa-batch-size",
        type=int,
        default=int(os.getenv("NISQA_BATCH_SIZE", "1")),
        help="Batch size passed to NISQA run_predict.py. Default: 1",
    )
    parser.add_argument(
        "--nisqa-num-workers",
        type=int,
        default=int(os.getenv("NISQA_NUM_WORKERS", "0")),
        help="Worker count passed to NISQA run_predict.py. Default: 0",
    )
    parser.add_argument(
        "--run-whisper-asr",
        action=argparse.BooleanOptionalAction,
        default=os.getenv("HAVA_RUN_WHISPER_ASR", "1") != "0",
        help=(
            "Run registered Whisper ASR auxiliary experts such as AT2 language "
            "intelligibility. Default: enabled unless HAVA_RUN_WHISPER_ASR=0"
        ),
    )
    parser.add_argument(
        "--whisper-bin",
        default=os.getenv("WHISPER_BIN"),
        help="Whisper CLI executable for ASR experts. Default: $WHISPER_BIN or PATH lookup.",
    )
    parser.add_argument(
        "--whisper-model",
        default=os.getenv("WHISPER_MODEL", "tiny"),
        help="Whisper model name for ASR experts. Default: tiny.",
    )
    parser.add_argument(
        "--whisper-model-dir",
        type=Path,
        default=Path(os.getenv("WHISPER_MODEL_DIR")) if os.getenv("WHISPER_MODEL_DIR") else None,
        help="Whisper model cache directory. Default: <expert-asset-dir>/whisper.",
    )
    parser.add_argument(
        "--whisper-device",
        default=os.getenv("WHISPER_DEVICE", "cpu"),
        help="Whisper device for ASR experts. Default: cpu.",
    )
    parser.add_argument(
        "--whisper-overwrite",
        action=argparse.BooleanOptionalAction,
        default=os.getenv("WHISPER_OVERWRITE", "0") == "1",
        help="Overwrite cached Whisper ASR JSON outputs. Default: disabled.",
    )
    parser.add_argument(
        "--whisper-timeout-sec",
        type=int,
        default=int(os.getenv("WHISPER_TIMEOUT_SEC", "300")),
        help="Per-sample Whisper CLI timeout in seconds. Default: 300.",
    )
    parser.add_argument(
        "--a2-timbre-sample-rate",
        type=int,
        default=int(os.getenv("A2_TIMBRE_SAMPLE_RATE", "16000")),
        help="Sample rate used by the A2 acoustic timbre proxy. Default: 16000.",
    )
    parser.add_argument(
        "--a2-timbre-max-duration-sec",
        type=float,
        default=float(os.getenv("A2_TIMBRE_MAX_DURATION_SEC", "20")),
        help="Maximum audio duration analyzed by the A2 acoustic timbre proxy. Default: 20 seconds.",
    )
    parser.add_argument(
        "--a2-timbre-hop-length",
        type=int,
        default=int(os.getenv("A2_TIMBRE_HOP_LENGTH", "256")),
        help="STFT/onset hop length used by the A2 acoustic timbre proxy. Default: 256.",
    )
    parser.add_argument(
        "--a2-clap-model-dir",
        type=Path,
        default=Path(os.getenv("A2_CLAP_MODEL_DIR", "")) if os.getenv("A2_CLAP_MODEL_DIR") else None,
        help="Local HuggingFace-compatible CLAP/AudioCLAP model directory for A2 semantic timbre scoring. Default: <expert-asset-dir>/a2_clap.",
    )
    parser.add_argument(
        "--a2-clap-device",
        default=os.getenv("A2_CLAP_DEVICE", "cpu"),
        help="Device for A2 semantic CLAP scoring. Default: cpu.",
    )
    parser.add_argument(
        "--a2-clap-sample-rate",
        type=int,
        default=int(os.getenv("A2_CLAP_SAMPLE_RATE", "48000")),
        help="Sample rate used by the A2 semantic CLAP expert. Default: 48000.",
    )
    parser.add_argument(
        "--a2-clap-max-duration-sec",
        type=float,
        default=float(os.getenv("A2_CLAP_MAX_DURATION_SEC", "20")),
        help="Maximum audio duration analyzed by the A2 semantic CLAP expert. Default: 20 seconds.",
    )
    parser.add_argument(
        "--no-run-a2-clap",
        dest="run_a2_clap",
        action="store_false",
        default=os.getenv("RUN_A2_CLAP", "1") not in {"0", "false", "False"},
        help="Disable the optional A2 semantic CLAP expert even if A2 is evaluated.",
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
        "--v2-lowlevel-sample-frames",
        type=int,
        default=int(os.getenv("V2_LOWLEVEL_SAMPLE_FRAMES", "32")),
        help="Sampled frames for V2 low-level visual artifact proxy. Default: 32",
    )
    parser.add_argument(
        "--v2-lowlevel-resize-width",
        type=int,
        default=int(os.getenv("V2_LOWLEVEL_RESIZE_WIDTH", "256")),
        help="Resize sampled frames to this width for V2 low-level visual proxy. Default: 256",
    )
    parser.add_argument(
        "--vt2-motion-sample-frames",
        type=int,
        default=int(os.getenv("VT2_MOTION_SAMPLE_FRAMES", "32")),
        help="Sampled frames for VT2 low-level scene-motion proxy. Default: 32",
    )
    parser.add_argument(
        "--vt2-motion-resize-width",
        type=int,
        default=int(os.getenv("VT2_MOTION_RESIZE_WIDTH", "256")),
        help="Resize sampled frames/reference image to this width for VT2 scene-motion proxy. Default: 256",
    )
    parser.add_argument(
        "--v3-motion-sample-frames",
        type=int,
        default=int(os.getenv("V3_MOTION_SAMPLE_FRAMES", "48")),
        help="Sampled frames for V3 low-level motion-continuity proxy. Default: 48",
    )
    parser.add_argument(
        "--v3-motion-resize-width",
        type=int,
        default=int(os.getenv("V3_MOTION_RESIZE_WIDTH", "256")),
        help="Resize sampled frames to this width for V3 motion-continuity proxy. Default: 256",
    )
    parser.add_argument(
        "--avt5-ui-sample-frames",
        type=int,
        default=int(os.getenv("AVT5_UI_SAMPLE_FRAMES", "32")),
        help="Sampled frames for AVT5 low-level UI-layout proxy. Default: 32",
    )
    parser.add_argument(
        "--no-run-avt5-ui-layout-proxy",
        dest="run_avt5_ui_layout_proxy",
        action="store_false",
        default=os.getenv("RUN_AVT5_UI_LAYOUT_PROXY", "1") not in {"0", "false", "False"},
        help="Disable the AVT5 low-level UI-layout proxy even if AVT5 is evaluated.",
    )
    parser.add_argument(
        "--avt5-ui-resize-width",
        type=int,
        default=int(os.getenv("AVT5_UI_RESIZE_WIDTH", "320")),
        help="Resize sampled frames to this width for AVT5 low-level UI-layout proxy. Default: 320",
    )
    parser.add_argument(
        "--avt5-ui-semantic-external-command",
        default=os.getenv("AVT5_UI_SEMANTIC_EXTERNAL_COMMAND", ""),
        help=(
            "External local AVT5 semantic UI parser command. It may use placeholders such as "
            "{video}, {audio}, {image}, {sample_json}, and {model_dir}; stdout must contain JSON with a numeric score."
        ),
    )
    parser.add_argument(
        "--avt5-ui-semantic-external-model-dir",
        type=Path,
        default=Path(os.getenv("AVT5_UI_SEMANTIC_EXTERNAL_MODEL_DIR", "")) if os.getenv("AVT5_UI_SEMANTIC_EXTERNAL_MODEL_DIR") else None,
        help="Local UI/layout parser model directory for AVT5 external semantic scorer. Default: <expert-asset-dir>/avt5_ui_semantic.",
    )
    parser.add_argument(
        "--avt5-ui-semantic-external-score-field",
        default=os.getenv("AVT5_UI_SEMANTIC_EXTERNAL_SCORE_FIELD", ""),
        help="Optional dotted JSON field to read from the external AVT5 semantic UI scorer output. Default: auto-detect common score fields.",
    )
    parser.add_argument(
        "--avt5-ui-semantic-external-timeout-sec",
        type=int,
        default=int(os.getenv("AVT5_UI_SEMANTIC_EXTERNAL_TIMEOUT_SEC", "300")),
        help="Per-sample timeout for the AVT5 external semantic UI scorer. Default: 300.",
    )
    parser.add_argument(
        "--avt5-ui-semantic-external-cwd",
        type=Path,
        default=Path(os.getenv("AVT5_UI_SEMANTIC_EXTERNAL_CWD", "")) if os.getenv("AVT5_UI_SEMANTIC_EXTERNAL_CWD") else None,
        help="Optional working directory for the AVT5 external semantic UI scorer.",
    )
    parser.add_argument(
        "--no-avt5-ui-semantic-external-require-model-dir",
        dest="avt5_ui_semantic_external_require_model_dir",
        action="store_false",
        default=os.getenv("AVT5_UI_SEMANTIC_EXTERNAL_REQUIRE_MODEL_DIR", "1") not in {"0", "false", "False"},
        help="Allow the AVT5 external semantic UI command to run without an existing model directory.",
    )
    parser.add_argument(
        "--no-run-avt5-ui-semantic-external",
        dest="run_avt5_ui_semantic_external",
        action="store_false",
        default=os.getenv("RUN_AVT5_UI_SEMANTIC_EXTERNAL", "1") not in {"0", "false", "False"},
        help="Disable the optional AVT5 external semantic UI expert even if AVT5 is evaluated.",
    )
    parser.add_argument(
        "--visible-text-ocr-engine",
        default=os.getenv("VISIBLE_TEXT_OCR_ENGINE", "auto"),
        help=(
            "OCR engine for AVT1/AVT5 exact visible-text expert. "
            "Supported: auto, tesseract, pytesseract, easyocr, paddleocr. Default: auto"
        ),
    )
    parser.add_argument(
        "--no-run-visible-text-ocr",
        dest="run_visible_text_ocr",
        action="store_false",
        default=os.getenv("RUN_VISIBLE_TEXT_OCR", "1") not in {"0", "false", "False"},
        help="Disable the AVT visible-text OCR expert even if AVT1/AVT5 is evaluated.",
    )
    parser.add_argument(
        "--visible-text-ocr-bin",
        default=os.getenv("VISIBLE_TEXT_OCR_BIN"),
        help=(
            "Path/name of tesseract binary for AVT1/AVT5 exact visible-text expert. "
            "Used by tesseract and pytesseract. Default: auto-detect tesseract"
        ),
    )
    parser.add_argument(
        "--visible-text-ocr-langs",
        default=os.getenv("VISIBLE_TEXT_OCR_LANGS", "eng+chi_sim"),
        help="Tesseract language list for AVT1/AVT5 exact visible-text expert. Default: eng+chi_sim",
    )
    parser.add_argument(
        "--visible-text-ocr-psm",
        default=os.getenv("VISIBLE_TEXT_OCR_PSM", "6"),
        help="Tesseract page segmentation mode for AVT1/AVT5 exact visible-text expert. Default: 6",
    )
    parser.add_argument(
        "--visible-text-ocr-sample-frames",
        type=int,
        default=int(os.getenv("VISIBLE_TEXT_OCR_SAMPLE_FRAMES", "16")),
        help="Sampled frames for AVT1/AVT5 exact visible-text OCR expert. Default: 16",
    )
    parser.add_argument(
        "--visible-text-ocr-resize-width",
        type=int,
        default=int(os.getenv("VISIBLE_TEXT_OCR_RESIZE_WIDTH", "960")),
        help="Resize sampled frames to this width for AVT1/AVT5 exact visible-text OCR expert. Default: 960",
    )
    parser.add_argument(
        "--visible-text-ocr-timeout-sec",
        type=int,
        default=int(os.getenv("VISIBLE_TEXT_OCR_TIMEOUT_SEC", "20")),
        help="Per-frame OCR timeout for AVT1/AVT5 exact visible-text expert. Default: 20",
    )
    parser.add_argument(
        "--av1-lipsync-sample-frames",
        type=int,
        default=int(os.getenv("AV1_LIPSYNC_SAMPLE_FRAMES", "48")),
        help="Sampled frames for AV1 audio-mouth lip-sync proxy. Default: 48",
    )
    parser.add_argument(
        "--av1-lipsync-resize-width",
        type=int,
        default=int(os.getenv("AV1_LIPSYNC_RESIZE_WIDTH", "320")),
        help="Resize sampled frames to this width for AV1 lip-sync proxy. Default: 320",
    )
    parser.add_argument(
        "--av1-lipsync-audio-window-sec",
        type=float,
        default=float(os.getenv("AV1_LIPSYNC_AUDIO_WINDOW_SEC", "0.12")),
        help="Audio RMS window in seconds for AV1 lip-sync proxy. Default: 0.12",
    )
    parser.add_argument(
        "--av1-lipsync-max-lag-sec",
        type=float,
        default=float(os.getenv("AV1_LIPSYNC_MAX_LAG_SEC", "0.45")),
        help="Maximum audio-mouth lag searched by AV1 lip-sync proxy. Default: 0.45",
    )
    parser.add_argument(
        "--av1-lipsync-external-command",
        default=os.getenv("AV1_LIPSYNC_EXTERNAL_COMMAND", ""),
        help=(
            "External local AV1 lip-sync scorer command. It may use placeholders such as "
            "{video}, {audio}, {sample_json}, and {model_dir}; stdout must contain JSON with a numeric score."
        ),
    )
    parser.add_argument(
        "--av1-lipsync-external-model-dir",
        type=Path,
        default=Path(os.getenv("AV1_LIPSYNC_EXTERNAL_MODEL_DIR", "")) if os.getenv("AV1_LIPSYNC_EXTERNAL_MODEL_DIR") else None,
        help="Local SyncNet/TalkNet/AV-HuBERT-style model directory for AV1 external scorer. Default: <expert-asset-dir>/av1_lipsync.",
    )
    parser.add_argument(
        "--av1-lipsync-external-score-field",
        default=os.getenv("AV1_LIPSYNC_EXTERNAL_SCORE_FIELD", ""),
        help="Optional dotted JSON field to read from the external AV1 scorer output. Default: auto-detect common score fields.",
    )
    parser.add_argument(
        "--av1-lipsync-external-timeout-sec",
        type=int,
        default=int(os.getenv("AV1_LIPSYNC_EXTERNAL_TIMEOUT_SEC", "300")),
        help="Per-sample timeout for the AV1 external lip-sync scorer. Default: 300.",
    )
    parser.add_argument(
        "--av1-lipsync-external-cwd",
        type=Path,
        default=Path(os.getenv("AV1_LIPSYNC_EXTERNAL_CWD", "")) if os.getenv("AV1_LIPSYNC_EXTERNAL_CWD") else None,
        help="Optional working directory for the AV1 external lip-sync scorer.",
    )
    parser.add_argument(
        "--no-av1-lipsync-external-require-model-dir",
        dest="av1_lipsync_external_require_model_dir",
        action="store_false",
        default=os.getenv("AV1_LIPSYNC_EXTERNAL_REQUIRE_MODEL_DIR", "1") not in {"0", "false", "False"},
        help="Allow the AV1 external command to run without an existing model directory.",
    )
    parser.add_argument(
        "--no-run-av1-lipsync-external",
        dest="run_av1_lipsync_external",
        action="store_false",
        default=os.getenv("RUN_AV1_LIPSYNC_EXTERNAL", "1") not in {"0", "false", "False"},
        help="Disable the optional AV1 external lip-sync expert even if AV1 is evaluated.",
    )
    parser.add_argument(
        "--av2-active-sample-frames",
        type=int,
        default=int(os.getenv("AV2_ACTIVE_SAMPLE_FRAMES", "48")),
        help="Sampled frames for AV2 active-speaker gross proxy. Default: 48",
    )
    parser.add_argument(
        "--no-run-av2-active-speaker-proxy",
        dest="run_av2_active_speaker_proxy",
        action="store_false",
        default=os.getenv("RUN_AV2_ACTIVE_SPEAKER_PROXY", "1") not in {"0", "false", "False"},
        help="Disable the AV2 active-speaker proxy even if AV2 is evaluated.",
    )
    parser.add_argument(
        "--av2-active-resize-width",
        type=int,
        default=int(os.getenv("AV2_ACTIVE_RESIZE_WIDTH", "320")),
        help="Resize sampled frames to this width for AV2 active-speaker proxy. Default: 320",
    )
    parser.add_argument(
        "--av2-active-audio-window-sec",
        type=float,
        default=float(os.getenv("AV2_ACTIVE_AUDIO_WINDOW_SEC", "0.12")),
        help="Audio RMS window in seconds for AV2 active-speaker proxy. Default: 0.12",
    )
    parser.add_argument(
        "--av2-active-max-faces",
        type=int,
        default=int(os.getenv("AV2_ACTIVE_MAX_FACES", "4")),
        help="Maximum visible faces tracked by AV2 active-speaker proxy. Default: 4",
    )
    parser.add_argument(
        "--av2-active-speaker-external-command",
        default=os.getenv("AV2_ACTIVE_SPEAKER_EXTERNAL_COMMAND", ""),
        help=(
            "External local AV2 active-speaker localization scorer command. It may use placeholders such as "
            "{video}, {audio}, {sample_json}, and {model_dir}; stdout must contain JSON with a numeric score."
        ),
    )
    parser.add_argument(
        "--av2-active-speaker-external-model-dir",
        type=Path,
        default=Path(os.getenv("AV2_ACTIVE_SPEAKER_EXTERNAL_MODEL_DIR", "")) if os.getenv("AV2_ACTIVE_SPEAKER_EXTERNAL_MODEL_DIR") else None,
        help="Local TalkNet/AVA-active-speaker/ASD-style model directory for AV2 external active-speaker scorer. Default: <expert-asset-dir>/av2_active_speaker.",
    )
    parser.add_argument(
        "--av2-active-speaker-external-score-field",
        default=os.getenv("AV2_ACTIVE_SPEAKER_EXTERNAL_SCORE_FIELD", ""),
        help="Optional dotted JSON field to read from the external AV2 active-speaker scorer output. Default: auto-detect common score fields.",
    )
    parser.add_argument(
        "--av2-active-speaker-external-timeout-sec",
        type=int,
        default=int(os.getenv("AV2_ACTIVE_SPEAKER_EXTERNAL_TIMEOUT_SEC", "300")),
        help="Per-sample timeout for the AV2 external active-speaker scorer. Default: 300.",
    )
    parser.add_argument(
        "--av2-active-speaker-external-cwd",
        type=Path,
        default=Path(os.getenv("AV2_ACTIVE_SPEAKER_EXTERNAL_CWD", "")) if os.getenv("AV2_ACTIVE_SPEAKER_EXTERNAL_CWD") else None,
        help="Optional working directory for the AV2 external active-speaker scorer.",
    )
    parser.add_argument(
        "--no-av2-active-speaker-external-require-model-dir",
        dest="av2_active_speaker_external_require_model_dir",
        action="store_false",
        default=os.getenv("AV2_ACTIVE_SPEAKER_EXTERNAL_REQUIRE_MODEL_DIR", "1") not in {"0", "false", "False"},
        help="Allow the AV2 external active-speaker command to run without an existing model directory.",
    )
    parser.add_argument(
        "--no-run-av2-active-speaker-external",
        dest="run_av2_active_speaker_external",
        action="store_false",
        default=os.getenv("RUN_AV2_ACTIVE_SPEAKER_EXTERNAL", "1") not in {"0", "false", "False"},
        help="Disable the optional AV2 external active-speaker localization expert even if AV2 is evaluated.",
    )
    parser.add_argument(
        "--av2-diarization-pipeline-dir",
        type=Path,
        default=Path(os.getenv("AV2_DIARIZATION_PIPELINE_DIR", "")) if os.getenv("AV2_DIARIZATION_PIPELINE_DIR") else None,
        help="Local pyannote-compatible diarization pipeline directory for AV2 optional diarization. Default: <expert-asset-dir>/av2_diarization.",
    )
    parser.add_argument(
        "--av2-diarization-device",
        default=os.getenv("AV2_DIARIZATION_DEVICE", "cpu"),
        help="Device for AV2 optional diarization. Default: cpu.",
    )
    parser.add_argument(
        "--av2-diarization-min-speakers",
        type=int,
        default=int(os.getenv("AV2_DIARIZATION_MIN_SPEAKERS", "1")),
        help="Minimum speakers passed to the AV2 diarization pipeline. Default: 1.",
    )
    parser.add_argument(
        "--av2-diarization-max-speakers",
        type=int,
        default=int(os.getenv("AV2_DIARIZATION_MAX_SPEAKERS", "4")),
        help="Maximum speakers passed to the AV2 diarization pipeline. Default: 4.",
    )
    parser.add_argument(
        "--no-run-av2-diarization",
        dest="run_av2_diarization",
        action="store_false",
        default=os.getenv("RUN_AV2_DIARIZATION", "1") not in {"0", "false", "False"},
        help="Disable the optional AV2 diarization expert even if AV2 is evaluated.",
    )
    parser.add_argument(
        "--av2-voice-binding-external-command",
        default=os.getenv("AV2_VOICE_BINDING_EXTERNAL_COMMAND", ""),
        help=(
            "External local AV2 voice-person binding scorer command. It may use placeholders such as "
            "{video}, {audio}, {sample_json}, and {model_dir}; stdout must contain JSON with a numeric score."
        ),
    )
    parser.add_argument(
        "--av2-voice-binding-external-model-dir",
        type=Path,
        default=Path(os.getenv("AV2_VOICE_BINDING_EXTERNAL_MODEL_DIR", "")) if os.getenv("AV2_VOICE_BINDING_EXTERNAL_MODEL_DIR") else None,
        help="Local speaker/face/active-speaker binding model directory for AV2 external scorer. Default: <expert-asset-dir>/av2_voice_binding.",
    )
    parser.add_argument(
        "--av2-voice-binding-external-score-field",
        default=os.getenv("AV2_VOICE_BINDING_EXTERNAL_SCORE_FIELD", ""),
        help="Optional dotted JSON field to read from the external AV2 voice-binding scorer output. Default: auto-detect common score fields.",
    )
    parser.add_argument(
        "--av2-voice-binding-external-timeout-sec",
        type=int,
        default=int(os.getenv("AV2_VOICE_BINDING_EXTERNAL_TIMEOUT_SEC", "300")),
        help="Per-sample timeout for the AV2 external voice-binding scorer. Default: 300.",
    )
    parser.add_argument(
        "--av2-voice-binding-external-cwd",
        type=Path,
        default=Path(os.getenv("AV2_VOICE_BINDING_EXTERNAL_CWD", "")) if os.getenv("AV2_VOICE_BINDING_EXTERNAL_CWD") else None,
        help="Optional working directory for the AV2 external voice-binding scorer.",
    )
    parser.add_argument(
        "--no-av2-voice-binding-external-require-model-dir",
        dest="av2_voice_binding_external_require_model_dir",
        action="store_false",
        default=os.getenv("AV2_VOICE_BINDING_EXTERNAL_REQUIRE_MODEL_DIR", "1") not in {"0", "false", "False"},
        help="Allow the AV2 external command to run without an existing model directory.",
    )
    parser.add_argument(
        "--no-run-av2-voice-binding-external",
        dest="run_av2_voice_binding_external",
        action="store_false",
        default=os.getenv("RUN_AV2_VOICE_BINDING_EXTERNAL", "1") not in {"0", "false", "False"},
        help="Disable the optional AV2 external voice-person binding expert even if AV2 is evaluated.",
    )
    parser.add_argument(
        "--av3-action-sample-frames",
        type=int,
        default=int(os.getenv("AV3_ACTION_SAMPLE_FRAMES", "64")),
        help="Sampled frames for AV3 action-sync proxy. Default: 64",
    )
    parser.add_argument(
        "--no-run-av3-action-sync-proxy",
        dest="run_av3_action_sync_proxy",
        action="store_false",
        default=os.getenv("RUN_AV3_ACTION_SYNC_PROXY", "1") not in {"0", "false", "False"},
        help="Disable the AV3 action-sync onset proxy even if AV3 is evaluated.",
    )
    parser.add_argument(
        "--av3-action-resize-width",
        type=int,
        default=int(os.getenv("AV3_ACTION_RESIZE_WIDTH", "320")),
        help="Resize sampled frames to this width for AV3 action-sync proxy. Default: 320",
    )
    parser.add_argument(
        "--av3-action-audio-window-sec",
        type=float,
        default=float(os.getenv("AV3_ACTION_AUDIO_WINDOW_SEC", "0.10")),
        help="Audio RMS window in seconds for AV3 action-sync proxy. Default: 0.10",
    )
    parser.add_argument(
        "--av3-action-max-lag-sec",
        type=float,
        default=float(os.getenv("AV3_ACTION_MAX_LAG_SEC", "0.65")),
        help="Maximum audio-visual lag searched by AV3 action-sync proxy. Default: 0.65",
    )
    parser.add_argument(
        "--av3-event-clap-model-dir",
        type=Path,
        default=Path(os.getenv("AV3_EVENT_CLAP_MODEL_DIR", "")) if os.getenv("AV3_EVENT_CLAP_MODEL_DIR") else None,
        help="Local CLAP/AudioCLAP model directory for AV3 semantic audio-event route. Default: <expert-asset-dir>/av3_event_clap, falling back to <expert-asset-dir>/a2_clap.",
    )
    parser.add_argument(
        "--av3-event-clap-device",
        default=os.getenv("AV3_EVENT_CLAP_DEVICE", "cpu"),
        help="Device for AV3 semantic audio-event CLAP route. Default: cpu.",
    )
    parser.add_argument(
        "--av3-event-clap-sample-rate",
        type=int,
        default=int(os.getenv("AV3_EVENT_CLAP_SAMPLE_RATE", "48000")),
        help="Audio sample rate for AV3 semantic audio-event CLAP route. Default: 48000.",
    )
    parser.add_argument(
        "--av3-event-clap-max-duration-sec",
        type=float,
        default=float(os.getenv("AV3_EVENT_CLAP_MAX_DURATION_SEC", "20.0")),
        help="Max audio duration for AV3 semantic audio-event CLAP route. Default: 20.0.",
    )
    parser.add_argument(
        "--no-run-av3-event-clap",
        dest="run_av3_event_clap",
        action="store_false",
        default=os.getenv("RUN_AV3_EVENT_CLAP", "1") not in {"0", "false", "False"},
        help="Disable the optional AV3 semantic audio-event CLAP route even if AV3 is evaluated.",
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
    if args.mllm_expert_evidence_mode != "none" and not (args.run_expert and args.run_mllm):
        parser.error(
            "--mllm-expert-evidence-mode observations requires both "
            "--run-expert and --run-mllm."
        )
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
        if args.mllm_expert_evidence_mode != "none":
            labels.append(f"expert_evidence_{args.mllm_expert_evidence_mode}")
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
        return dedupe_preserve_order(urls)
    return dedupe_preserve_order(split_csv_values([args.mllm_base_url]))


def dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def get_mllm_api_key() -> str | None:
    return os.getenv("MLLM_API_KEY") or os.getenv("QWEN_API_KEY")


def parse_mllm_chat_template_kwargs(raw_value: str | None) -> dict | None:
    if raw_value is None or not raw_value.strip():
        return None
    try:
        parsed = json.loads(raw_value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--mllm-chat-template-kwargs must be a JSON object: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("--mllm-chat-template-kwargs must parse to a JSON object.")
    return parsed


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
    chat_template_kwargs = parse_mllm_chat_template_kwargs(args.mllm_chat_template_kwargs)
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
                chat_template_kwargs=chat_template_kwargs,
                audio_as_image_url=args.mllm_audio_as_image_url,
            )
        )
        for base_url in base_urls
    ]


def build_mllm_retry_clients(args: argparse.Namespace, clients: list[QwenOmniClient]) -> list[QwenOmniClient]:
    if not args.run_mllm or not args.mllm_retry_unparsed or not clients:
        return []
    retry_chat_template_kwargs = parse_mllm_chat_template_kwargs(args.mllm_retry_chat_template_kwargs)
    return [
        QwenOmniClient(
            replace(
                client.config,
                max_tokens=args.mllm_retry_max_tokens,
                chat_template_kwargs=retry_chat_template_kwargs,
            )
        )
        for client in clients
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
        "expert_asset_dir": args.expert_asset_dir,
        "dnsmos": {
            "cache_dir": args.expert_asset_dir / "dnsmos",
        },
        "nisqa": {
            "enabled": args.run_nisqa,
            "python_bin": args.nisqa_python_bin,
            "repo_dir": args.nisqa_repo_dir,
            "quality_model_path": args.nisqa_quality_model,
            "tts_model_path": args.nisqa_tts_model,
            "repo_ref": args.nisqa_repo_ref,
            "batch_size": args.nisqa_batch_size,
            "num_workers": args.nisqa_num_workers,
            "cache_dir": args.expert_asset_dir,
            "auto_download": args.auto_download_experts,
        },
        "whisper_asr": {
            "enabled": args.run_whisper_asr,
            "bin": args.whisper_bin,
            "model": args.whisper_model,
            "model_dir": args.whisper_model_dir or args.expert_asset_dir / "whisper",
            "device": args.whisper_device,
            "overwrite": args.whisper_overwrite,
            "timeout_sec": args.whisper_timeout_sec,
        },
        "a2_timbre_acoustic": {
            "sample_rate": args.a2_timbre_sample_rate,
            "max_duration_sec": args.a2_timbre_max_duration_sec,
            "hop_length": args.a2_timbre_hop_length,
        },
        "a2_timbre_clap": {
            "enabled": args.run_a2_clap,
            "model_dir": args.a2_clap_model_dir or args.expert_asset_dir / "a2_clap",
            "device": args.a2_clap_device,
            "sample_rate": args.a2_clap_sample_rate,
            "max_duration_sec": args.a2_clap_max_duration_sec,
        },
        "insightface": insightface_runtime,
        "v2_lowlevel_visual": {
            "sample_frames": args.v2_lowlevel_sample_frames,
            "resize_width": args.v2_lowlevel_resize_width,
        },
        "vt2_scene_motion": {
            "sample_frames": args.vt2_motion_sample_frames,
            "resize_width": args.vt2_motion_resize_width,
        },
        "v3_motion_continuity": {
            "sample_frames": args.v3_motion_sample_frames,
            "resize_width": args.v3_motion_resize_width,
        },
        "avt5_ui_layout": {
            "enabled": args.run_avt5_ui_layout_proxy,
            "sample_frames": args.avt5_ui_sample_frames,
            "resize_width": args.avt5_ui_resize_width,
        },
        "avt5_ui_semantic_external": {
            "enabled": args.run_avt5_ui_semantic_external,
            "command": args.avt5_ui_semantic_external_command,
            "model_dir": args.avt5_ui_semantic_external_model_dir or args.expert_asset_dir / "avt5_ui_semantic",
            "score_field": args.avt5_ui_semantic_external_score_field,
            "timeout_sec": args.avt5_ui_semantic_external_timeout_sec,
            "cwd": args.avt5_ui_semantic_external_cwd,
            "require_model_dir": args.avt5_ui_semantic_external_require_model_dir,
        },
        "visible_text_ocr": {
            "enabled": args.run_visible_text_ocr,
            "engine": args.visible_text_ocr_engine,
            "bin": args.visible_text_ocr_bin,
            "langs": args.visible_text_ocr_langs,
            "psm": args.visible_text_ocr_psm,
            "sample_frames": args.visible_text_ocr_sample_frames,
            "resize_width": args.visible_text_ocr_resize_width,
            "timeout_sec": args.visible_text_ocr_timeout_sec,
        },
        "av1_lipsync_proxy": {
            "sample_frames": args.av1_lipsync_sample_frames,
            "resize_width": args.av1_lipsync_resize_width,
            "audio_window_sec": args.av1_lipsync_audio_window_sec,
            "max_lag_sec": args.av1_lipsync_max_lag_sec,
        },
        "av1_lipsync_external": {
            "enabled": args.run_av1_lipsync_external,
            "command": args.av1_lipsync_external_command,
            "model_dir": args.av1_lipsync_external_model_dir or args.expert_asset_dir / "av1_lipsync",
            "score_field": args.av1_lipsync_external_score_field,
            "timeout_sec": args.av1_lipsync_external_timeout_sec,
            "cwd": args.av1_lipsync_external_cwd,
            "require_model_dir": args.av1_lipsync_external_require_model_dir,
        },
        "av2_active_speaker_proxy": {
            "enabled": args.run_av2_active_speaker_proxy,
            "sample_frames": args.av2_active_sample_frames,
            "resize_width": args.av2_active_resize_width,
            "audio_window_sec": args.av2_active_audio_window_sec,
            "max_faces": args.av2_active_max_faces,
        },
        "av2_active_speaker_external": {
            "enabled": args.run_av2_active_speaker_external,
            "command": args.av2_active_speaker_external_command,
            "model_dir": args.av2_active_speaker_external_model_dir or args.expert_asset_dir / "av2_active_speaker",
            "score_field": args.av2_active_speaker_external_score_field,
            "timeout_sec": args.av2_active_speaker_external_timeout_sec,
            "cwd": args.av2_active_speaker_external_cwd,
            "require_model_dir": args.av2_active_speaker_external_require_model_dir,
        },
        "av2_diarization": {
            "enabled": args.run_av2_diarization,
            "pipeline_dir": args.av2_diarization_pipeline_dir or args.expert_asset_dir / "av2_diarization",
            "device": args.av2_diarization_device,
            "min_speakers": args.av2_diarization_min_speakers,
            "max_speakers": args.av2_diarization_max_speakers,
        },
        "av2_voice_binding_external": {
            "enabled": args.run_av2_voice_binding_external,
            "command": args.av2_voice_binding_external_command,
            "model_dir": args.av2_voice_binding_external_model_dir or args.expert_asset_dir / "av2_voice_binding",
            "score_field": args.av2_voice_binding_external_score_field,
            "timeout_sec": args.av2_voice_binding_external_timeout_sec,
            "cwd": args.av2_voice_binding_external_cwd,
            "require_model_dir": args.av2_voice_binding_external_require_model_dir,
        },
        "av3_action_sync_proxy": {
            "enabled": args.run_av3_action_sync_proxy,
            "sample_frames": args.av3_action_sample_frames,
            "resize_width": args.av3_action_resize_width,
            "audio_window_sec": args.av3_action_audio_window_sec,
            "max_lag_sec": args.av3_action_max_lag_sec,
        },
        "av3_event_clap": {
            "enabled": args.run_av3_event_clap,
            "model_dir": args.av3_event_clap_model_dir,
            "device": args.av3_event_clap_device,
            "sample_rate": args.av3_event_clap_sample_rate,
            "max_duration_sec": args.av3_event_clap_max_duration_sec,
        },
    }


def build_initial_result(sample: dict, sample_key: str, video_path: Path) -> dict:
    return {
        "id": sample["id"],
        "sample_id": sample.get("sample_id"),
        "sample_key": sample_key,
        "metric": sample["metric"],
        "dimension": sample["dimension"],
        "prompt_family": sample.get("prompt_family"),
        "prompt_variant": sample.get("prompt_variant"),
        "language": sample.get("language"),
        "generation_mode": sample.get("generation_mode"),
        "shared_media_id": sample.get("shared_media_id"),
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
    image_root: Path,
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
            image_root=image_root,
        )
        record["media"] = prepared_media
        if prepared_media.audio_path is not None:
            one_result["audio_path"] = str(prepared_media.audio_path)
        if prepared_media.video_path is not None:
            one_result["judge_video_path"] = str(prepared_media.video_path)
            one_result["judge_video_audio_stripped"] = prepared_media.video_audio_stripped
        if prepared_media.image_path is not None:
            one_result["reference_image_path"] = str(prepared_media.image_path)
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
    retry_clients: list[QwenOmniClient] | None = None,
    workers: int,
    expert_evidence_mode: str = "none",
) -> None:
    mllm_records = ready_records(records)
    if not clients or not mllm_records:
        return

    max_workers = max(1, min(workers, len(mllm_records)))
    retry_clients = retry_clients or []

    def evaluate_one(index: int, record: dict) -> tuple[dict, dict]:
        client = clients[index % len(clients)]
        judge_sample = record["sample"]
        if expert_evidence_mode == "observations":
            evidence = build_expert_observation_bundle(record["result"].get("expert"))
            if evidence:
                judge_sample = dict(judge_sample)
                judge_sample["expert_evidence"] = evidence
        mllm_result = run_qwen3_omni(client, judge_sample, record["media"])
        if retry_clients and mllm_needs_retry(mllm_result):
            retry_client = retry_clients[index % len(retry_clients)]
            retry_result = run_qwen3_omni(retry_client, judge_sample, record["media"])
            if not mllm_needs_retry(retry_result):
                retry_result["retry_history"] = [
                    {
                        "reason": "initial_mllm_unparsed_or_error",
                        "previous_status": mllm_result.get("status"),
                        "previous_unparsed_questions": count_mllm_unparsed_questions(mllm_result),
                        "previous_endpoint": mllm_result.get("endpoint"),
                    }
                ]
                retry_result["retry_applied"] = True
                return record, retry_result
            mllm_result["retry_history"] = [
                {
                    "reason": "initial_mllm_unparsed_or_error",
                    "retry_status": retry_result.get("status"),
                    "retry_unparsed_questions": count_mllm_unparsed_questions(retry_result),
                    "retry_endpoint": retry_result.get("endpoint"),
                }
            ]
            mllm_result["retry_applied"] = False
        return record, mllm_result

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(evaluate_one, index, record): record
            for index, record in enumerate(mllm_records)
        }
        for future in as_completed(futures):
            record, mllm_result = future.result()
            record["result"]["mllm"] = mllm_result
            print(f"[MLLM] {record['sample_key']} status={mllm_result.get('status')}")


def mllm_needs_retry(result: dict) -> bool:
    if result.get("status") != "ok":
        return True
    questions = result.get("questions")
    if not isinstance(questions, list) or not questions:
        return True
    return any(
        not isinstance(item, dict)
        or item.get("status") != "ok"
        or item.get("choice") not in {"A", "B", "C"}
        or item.get("score") is None
        for item in questions
    )


def count_mllm_unparsed_questions(result: dict) -> int:
    questions = result.get("questions")
    if not isinstance(questions, list):
        return 0
    return sum(
        1
        for item in questions
        if not isinstance(item, dict)
        or item.get("status") != "ok"
        or item.get("choice") not in {"A", "B", "C"}
        or item.get("score") is None
    )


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
    mllm_retry_clients = build_mllm_retry_clients(args, mllm_clients)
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
    run_start_perf = time.perf_counter()

    ensure_dir(result_dir)
    if needs_audio_dir:
        ensure_dir(tmp_audio_dir)
    expert_runtime = build_expert_runtime(args, result_dir, tmp_audio_dir if needs_audio_dir else None)
    save_json(
        {
            "video_model_name": args.video_model_name,
            "prompt_root": str(args.prompt_root),
            "video_base_dir": str(video_base_dir),
            "image_root": str(args.image_root),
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
                    "audio_as_image_url": args.mllm_audio_as_image_url,
                    "chat_template_kwargs": parse_mllm_chat_template_kwargs(args.mllm_chat_template_kwargs),
                    "retry_unparsed": bool(mllm_retry_clients),
                    "retry_max_tokens": args.mllm_retry_max_tokens if mllm_retry_clients else None,
                    "retry_chat_template_kwargs": (
                        parse_mllm_chat_template_kwargs(args.mllm_retry_chat_template_kwargs)
                        if mllm_retry_clients
                        else None
                    ),
                    "retry_policy": (
                        "Retry only samples with request errors or missing/unparsed question choices."
                        if mllm_retry_clients
                        else None
                    ),
                    "api_key_env": "MLLM_API_KEY or QWEN_API_KEY",
                    "question_batching": "All judge questions for one sample are sent in one request.",
                    "reference_images": "For VT/AVT samples, if image_path exists under image_root, it is attached before the generated video.",
                    "expert_evidence_mode": args.mllm_expert_evidence_mode,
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
        if mllm_retry_clients:
            print(
                "[Config] mllm_retry_unparsed=enabled "
                f"retry_max_tokens={args.mllm_retry_max_tokens}"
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
            image_root=args.image_root,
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
                retry_clients=mllm_retry_clients,
                workers=mllm_workers,
                expert_evidence_mode=args.mllm_expert_evidence_mode,
            )

        all_results.extend(save_records(records, result_dir, args.save_per_sample))

    save_json(all_results, result_dir / "all_results.json")
    summary = summarize_results(all_results, selected_specs)
    run_finished_local = datetime.now().astimezone()
    run_finished_utc = run_finished_local.astimezone(timezone.utc)
    summary["run_timing"] = {
        "run_started_at_local": run_started_local.isoformat(),
        "run_started_at_utc": run_started_utc.isoformat(),
        "run_finished_at_local": run_finished_local.isoformat(),
        "run_finished_at_utc": run_finished_utc.isoformat(),
        "elapsed_seconds": time.perf_counter() - run_start_perf,
    }
    save_json(summary, result_dir / "summary.json")

    print(f"[Finished] results saved to: {result_dir}")


if __name__ == "__main__":
    main()
