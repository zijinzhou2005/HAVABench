from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any

from eval_lib.experts.av2_active_speaker_proxy import extract_expected_turns
from eval_lib.video_io import PreparedMedia


DEFAULT_TIMEOUT_SEC = 300
DEFAULT_SCORE_FIELDS = (
    "av2_voice_binding_external_100",
    "voice_binding_score_100",
    "speaker_binding_score_100",
    "active_speaker_binding_score_100",
    "score_100",
    "score",
    "confidence",
    "binding_confidence",
)


def finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in {float("inf"), float("-inf")}:
        return None
    return number


def nested_get(payload: dict[str, Any], key: str) -> Any:
    current: Any = payload
    for part in key.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def parse_json_from_stdout(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def normalize_score(raw_score: Any) -> tuple[float | None, dict[str, Any]]:
    score = finite_float(raw_score)
    if score is None:
        return None, {"raw_score": raw_score, "normalization": "not_numeric"}
    normalization = "0_100_direct"
    normalized = score
    if 0.0 <= score <= 1.0:
        normalized = score * 100.0
        normalization = "0_1_to_0_100"
    clipped = max(0.0, min(100.0, normalized))
    return round(clipped, 4), {
        "raw_score": score,
        "normalization": normalization,
        "clipped": clipped != normalized,
    }


def resolve_score(payload: dict[str, Any], score_field: str | None) -> tuple[float | None, str | None, dict[str, Any]]:
    candidates = [score_field] if score_field else []
    candidates.extend(field for field in DEFAULT_SCORE_FIELDS if field not in candidates)
    for field in candidates:
        if not field:
            continue
        value = nested_get(payload, field)
        if value is None:
            continue
        score, meta = normalize_score(value)
        if score is not None:
            return score, field, meta
    return None, None, {"available_top_level_keys": sorted(payload.keys())}


def write_sample_json(sample: dict[str, Any], runtime: dict[str, Any]) -> Path:
    result_dir = Path(runtime.get("result_dir") or ".")
    out_dir = result_dir / "_expert_inputs" / "av2_voice_binding_external"
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_id = str(sample.get("sample_id") or f"id_{sample.get('id', 'unknown')}")
    enriched = dict(sample)
    enriched["expected_turns"] = extract_expected_turns(sample)
    path = out_dir / f"{sample_id}.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(enriched, handle, ensure_ascii=False, indent=2)
    return path


def resolve_model_dir(config: dict[str, Any], runtime: dict[str, Any]) -> Path:
    raw = config.get("model_dir")
    if raw:
        return Path(str(raw))
    return Path(runtime["expert_asset_dir"]) / "av2_voice_binding"


def build_command(template: str, values: dict[str, str]) -> list[str]:
    argv = []
    for token in shlex.split(template):
        for key, value in values.items():
            token = token.replace("{" + key + "}", value)
        argv.append(token)
    return argv


def command_available(argv: list[str]) -> tuple[bool, str]:
    if not argv:
        return False, "empty command"
    executable = argv[0]
    if "/" in executable:
        path = Path(executable)
        if not path.exists():
            return False, f"missing executable path: {executable}"
        if path.is_dir():
            return False, f"executable is a directory: {executable}"
        return True, ""
    if shutil.which(executable) is None:
        return False, f"executable not found on PATH: {executable}"
    return True, ""


def truncate(text: str, limit: int = 4000) -> str:
    if not isinstance(text, str):
        text = text.decode("utf-8", errors="replace") if isinstance(text, bytes) else str(text)
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...<truncated {len(text) - limit} chars>"


def evaluate(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    if media.video_path is None or media.audio_path is None:
        raise RuntimeError("AV2 external voice-binding expert requires both video and extracted audio input.")

    config = runtime.get("av2_voice_binding_external") if isinstance(runtime.get("av2_voice_binding_external"), dict) else {}
    enabled = bool(config.get("enabled", True))
    if not enabled:
        return {
            "status": "skipped_disabled",
            "input_modality": "audio_video",
            "scope_note": "AV2 external voice-binding expert is disabled by runtime config.",
        }

    command_template = str(config.get("command") or "").strip()
    if not command_template:
        return {
            "status": "skipped_not_configured",
            "input_modality": "audio_video",
            "scope_note": (
                "AV2 external voice-binding expert is registered but no external command is configured. "
                "Set --av2-voice-binding-external-command or AV2_VOICE_BINDING_EXTERNAL_COMMAND to connect "
                "a local diarization + speaker embedding + visible-track binding scorer."
            ),
            "paper_report": {
                "av2_voice_binding_external_status": "skipped_not_configured",
                "av2_voice_binding_external_recommended_use": "provide_local_voice_binding_command_and_model_asset",
            },
        }

    model_dir = resolve_model_dir(config, runtime)
    require_model_dir = bool(config.get("require_model_dir", True))
    if require_model_dir and not model_dir.exists():
        return {
            "status": "skipped_missing_model",
            "input_modality": "audio_video",
            "scope_note": (
                "AV2 external voice-binding command is configured, but the required model directory is missing. "
                "Provide a local speaker/face/active-speaker binding asset or set --av2-voice-binding-external-model-dir."
            ),
            "config": {
                "model_dir": str(model_dir),
                "require_model_dir": require_model_dir,
            },
            "paper_report": {
                "av2_voice_binding_external_status": "skipped_missing_model",
                "av2_voice_binding_external_recommended_use": "provide_local_voice_binding_model_asset",
            },
        }

    sample_json = write_sample_json(sample, runtime)
    values = {
        "video": str(media.video_path),
        "audio": str(media.audio_path),
        "sample_json": str(sample_json),
        "model_dir": str(model_dir),
        "sample_id": str(sample.get("sample_id") or ""),
        "metric": str(sample.get("metric") or ""),
        "prompt_family": str(sample.get("prompt_family") or ""),
        "prompt_variant": str(sample.get("prompt_variant") or ""),
        "id": str(sample.get("id") or ""),
    }
    try:
        argv = build_command(command_template, values)
    except ValueError as exc:
        return {
            "status": "error",
            "reason": f"invalid_command_template: {exc}",
            "input_modality": "audio_video",
            "config": {"command_template": command_template},
        }

    available, reason = command_available(argv)
    if not available:
        return {
            "status": "skipped_missing_command",
            "reason": reason,
            "input_modality": "audio_video",
            "config": {"command_template": command_template, "resolved_argv": argv},
            "paper_report": {
                "av2_voice_binding_external_status": "skipped_missing_command",
                "av2_voice_binding_external_recommended_use": "provide_local_voice_binding_command",
            },
        }

    env = os.environ.copy()
    env.update(
        {
            "HAVABENCH_VIDEO": str(media.video_path),
            "HAVABENCH_AUDIO": str(media.audio_path),
            "HAVABENCH_SAMPLE_JSON": str(sample_json),
            "HAVABENCH_AV2_VOICE_BINDING_MODEL_DIR": str(model_dir),
            "HAVABENCH_SAMPLE_ID": str(sample.get("sample_id") or ""),
        }
    )
    timeout_sec = int(config.get("timeout_sec") or DEFAULT_TIMEOUT_SEC)
    cwd_raw = config.get("cwd")
    cwd = str(cwd_raw) if cwd_raw else None
    try:
        proc = subprocess.run(
            argv,
            text=True,
            capture_output=True,
            check=False,
            timeout=timeout_sec,
            cwd=cwd,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "status": "error_timeout",
            "reason": f"external_command_timeout_after_{timeout_sec}s",
            "input_modality": "audio_video",
            "config": {
                "command_template": command_template,
                "resolved_argv": argv,
                "model_dir": str(model_dir),
                "timeout_sec": timeout_sec,
                "cwd": cwd,
            },
            "raw": {
                "stdout": truncate(exc.stdout or ""),
                "stderr": truncate(exc.stderr or ""),
            },
        }

    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    if proc.returncode != 0:
        return {
            "status": "error",
            "reason": f"external_command_failed:{proc.returncode}",
            "input_modality": "audio_video",
            "config": {
                "command_template": command_template,
                "resolved_argv": argv,
                "model_dir": str(model_dir),
                "timeout_sec": timeout_sec,
                "cwd": cwd,
            },
            "raw": {
                "stdout": truncate(stdout),
                "stderr": truncate(stderr),
            },
        }

    payload = parse_json_from_stdout(stdout)
    if payload is None:
        return {
            "status": "error_unparsed_output",
            "reason": "external command did not emit a JSON object on stdout",
            "input_modality": "audio_video",
            "raw": {
                "stdout": truncate(stdout),
                "stderr": truncate(stderr),
            },
        }

    score_field = str(config.get("score_field") or "").strip() or None
    score, matched_field, score_meta = resolve_score(payload, score_field)
    if score is None:
        return {
            "status": "error_unparsed_score",
            "reason": "external JSON did not contain a numeric 0-100 or 0-1 score field",
            "input_modality": "audio_video",
            "raw": {
                "payload": payload,
                "score_resolution": score_meta,
                "stderr": truncate(stderr),
            },
        }

    return {
        "status": "ok",
        "input_modality": "audio_video",
        "scope_note": (
            "External AV2 voice-binding expert hook. The score comes from a configured local command, expected to "
            "bind diarized/speaker-embedded voices to visible person tracks and active-speaker evidence. This route "
            "is reportable only after the chosen external model and threshold calibration are documented."
        ),
        "model": {
            "type": "external_voice_binding_command",
            "command_executable": argv[0],
            "model_dir": str(model_dir),
        },
        "config": {
            "command_template": command_template,
            "score_field": score_field or "auto",
            "matched_score_field": matched_field,
            "timeout_sec": timeout_sec,
            "cwd": cwd,
            "require_model_dir": require_model_dir,
        },
        "raw": {
            "payload": payload,
            "score_resolution": score_meta,
            "stderr": truncate(stderr),
        },
        "normalized_100": {
            "av2_voice_binding_external_100": score,
        },
        "diagnostics": {
            "sample_json": str(sample_json),
            "prompt_family": sample.get("prompt_family"),
            "expected_turn_count": len(extract_expected_turns(sample)),
        },
        "calibration": {
            "metric_role": "candidate_final_voice_person_binding_after_model_calibration",
            "recommended_use": "use_after_threshold_calibration_against_manual_or_gemini_labels",
            "known_limitations": [
                "depends_on_external_model_definition",
                "score_thresholds_must_be_calibrated_per_prompt_family",
                "multi_face_tracking_and_offscreen_speaker_cases_need_separate_validation",
            ],
        },
        "paper_report": {
            "av2_voice_binding_external_100": score,
            "av2_voice_binding_external_status": "ok",
            "av2_voice_binding_external_score_field": matched_field,
            "av2_voice_binding_external_recommended_use": "candidate_final_after_calibration",
        },
    }
