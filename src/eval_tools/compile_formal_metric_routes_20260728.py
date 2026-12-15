#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from eval_lib.metric_route_executor import execute_metric_route  # noqa: E402


MODELS = ("ltx23", "magi", "nava", "ovi")
MODEL_LABELS = {
    "ltx23": "LTX-2.3",
    "magi": "MagiHuman",
    "nava": "NAVA",
    "ovi": "Ovi",
}
PROMPT_FIELDS = {
    "ltx23": "prompt_ltx",
    "magi": "prompt_magi",
    "nava": "prompt_ovi",
    "ovi": "prompt_ovi",
}
DIRECT_VISUAL_METRICS = {
    "AVT5_UI_Screen_Layout_Reconstruction",
    "V1_Visual_Temporal_Consistency",
    "V2_Structural_Integrity_Artifacts",
    "V3_Motion_Continuity",
    "VT1_Subject_Scene_Grounding",
    "VT2_Scene_Motion_Ability_TI2V",
    "VT4_Camera_Control",
}
DEFERRED_VISUAL_METRICS = {
    "AV3_Action_Sync",
    "AVT1_In_Video_Text_Consistency",
    "AVT2_Format_Fidelity",
    "AVT3_Fictional_Rare_Scene_Coherence",
    "AVT4_Dense_Prompt_Compliance",
}
LABEL_SCORE = {"A": 100.0, "B": 50.0, "C": 0.0}
LABEL_ORDER = {"A": 2, "B": 1, "C": 0}
STATUS_ORDER = {"complete": 2, "partial": 1, "failed": 0}

FORMAL_ROOT = (
    ROOT
    / "outputs/final_open_eval_current_media_20260725"
    / "20260725_195544_formal"
)
DELTA_ROOT = (
    ROOT
    / "outputs/final_open_eval_delta_20260726"
    / "20260726_final_delta"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_prompt_packages() -> tuple[
    dict[str, dict[str, Any]],
    dict[tuple[str, str], dict[str, Any]],
]:
    packages: dict[str, dict[str, Any]] = {}
    samples: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted((ROOT / "data/prompts").rglob("*.json")):
        payload = read_json(path)
        if not isinstance(payload, dict) or not isinstance(payload.get("samples"), list):
            continue
        metric = str(payload.get("metric_id") or path.stem)
        packages[metric] = payload
        for sample in payload["samples"]:
            samples[(metric, str(sample["sample_id"]))] = sample
    if len(packages) != 20 or sum(len(x["samples"]) for x in packages.values()) != 1328:
        raise ValueError("Expected 20 prompt packages containing 1,328 samples.")
    return packages, samples


def result_rows(path: Path) -> list[dict[str, Any]]:
    payload = read_json(path)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("records"), list):
        return payload["records"]
    raise ValueError(f"Unsupported result payload: {path}")


def load_sharded_results(directory: Path) -> list[dict[str, Any]]:
    path = directory / "all_results.json"
    if path.exists():
        return result_rows(path)
    rows: list[dict[str, Any]] = []
    for shard in sorted(directory.glob("shard_*/results.json")):
        rows.extend(result_rows(shard))
    if not rows:
        raise FileNotFoundError(f"No result rows under {directory}")
    return rows


def key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(row["video_model"]),
        str(row["metric"]),
        str(row["sample_id"]),
    )


def index_unique(
    rows: Iterable[dict[str, Any]],
    *,
    name: str,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    result: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        row_key = key(row)
        if row_key in result:
            raise ValueError(f"Duplicate {name} result: {row_key}")
        result[row_key] = row
    return result


def model_from_path_or_row(path: Path, row: dict[str, Any]) -> str:
    model = str(row.get("video_model") or "").strip()
    if model in MODELS:
        return model
    video_path = str(row.get("video_path") or row.get("expected_video_path") or "")
    for candidate in MODELS:
        if f"/{candidate}/" in video_path or f"data/videos/{candidate}/" in video_path:
            return candidate
    parts = set(path.parts)
    for candidate in MODELS:
        if candidate in parts:
            return candidate
    raise ValueError(f"Cannot determine video model for {path}")


def collect_old_per_sample(
    patterns: Iterable[tuple[Path, str]],
) -> dict[tuple[str, str, str], dict[str, Any]]:
    result: dict[tuple[str, str, str], dict[str, Any]] = {}
    for root, pattern in patterns:
        for path in sorted(root.glob(pattern)):
            row = read_json(path)
            if not isinstance(row, dict) or not row.get("metric") or not row.get("sample_id"):
                continue
            row = dict(row)
            row["video_model"] = model_from_path_or_row(path, row)
            result[key(row)] = row
    return result


def collect_old_all_results(
    roots: Iterable[Path],
) -> dict[tuple[str, str, str], dict[str, Any]]:
    result: dict[tuple[str, str, str], dict[str, Any]] = {}
    for root in roots:
        for path in sorted(root.rglob("all_results.json")):
            if "/expert/" not in str(path):
                continue
            payload = read_json(path)
            if not isinstance(payload, list):
                continue
            for source_row in payload:
                if not isinstance(source_row, dict) or not source_row.get("metric"):
                    continue
                row = dict(source_row)
                row["video_model"] = model_from_path_or_row(path, row)
                result[key(row)] = row
    return result


def collect_new_specialists(
    run_root: Path,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    roots = (
        run_root / "av1_av2_specialists",
        run_root / "av3_specialists",
    )
    return collect_old_all_results(roots)


def qwen_choices(row: dict[str, Any]) -> dict[str, str]:
    choices = {}
    for item in row.get("mllm", {}).get("questions", []):
        choice = str(item.get("choice") or "").strip().upper()
        if choice in LABEL_ORDER:
            choices[str(item["id"])] = choice
    return choices


def status_from_choice(choice: str) -> str:
    return {"A": "complete", "B": "partial", "C": "failed"}[choice]


def worst_choice(*choices: str) -> str:
    return min(choices, key=LABEL_ORDER.get)


def normalized_status(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_")
    aliases = {
        "a": "complete",
        "b": "partial",
        "c": "failed",
        "clear": "complete",
        "exact": "complete",
        "good": "complete",
        "mostly_complete": "complete",
        "present": "complete",
        "stable": "complete",
        "consistent": "complete",
        "ok": "complete",
        "weak": "partial",
        "uncertain": "partial",
        "brief": "partial",
        "wrong": "failed",
        "missing": "failed",
        "absent": "failed",
        "unreadable": "failed",
        "inaudible": "failed",
        "unjudgeable": "failed",
        "deferred": "partial",
    }
    return aliases.get(text, text if text in STATUS_ORDER else "partial")


def worst_status(*values: Any) -> str:
    statuses = [normalized_status(value) for value in values]
    return min(statuses, key=STATUS_ORDER.get)


def text_score(row: dict[str, Any]) -> float | None:
    metrics = row.get("text_metrics") or {}
    for field in (
        "asr_text_match_score_100",
        "combined_score_100",
        "character_match_score_100",
        "word_match_score_100",
    ):
        value = metrics.get(field)
        if value is not None:
            return float(value)
    return None


def old_whisper_evidence(
    row: dict[str, Any] | None,
    metric: str,
) -> tuple[float | None, str | None, str]:
    if not row:
        return None, None, ""
    results = row.get("expert", {}).get("results", {})
    expert_name = (
        "at1_whisper_asr_exact_recall"
        if metric == "AT1_Text_Recall"
        else "at2_whisper_asr_intelligibility"
    )
    payload = results.get(expert_name) or {}
    normalized = payload.get("normalized_100") or {}
    score = normalized.get("asr_text_match_score_100")
    return (
        float(score) if score is not None else None,
        payload.get("whisper_language"),
        str(payload.get("transcript") or ""),
    )


def expert_result(
    row: dict[str, Any] | None,
    expert_name: str,
) -> dict[str, Any]:
    if not row:
        return {}
    payload = row.get("expert", {}).get("results", {}).get(expert_name)
    return payload if isinstance(payload, dict) else {}


def evidence_source(kind: str, **payload: Any) -> dict[str, Any]:
    return {"type": kind, **payload}


def execute(
    *,
    metric: str,
    sample_id: str,
    evidence: dict[str, Any],
    sources: list[dict[str, Any]],
    media_gate: dict[str, Any] | None,
) -> dict[str, Any]:
    return execute_metric_route(
        metric=metric,
        sample_id=sample_id,
        evidence=evidence,
        media_gate=media_gate,
        evidence_sources=sources,
    )


def route_a1(
    row_key: tuple[str, str, str],
    broad: dict[tuple[str, str, str], dict[str, Any]],
    experts: dict[tuple[str, str, str], dict[str, Any]],
    asr: dict[tuple[str, str, str], dict[str, Any]],
) -> dict[str, Any]:
    base = broad[row_key]
    answers = qwen_choices(base)
    if set(answers) != {"Q1", "Q2", "Q3", "Q4"}:
        raise ValueError(f"Incomplete A1 Qwen evidence: {row_key}")
    speech_presence = status_from_choice(answers["Q1"])
    if asr[row_key].get("transcript"):
        speech_presence = worst_status(speech_presence, "complete")
    quality = expert_result(experts.get(row_key), "a1_speech_quality_dnsmos")
    normalized = quality.get("normalized_100") or {}
    naturalness = normalized.get("nisqa_tts_naturalness_100")
    artifact = normalized.get("nisqa_artifact_freeness_100")
    prosody = status_from_choice(answers["Q3"])
    artifact_status = status_from_choice(answers["Q4"])
    if naturalness is not None and float(naturalness) < 60:
        prosody = worst_status(prosody, "partial")
    if naturalness is not None and float(naturalness) < 35:
        prosody = "failed"
    if artifact is not None and float(artifact) < 60:
        artifact_status = worst_status(artifact_status, "partial")
    if artifact is not None and float(artifact) < 35:
        artifact_status = "failed"
    return execute(
        metric=row_key[1],
        sample_id=row_key[2],
        evidence={
            "speech_presence": speech_presence,
            "intelligibility": status_from_choice(
                worst_choice(answers["Q1"], answers["Q2"])
            ),
            "prosody_pacing": prosody,
            "voice_continuity": status_from_choice(
                worst_choice(answers["Q2"], answers["Q3"])
            ),
            "artifact_control": artifact_status,
        },
        media_gate=asr[row_key].get("media_gate"),
        sources=[
            evidence_source("qwen3_omni_audio_perception", choices=answers),
            evidence_source(
                "qwen3_asr",
                transcript=asr[row_key].get("transcript"),
                detected_language=asr[row_key].get("detected_language"),
            ),
            evidence_source(
                "dnsmos_nisqa",
                naturalness_100=naturalness,
                artifact_100=artifact,
            ),
        ],
    )


def route_a2(
    row_key: tuple[str, str, str],
    specialized: dict[tuple[str, str, str], dict[str, Any]],
    experts: dict[tuple[str, str, str], dict[str, Any]],
    asr: dict[tuple[str, str, str], dict[str, Any]],
) -> dict[str, Any]:
    qwen = specialized[row_key]
    clap = expert_result(experts.get(row_key), "a2_timbre_semantic_clap")
    acoustic = expert_result(experts.get(row_key), "a2_timbre_acoustic_proxy")
    return execute(
        metric=row_key[1],
        sample_id=row_key[2],
        evidence={
            "target_presence": qwen["presence_status"],
            "source_identity": qwen["identity_status"],
            "stability": qwen["stability_status"],
            "realism": qwen["realism_status"],
            "non_target_leakage": qwen["leakage_status"],
        },
        media_gate=asr[row_key].get("media_gate"),
        sources=[
            evidence_source(
                "qwen3_omni_family_specific_audio",
                statuses={
                    name: qwen.get(name)
                    for name in (
                        "presence_status",
                        "identity_status",
                        "stability_status",
                        "realism_status",
                        "leakage_status",
                    )
                },
            ),
            evidence_source(
                "clap_audio_identity_auxiliary",
                normalized_100=clap.get("normalized_100"),
                diagnostics=clap.get("diagnostics"),
            ),
            evidence_source(
                "acoustic_timbre_auxiliary",
                normalized_100=acoustic.get("normalized_100"),
                flags=acoustic.get("flags"),
            ),
        ],
    )


def route_at1_at2(
    row_key: tuple[str, str, str],
    broad: dict[tuple[str, str, str], dict[str, Any]],
    experts: dict[tuple[str, str, str], dict[str, Any]],
    asr: dict[tuple[str, str, str], dict[str, Any]],
) -> dict[str, Any]:
    metric = row_key[1]
    qwen_asr = asr[row_key]
    whisper_score, whisper_language, whisper_text = old_whisper_evidence(
        experts.get(row_key), metric
    )
    scores = [text_score(qwen_asr), whisper_score]
    languages = [qwen_asr.get("detected_language"), whisper_language]
    evidence: dict[str, Any] = {
        "asr_match_scores": scores,
        "expected_language": str(qwen_asr.get("expected_language") or ""),
        "detected_languages": languages,
        "speech_present": bool(
            str(qwen_asr.get("transcript") or "").strip() or whisper_text.strip()
        ),
    }
    if metric == "AT2_Language_Intelligibility":
        answers = qwen_choices(broad[row_key])
        required = {"Q2", "Q3", "Q5"}
        if not required.issubset(answers):
            raise ValueError(f"Incomplete AT2 Qwen evidence: {row_key}")
        quality = worst_choice(*(answers[item] for item in sorted(required)))
        evidence["blind_speech_quality"] = quality
    return execute(
        metric=metric,
        sample_id=row_key[2],
        evidence=evidence,
        media_gate=qwen_asr.get("media_gate"),
        sources=[
            evidence_source(
                "qwen3_asr",
                score_100=text_score(qwen_asr),
                transcript=qwen_asr.get("transcript"),
                language=qwen_asr.get("detected_language"),
            ),
            evidence_source(
                "whisper_asr",
                score_100=whisper_score,
                transcript=whisper_text,
                language=whisper_language,
            ),
        ],
    )


def route_av1(
    row_key: tuple[str, str, str],
    specialists: dict[tuple[str, str, str], dict[str, Any]],
    asr: dict[tuple[str, str, str], dict[str, Any]],
) -> dict[str, Any]:
    payload = expert_result(specialists.get(row_key), "av1_lipsync_external")
    raw = payload.get("raw", {}).get("payload", {}).get("raw", {})
    selected = raw.get("selected_track")
    tracks: list[dict[str, Any]] = []
    if isinstance(selected, dict):
        offset = abs(float(selected.get("offset_seconds") or 0.0))
        evidence_frames = int(selected.get("evidence_frames") or 0)
        if evidence_frames < 20:
            status = "failed"
        elif offset <= 0.08:
            status = "complete"
        elif offset <= 0.16:
            status = "partial"
        else:
            status = "failed"
        tracks.append(
            {
                "speaker_id": "primary_visible_speaker",
                "required": True,
                "status": status,
                "expert_score": selected.get("zero_offset_confidence"),
                "evidence": {
                    "offset_seconds": selected.get("offset_seconds"),
                    "evidence_frames": evidence_frames,
                    "zero_offset_confidence": selected.get(
                        "zero_offset_confidence"
                    ),
                },
            }
        )
    else:
        tracks.append(
            {
                "speaker_id": "primary_visible_speaker",
                "required": True,
                "status": "failed",
                "evidence": {"reason": "no_eligible_visible_face_track"},
            }
        )
    return execute(
        metric=row_key[1],
        sample_id=row_key[2],
        evidence={
            "speaker_tracks": tracks,
            "speech_present": bool(str(asr[row_key].get("transcript") or "").strip()),
        },
        media_gate=asr[row_key].get("media_gate"),
        sources=[evidence_source("syncnet_v2_face_track", raw=raw)],
    )


def status_from_score(score: float, high: float = 85.0, low: float = 50.0) -> str:
    if score >= high:
        return "complete"
    if score >= low:
        return "partial"
    return "failed"


def route_av2(
    row_key: tuple[str, str, str],
    specialized: dict[tuple[str, str, str], dict[str, Any]],
    specialists: dict[tuple[str, str, str], dict[str, Any]],
    asr: dict[tuple[str, str, str], dict[str, Any]],
) -> dict[str, Any]:
    old = specialized[row_key]
    payload = expert_result(specialists.get(row_key), "av2_active_speaker_external")
    outer = payload.get("raw", {}).get("payload", {})
    raw = outer.get("raw", {})
    turns = raw.get("turn_evidence") if isinstance(raw, dict) else None
    turns = turns if isinstance(turns, list) else []
    required_speakers = []
    turn_statuses = []
    for index, turn in enumerate(turns):
        score = float(turn.get("score_100") or 0.0)
        track_visible = str(turn.get("status") or "") == "ok"
        required_speakers.append(
            {
                "speaker_id": str(turn.get("speaker_label") or index + 1),
                "present": track_visible,
                "has_required_turn": track_visible and score >= 50.0,
                "evidence": turn,
            }
        )
        turn_statuses.append(status_from_score(score))
    active = (
        "failed"
        if not turn_statuses or "failed" in turn_statuses
        else "partial"
        if "partial" in turn_statuses
        else "complete"
    )
    component_turn_score = (outer.get("components") or {}).get(
        "speech_turn_count_score_100"
    )
    turn_order = normalized_status(old["turn_order_status"])
    if component_turn_score is not None:
        turn_order = worst_status(
            turn_order, status_from_score(float(component_turn_score))
        )
    return execute(
        metric=row_key[1],
        sample_id=row_key[2],
        evidence={
            "required_speakers": required_speakers,
            "active_speaker_localization": active,
            "voice_person_binding": old["voice_binding_status"],
            "turn_order_boundaries": turn_order,
            "silent_listener_control": old["silent_listener_status"],
            "offscreen_visible_policy": old["offscreen_policy_status"],
        },
        media_gate=asr[row_key].get("media_gate"),
        sources=[
            evidence_source("light_asd", payload=outer),
            evidence_source(
                "qwen3_omni_turn_binding",
                statuses={
                    "voice_binding": old["voice_binding_status"],
                    "turn_order": old["turn_order_status"],
                    "silent_listener": old["silent_listener_status"],
                    "offscreen_policy": old["offscreen_policy_status"],
                },
            ),
            evidence_source(
                "qwen3_asr",
                transcript=asr[row_key].get("transcript"),
                language=asr[row_key].get("detected_language"),
            ),
        ],
    )


def route_av3(
    row_key: tuple[str, str, str],
    visual: dict[tuple[str, str, str], dict[str, Any]],
    specialists: dict[tuple[str, str, str], dict[str, Any]],
) -> dict[str, Any]:
    visual_row = visual[row_key]
    expert_row = specialists[row_key]
    proxy = expert_result(expert_row, "av3_action_sync_proxy")
    clap = expert_result(expert_row, "av3_event_semantic_clap")
    proxy_raw = proxy.get("raw") or {}
    audio_raw = proxy_raw.get("audio") or {}
    peak = proxy_raw.get("peak_match") or {}
    clap_norm = clap.get("normalized_100") or {}
    clap_diag = clap.get("diagnostics") or {}
    semantic_score = float(clap_norm.get("av3_event_semantic_clap_100") or 0.0)
    rank = int(clap_diag.get("target_rank") or 999)
    activity = float(audio_raw.get("audio_activity_ratio") or 0.0)
    if activity < 0.02:
        audio_status = "failed"
    elif semantic_score >= 55.0 and rank <= 2:
        audio_status = "complete"
    elif semantic_score >= 30.0 and rank <= 4:
        audio_status = "partial"
    else:
        audio_status = "failed"
    source_binding = audio_status
    offset = peak.get("mean_abs_peak_offset_sec")
    if offset is None:
        onset = "failed"
    else:
        onset = status_from_score(
            100.0 if float(offset) <= 0.12 else 60.0 if float(offset) <= 0.30 else 0.0
        )
    ratio = float(peak.get("peak_match_ratio") or 0.0)
    rhythm = (
        "complete" if ratio >= 0.65 else "partial" if ratio >= 0.35 else "failed"
    )
    visual_evidence = visual_row["evidence"]
    return execute(
        metric=row_key[1],
        sample_id=row_key[2],
        evidence={
            "requested_visible_event": visual_evidence["requested_visible_event"],
            "requested_audio_event": audio_status,
            "source_binding": source_binding,
            "onset_alignment": onset,
            "rhythm_duration": rhythm,
            "order_reaction_logic": visual_evidence["order_reaction_logic"],
        },
        media_gate=visual_row.get("media_gate"),
        sources=[
            evidence_source(
                "qwen35_visual_event_trace",
                observations=visual_row.get("observations"),
            ),
            evidence_source(
                "av3_onset_motion_proxy",
                peak_match=peak,
                diagnostics=proxy.get("diagnostics"),
            ),
            evidence_source(
                "clap_audio_event",
                normalized_100=clap_norm,
                diagnostics=clap_diag,
            ),
        ],
    )


def asr_presence_status(row: dict[str, Any]) -> str:
    transcript = str(row.get("transcript") or "").strip()
    if not transcript:
        return "failed"
    if row.get("language_match") is False:
        return "partial"
    return "complete"


def route_avt(
    row_key: tuple[str, str, str],
    visual: dict[tuple[str, str, str], dict[str, Any]],
    probes: dict[tuple[str, str, str], dict[str, Any]],
    asr: dict[tuple[str, str, str], dict[str, Any]],
) -> dict[str, Any]:
    metric = row_key[1]
    visual_row = visual[row_key]
    visual_evidence = dict(visual_row["evidence"])
    old = probes[row_key]
    asr_row = asr[row_key]
    sources = [
        evidence_source(
            "qwen35_visual_evidence",
            observations=visual_row.get("observations"),
        ),
        evidence_source(
            "qwen3_asr",
            transcript=asr_row.get("transcript"),
            detected_language=asr_row.get("detected_language"),
            language_match=asr_row.get("language_match"),
        ),
        evidence_source("qwen3_omni_multimodal_probe", statuses={
            name: value
            for name, value in old.items()
            if name.endswith("_status")
        }),
    ]
    if metric == "AVT1_In_Video_Text_Consistency":
        old_text = str(old.get("text_status") or "")
        visual_ocr = normalized_status(visual_evidence["ocr_status"])
        ocr_status = (
            "exact"
            if visual_ocr == "complete" and old_text == "exact"
            else "wrong"
            if visual_ocr == "failed" or old_text in {"wrong", "absent", "unreadable"}
            else "partial"
        )
        evidence = {
            "ocr_status": ocr_status,
            "readability": visual_evidence["readability"],
            "temporal_stability": visual_evidence["temporal_stability"],
            "speech_text_consistency": asr_presence_status(asr_row),
        }
    elif metric == "AVT2_Format_Fidelity":
        evidence = {
            "format_identity": visual_evidence["format_identity"],
            "format_sequence": visual_evidence["format_sequence"],
            "visual_grammar": visual_evidence["visual_grammar"],
            "audio_script_style": old["audio_status"],
            "cross_modal_fit": old["cross_modal_status"],
            "required_text_status": worst_status(
                visual_evidence.get("required_text_status"),
                old.get("text_status"),
            ),
            "required_text_is_core": bool(
                visual_evidence.get("required_text_is_core")
            ),
        }
    elif metric == "AVT3_Fictional_Rare_Scene_Coherence":
        evidence = {
            "rare_setup": visual_evidence["rare_setup"],
            "base_grounding": visual_evidence["base_grounding"],
            "internal_logic": visual_evidence["internal_logic"],
            "audio_speech_fit": old["audio_status"],
            "temporal_stability": visual_evidence["temporal_stability"],
            "cross_modal_unity": old["unity_status"],
        }
    elif metric == "AVT4_Dense_Prompt_Compliance":
        checks = list(visual_evidence.get("checks") or [])
        checks.extend(
            [
                {
                    "id": "required_visible_text",
                    "requirement": "required exact visible text",
                    "essential": True,
                    "status": old["text_status"],
                    "evidence": old.get("text_candidate"),
                },
                {
                    "id": "speech_audio",
                    "requirement": "required speech and audio",
                    "essential": True,
                    "status": worst_status(
                        old["speech_audio_status"], asr_presence_status(asr_row)
                    ),
                    "evidence": asr_row.get("transcript"),
                },
                {
                    "id": "temporal_action",
                    "requirement": "required temporal action sequence",
                    "essential": True,
                    "status": old["temporal_action_status"],
                    "evidence": old.get("missing_temporal_action"),
                },
                {
                    "id": "cross_modal_coherence",
                    "requirement": "cross-modal coherence",
                    "essential": True,
                    "status": old["coherence_status"],
                    "evidence": old.get("coherence_issues"),
                },
            ]
        )
        evidence = {"checks": checks}
    else:
        raise KeyError(metric)
    return execute(
        metric=metric,
        sample_id=row_key[2],
        evidence=evidence,
        media_gate=visual_row.get("media_gate"),
        sources=sources,
    )


def route_vt3(
    row_key: tuple[str, str, str],
    broad: dict[tuple[str, str, str], dict[str, Any]],
    asr: dict[tuple[str, str, str], dict[str, Any]],
) -> dict[str, Any]:
    answers = qwen_choices(broad[row_key])
    if not answers:
        raise ValueError(f"No VT3 atomic answers: {row_key}")
    checks = [
        {
            "id": question_id,
            "requirement": "atomic prompt-following requirement",
            "essential": True,
            "status": status_from_choice(choice),
            "evidence": "Qwen3-Omni atomic visual-audio question",
        }
        for question_id, choice in sorted(answers.items())
    ]
    return execute(
        metric=row_key[1],
        sample_id=row_key[2],
        evidence={"checks": checks},
        media_gate=asr.get(row_key, {}).get("media_gate"),
        sources=[evidence_source("qwen3_omni_atomic_checklist", choices=answers)],
    )


def route_direct_visual(
    row_key: tuple[str, str, str],
    qwen35: dict[tuple[str, str, str], dict[str, Any]],
) -> dict[str, Any]:
    row = qwen35[row_key]
    media_gate = row.get("media_gate")
    evidence = dict(row.get("evidence") or {})
    evidence["media_readable"] = bool(
        isinstance(media_gate, dict) and media_gate.get("verified")
    )
    return execute(
        metric=row_key[1],
        sample_id=row_key[2],
        evidence=evidence,
        media_gate=media_gate,
        sources=[
            evidence_source(
                "qwen35_visual_evidence",
                observations=row.get("observations") or [],
            ),
            evidence_source(
                "metric_policy_inputs",
                inputs=evidence,
                media_gate_authority="technical_media_gate",
            ),
        ],
    )


def old_baseline_label(
    row_key: tuple[str, str, str],
    broad: dict[tuple[str, str, str], dict[str, Any]],
    specialized: dict[tuple[str, str, str], dict[str, Any]],
    probes: dict[tuple[str, str, str], dict[str, Any]],
) -> str | None:
    row = specialized.get(row_key) or probes.get(row_key) or broad.get(row_key)
    if not row:
        return None
    percentage = row.get("percentage")
    if percentage is None:
        choices = qwen_choices(row)
        if choices:
            percentage = mean(LABEL_SCORE[value] for value in choices.values())
    if percentage is None:
        return None
    value = float(percentage)
    return "A" if value >= 75.0 else "B" if value >= 25.0 else "C"


def build_anomalies(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    anomalies: list[dict[str, Any]] = []
    for row in rows:
        result = row["metric_route_result"]
        if result.get("status") != "ok" or result.get("label") not in LABEL_SCORE:
            anomalies.append(
                {
                    "priority": 1,
                    "anomaly_type": "missing_or_withheld_route",
                    "metric": row["metric"],
                    "video_model": row["video_model"],
                    "sample_id": row["sample_id"],
                    "route_label": result.get("label"),
                    "baseline_label": row.get("baseline_label"),
                    "detail": result.get("reason") or result.get("status"),
                }
            )
        elif (
            row.get("baseline_label") in LABEL_SCORE
            and abs(
                LABEL_ORDER[result["label"]]
                - LABEL_ORDER[str(row["baseline_label"])]
            )
            == 2
        ):
            anomalies.append(
                {
                    "priority": 2,
                    "anomaly_type": "baseline_route_A_C_conflict",
                    "metric": row["metric"],
                    "video_model": row["video_model"],
                    "sample_id": row["sample_id"],
                    "route_label": result["label"],
                    "baseline_label": row["baseline_label"],
                    "detail": result.get("decision_source"),
                }
            )
    by_cell: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cell[(row["metric"], row["video_model"])].append(row)
    for (metric, model), cell_rows in by_cell.items():
        labels = [
            row["metric_route_result"].get("label")
            for row in cell_rows
            if row["metric_route_result"].get("label") in LABEL_SCORE
        ]
        if labels:
            dominant, count = Counter(labels).most_common(1)[0]
            ratio = count / len(labels)
            if ratio >= 0.95:
                anomalies.append(
                    {
                        "priority": 3,
                        "anomaly_type": "cell_label_saturation",
                        "metric": metric,
                        "video_model": model,
                        "sample_id": "",
                        "route_label": dominant,
                        "baseline_label": "",
                        "detail": f"{count}/{len(labels)}={ratio:.3f}",
                    }
                )
    return sorted(
        anomalies,
        key=lambda row: (
            int(row["priority"]),
            str(row["metric"]),
            str(row["video_model"]),
            str(row["sample_id"]),
        ),
    )


def main() -> None:
    args = parse_args()
    run_root = args.run_root.resolve()
    output_dir = (args.output_dir or (run_root / "compiled")).resolve()
    packages, samples = load_prompt_packages()

    qwen35 = index_unique(
        load_sharded_results(run_root / "qwen35_formal"),
        name="Qwen3.5",
    )
    qwen_asr = index_unique(
        load_sharded_results(run_root / "qwen3_asr_formal"),
        name="Qwen3-ASR",
    )
    at3 = index_unique(
        load_sharded_results(run_root / "qwen35_at3_semantic"),
        name="AT3 semantic",
    )
    specialists = collect_new_specialists(run_root)
    broad = collect_old_per_sample(
        (
            (
                FORMAL_ROOT,
                "*/mllm_*/*/*/per_sample/*.json",
            ),
            (
                DELTA_ROOT,
                "qwen_at3/*/mllm_*/*/*/per_sample/*.json",
            ),
        )
    )
    specialized = collect_old_per_sample(
        (
            (
                FORMAL_ROOT,
                "qwen_specialized_candidates/*/per_sample/*.json",
            ),
            (
                DELTA_ROOT,
                "qwen_v3_specialized/*/per_sample/*.json",
            ),
        )
    )
    probes = collect_old_per_sample(
        tuple(
            (FORMAL_ROOT, f"{directory}/*/*.json")
            for directory in (
                "qwen_visible_text_probe",
                "qwen_format_probe",
                "qwen_rare_scene_probe",
                "qwen_dense_probe",
                "qwen_ui_probe",
            )
        )
    )
    old_experts = collect_old_all_results((FORMAL_ROOT, DELTA_ROOT))

    rows: list[dict[str, Any]] = []
    expected_keys: list[tuple[str, str, str]] = []
    for metric, package in packages.items():
        for sample in package["samples"]:
            for model in MODELS:
                expected_keys.append((model, metric, str(sample["sample_id"])))

    for row_key in expected_keys:
        model, metric, sample_id = row_key
        if metric in DIRECT_VISUAL_METRICS:
            result = route_direct_visual(row_key, qwen35)
        elif metric == "AT3_Contextual_Speech_Appropriateness":
            result = at3[row_key]["metric_route_result"]
        elif metric == "A1_Speech_Naturalness":
            result = route_a1(row_key, broad, old_experts, qwen_asr)
        elif metric == "A2_Timbre_Correctness":
            result = route_a2(row_key, specialized, old_experts, qwen_asr)
        elif metric in {"AT1_Text_Recall", "AT2_Language_Intelligibility"}:
            result = route_at1_at2(row_key, broad, old_experts, qwen_asr)
        elif metric == "AV1_Lip_Sync":
            result = route_av1(row_key, specialists, qwen_asr)
        elif metric == "AV2_Speaker_Attribution_Turn_Taking":
            result = route_av2(
                row_key, specialized, specialists, qwen_asr
            )
        elif metric == "AV3_Action_Sync":
            result = route_av3(row_key, qwen35, specialists)
        elif metric in DEFERRED_VISUAL_METRICS:
            result = route_avt(row_key, qwen35, probes, qwen_asr)
        elif metric == "VT3_Prompt_Following":
            result = route_vt3(row_key, broad, qwen_asr)
        else:
            raise KeyError(metric)
        rows.append(
            {
                "schema": "havabench_formal_metric_route_result_v1",
                "dimension": str(packages[metric]["dimension"]),
                "metric": metric,
                "sample_id": sample_id,
                "video_model": model,
                "prompt_family": samples[(metric, sample_id)].get(
                    "prompt_family"
                ),
                "baseline_label": old_baseline_label(
                    row_key, broad, specialized, probes
                ),
                "metric_route_result": result,
            }
        )

    if len(rows) != 5312:
        raise ValueError(f"Expected 5,312 route rows, found {len(rows)}.")
    unusable = [
        row
        for row in rows
        if row["metric_route_result"].get("status") != "ok"
        or row["metric_route_result"].get("label") not in LABEL_SCORE
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "unusable_route_results.json").write_text(
        json.dumps(unusable, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if unusable:
        raise ValueError(f"Formal route compilation has {len(unusable)} unusable rows.")

    with (output_dir / "per_sample_route_results.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    aggregate_rows: list[dict[str, Any]] = []
    matrix_rows: list[dict[str, Any]] = []
    for metric, package in packages.items():
        matrix = {
            "dimension": package["dimension"],
            "metric_id": metric,
            "metric_short": str(metric).split("_", 1)[0],
            "samples_per_model": len(package["samples"]),
        }
        for model in MODELS:
            selected = [
                row
                for row in rows
                if row["metric"] == metric and row["video_model"] == model
            ]
            labels = Counter(
                row["metric_route_result"]["label"] for row in selected
            )
            score = mean(
                LABEL_SCORE[row["metric_route_result"]["label"]]
                for row in selected
            )
            aggregate_rows.append(
                {
                    "dimension": package["dimension"],
                    "metric_id": metric,
                    "metric_short": str(metric).split("_", 1)[0],
                    "video_model": model,
                    "model_label": MODEL_LABELS[model],
                    "samples": len(selected),
                    "score_100": round(score, 6),
                    "label_A": labels["A"],
                    "label_B": labels["B"],
                    "label_C": labels["C"],
                }
            )
            matrix[f"{model}_score"] = round(score, 6)
        matrix_rows.append(matrix)
    write_csv(output_dir / "aggregate_metric_model.csv", aggregate_rows)
    write_csv(output_dir / "formal_results_20x4.csv", matrix_rows)

    anomalies = build_anomalies(rows)
    write_csv(
        output_dir / "anomaly_queue.csv",
        anomalies
        or [
            {
                "priority": "",
                "anomaly_type": "",
                "metric": "",
                "video_model": "",
                "sample_id": "",
                "route_label": "",
                "baseline_label": "",
                "detail": "",
            }
        ],
    )
    manifest = {
        "schema": "havabench_formal_metric_route_compilation_v1",
        "run_root": str(run_root.relative_to(ROOT)),
        "route_version": "v1-frozen-20260728",
        "metrics": 20,
        "models": list(MODELS),
        "prompt_cases": 1328,
        "evaluated_videos": len(rows),
        "usable_route_results": len(rows) - len(unusable),
        "unusable_route_results": len(unusable),
        "aggregation": "A=100, B=50, C=0; arithmetic mean within metric/model",
        "human_labels": "development_reference_only_not_used_in_formal_scoring",
        "anomaly_rows": len(anomalies),
        "required_human_review": (
            "Only unresolved missing/withheld routes or selected high-confidence "
            "A/C conflicts after technical audit."
        ),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
