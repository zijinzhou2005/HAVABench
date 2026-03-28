from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

from eval_lib.video_io import PreparedMedia, guess_mime_type, read_file_base64


CHOICE_RE = re.compile(r"(?im)^\s*([ABC])(?:[\.\)])?\b")


@dataclass(frozen=True)
class QwenOmniConfig:
    base_url: str
    model: str
    endpoint_path: str = "/judge"
    timeout_sec: int = 300
    api_key: str | None = None

    @property
    def endpoint_url(self) -> str:
        return f"{self.base_url.rstrip('/')}{self.endpoint_path}"


class QwenOmniClient:
    """Thin HTTP client for a user-hosted Qwen3-Omni judge endpoint.

    Expected request payload:
    {
      "model": "...",
      "sample": {...},
      "questions": [{"id": "Q1", "text": "..."}],
      "rules": {"audio_only": true/false},
      "audio": {...} or "video": {...}
    }

    Expected response payload:
    {
      "model": "...",
      "answers": [
        {"id": "Q1", "choice": "A", "reason": "...", "raw_text": "..."}
      ]
    }
    """

    def __init__(self, config: QwenOmniConfig):
        self.config = config

    def evaluate_sample(self, sample: dict, media: PreparedMedia) -> dict:
        payload = self._build_payload(sample, media)
        response = self._post_json(payload)
        return {
            "status": "ok",
            "backend": "qwen3_omni_http",
            "model": response.get("model") or self.config.model,
            "endpoint": self.config.endpoint_url,
            "questions": self._normalize_answers(response, sample["questions"]),
        }

    def _build_payload(self, sample: dict, media: PreparedMedia) -> dict:
        payload = {
            "model": self.config.model,
            "sample": {
                "id": sample["id"],
                "dimension": sample["dimension"],
                "metric": sample["metric"],
                "prompt": sample.get("prompt"),
                "video_name": sample.get("video_name"),
                "judge_input_modality": sample.get("judge_input_modality") or media.modality,
            },
            "questions": sample["questions"],
            "rules": {
                "audio_only": media.modality == "audio",
            },
        }
        if media.modality == "audio":
            if media.audio_path is None:
                raise RuntimeError("Audio-only sample is missing audio_path.")
            payload["audio"] = {
                "filename": media.audio_path.name,
                "mime_type": guess_mime_type(media.audio_path),
                "base64": read_file_base64(media.audio_path),
                "sample_rate": media.audio_sample_rate,
            }
        else:
            if media.video_path is None:
                raise RuntimeError("Video sample is missing video_path.")
            payload["video"] = {
                "filename": media.video_path.name,
                "mime_type": guess_mime_type(media.video_path),
                "base64": read_file_base64(media.video_path),
            }
        return payload

    def _post_json(self, payload: dict) -> dict:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        request = urllib.request.Request(
            self.config.endpoint_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_sec) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} from Qwen endpoint: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Failed to reach Qwen endpoint: {exc}") from exc

        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Qwen endpoint did not return valid JSON: {body}") from exc

        if not isinstance(parsed, dict):
            raise RuntimeError(f"Qwen endpoint must return a JSON object, got: {type(parsed).__name__}")
        return parsed

    def _normalize_answers(self, payload: dict, sample_questions: list[dict]) -> list[dict]:
        answer_map: dict[str, object] = {}
        answers = payload.get("answers")
        if isinstance(answers, list):
            for index, item in enumerate(answers):
                if isinstance(item, dict):
                    qid = item.get("id")
                    if not isinstance(qid, str) and index < len(sample_questions):
                        qid = sample_questions[index]["id"]
                    if isinstance(qid, str):
                        answer_map[qid] = item
                elif index < len(sample_questions):
                    answer_map[sample_questions[index]["id"]] = item

        question_map = payload.get("questions")
        if isinstance(question_map, dict):
            for qid, item in question_map.items():
                answer_map[qid] = item

        normalized: list[dict] = []
        for question in sample_questions:
            qid = question["id"]
            source = answer_map.get(qid)
            if source is None:
                normalized.append(
                    {
                        "id": qid,
                        "question": question["text"],
                        "status": "missing",
                        "choice": None,
                        "reason": None,
                        "raw_text": None,
                    }
                )
                continue

            if isinstance(source, str):
                raw_text = source
                choice = parse_choice(raw_text)
                reason = None
            elif isinstance(source, dict):
                raw_text = str(
                    source.get("raw_text")
                    or source.get("raw")
                    or source.get("text")
                    or ""
                )
                choice = normalize_choice(source.get("choice")) or parse_choice(raw_text)
                reason = source.get("reason")
                if reason is not None:
                    reason = str(reason)
            else:
                raw_text = str(source)
                choice = parse_choice(raw_text)
                reason = None

            normalized.append(
                {
                    "id": qid,
                    "question": question["text"],
                    "status": "ok",
                    "choice": choice,
                    "reason": reason,
                    "raw_text": raw_text,
                }
            )

        return normalized


def normalize_choice(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip().upper()
    if stripped in {"A", "B", "C"}:
        return stripped
    return None


def parse_choice(text: str) -> str | None:
    match = CHOICE_RE.search(text)
    if match is None:
        return None
    return match.group(1).upper()


def run_qwen3_omni(client: QwenOmniClient, sample: dict, media: PreparedMedia) -> dict:
    try:
        return client.evaluate_sample(sample, media)
    except Exception as exc:
        return {
            "status": "error",
            "backend": "qwen3_omni_http",
            "model": client.config.model,
            "endpoint": client.config.endpoint_url,
            "error": f"{type(exc).__name__}: {exc}",
            "questions": [],
        }
