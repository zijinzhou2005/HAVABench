from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

from eval_lib.video_io import PreparedMedia, guess_mime_type, read_file_base64


OPENAI_CHAT_ENDPOINT_PATH = "/v1/chat/completions"
JUDGE_ENDPOINT_PATH = "/judge"
CHOICE_RE = re.compile(r"(?im)^\s*(?:choice|answer|option|选项|答案)?\s*[:：]?\s*([ABC])(?:[\.\)])?\b")
CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class QwenOmniConfig:
    base_url: str
    model: str
    endpoint_path: str | None = None
    timeout_sec: int = 300
    api_key: str | None = None
    api_format: str = "openai_chat"
    max_tokens: int = 2048
    temperature: float = 0.0
    video_num_frames: int | None = 32

    @property
    def endpoint_url(self) -> str:
        base_url = self.base_url.rstrip("/")
        endpoint_path = self.resolved_endpoint_path
        if base_url.endswith("/v1") and endpoint_path.startswith("/v1/"):
            endpoint_path = endpoint_path[len("/v1") :]
        return f"{base_url}{endpoint_path}"

    @property
    def normalized_api_format(self) -> str:
        return normalize_api_format(self.api_format)

    @property
    def resolved_endpoint_path(self) -> str:
        if self.endpoint_path:
            return self.endpoint_path
        if self.normalized_api_format == "openai_chat":
            return OPENAI_CHAT_ENDPOINT_PATH
        return JUDGE_ENDPOINT_PATH


class QwenOmniClient:
    """HTTP client for Qwen-Omni judges.

    Supported backends:
    - openai_chat: direct vLLM/OpenAI-compatible /v1/chat/completions.
    - judge_http: legacy HAVABench /judge wrapper endpoint.

    Legacy /judge expected request payload:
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
        if self.config.normalized_api_format == "openai_chat":
            return self._evaluate_openai_chat(sample, media)
        return self._evaluate_judge_http(sample, media)

    def _evaluate_openai_chat(self, sample: dict, media: PreparedMedia) -> dict:
        payload = self._build_openai_chat_payload(sample, media)
        response = self._post_json(payload)
        raw_text = extract_openai_message_text(response)
        parsed_payload = parse_json_object(raw_text)
        if isinstance(parsed_payload, dict):
            answers = self._normalize_answers(parsed_payload, sample["questions"])
        else:
            answers = normalize_freeform_answers(raw_text, sample["questions"])

        return {
            "status": "ok",
            "backend": "qwen3_omni_openai_chat",
            "model": extract_openai_model(response) or self.config.model,
            "endpoint": self.config.endpoint_url,
            "raw_text": raw_text,
            "questions": answers,
        }

    def _evaluate_judge_http(self, sample: dict, media: PreparedMedia) -> dict:
        payload = self._build_judge_payload(sample, media)
        response = self._post_json(payload)
        return {
            "status": "ok",
            "backend": "qwen3_omni_judge_http",
            "model": response.get("model") or self.config.model,
            "endpoint": self.config.endpoint_url,
            "questions": self._normalize_answers(response, sample["questions"]),
        }

    def _build_openai_chat_payload(self, sample: dict, media: PreparedMedia) -> dict:
        content = []
        if media.video_path is not None:
            video_url = {
                "url": build_data_url(media.video_path),
            }
            if self.config.video_num_frames is not None:
                video_url["num_frames"] = self.config.video_num_frames
            content.append({"type": "video_url", "video_url": video_url})

        if media.audio_path is not None:
            content.append(
                {
                    "type": "audio_url",
                    "audio_url": {"url": build_data_url(media.audio_path)},
                }
            )

        content.append(
            {
                "type": "text",
                "text": build_judge_instruction(sample, media),
            }
        )

        return {
            "model": self.config.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a strict HAVABench multimodal evaluator. "
                        "Follow the requested input modality exactly and output valid JSON only."
                    ),
                },
                {
                    "role": "user",
                    "content": content,
                },
            ],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }

    def _build_judge_payload(self, sample: dict, media: PreparedMedia) -> dict:
        payload = {
            "model": self.config.model,
            "sample": {
                "id": sample["id"],
                "dimension": sample["dimension"],
                "metric": sample["metric"],
                "prompt": sample.get("prompt"),
                "video_path": sample.get("video_path"),
                "video_name": sample.get("video_name"),
                "image_path": sample.get("image_path"),
                "judge_input_modality": sample.get("judge_input_modality") or media.modality,
            },
            "questions": sample["questions"],
            "rules": {
                "audio_only": media.modality == "audio",
                "video_only": media.modality == "video",
                "audio_video": media.modality == "audio_video",
            },
        }

        if media.audio_path is not None:
            payload["audio"] = {
                "filename": media.audio_path.name,
                "mime_type": guess_mime_type(media.audio_path),
                "base64": read_file_base64(media.audio_path),
                "sample_rate": media.audio_sample_rate,
            }

        if media.video_path is not None:
            payload["video"] = {
                "filename": media.video_path.name,
                "mime_type": guess_mime_type(media.video_path),
                "base64": read_file_base64(media.video_path),
            }

        if not media.has_audio and not media.has_video:
            raise RuntimeError("Prepared media has neither audio nor video.")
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
                        "score": None,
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
                    or source.get("answer")
                    or source.get("option")
                    or source.get("choice")
                    or ""
                )
                if not raw_text:
                    raw_text = json.dumps(source, ensure_ascii=False)
                choice_value = source.get("choice") or source.get("answer") or source.get("option")
                choice = normalize_choice(choice_value) or parse_choice(str(choice_value or "")) or parse_choice(raw_text)
                reason = source.get("reason") or source.get("explanation")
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
                    "score": score_choice(choice),
                    "reason": reason,
                    "raw_text": raw_text,
                }
            )

        return normalized


def normalize_api_format(value: str) -> str:
    normalized = value.strip().lower().replace("-", "_")
    aliases = {
        "openai": "openai_chat",
        "openai_chat": "openai_chat",
        "vllm": "openai_chat",
        "vllm_openai": "openai_chat",
        "judge": "judge_http",
        "judge_http": "judge_http",
        "http_judge": "judge_http",
    }
    if normalized not in aliases:
        raise ValueError("Unsupported Qwen API format. Use openai_chat or judge_http.")
    return aliases[normalized]


def build_data_url(path) -> str:
    return f"data:{guess_mime_type(path)};base64,{read_file_base64(path)}"


def build_judge_instruction(sample: dict, media: PreparedMedia) -> str:
    questions = "\n\n".join(f"{question['id']}. {question['text']}" for question in sample["questions"])
    modality_rule = build_modality_rule(sample, media)
    prompt = sample.get("prompt") or ""
    tags = sample.get("tags")
    tags_text = json.dumps(tags, ensure_ascii=False, indent=2) if isinstance(tags, dict) else "null"
    answer_template = {
        "answers": [
            {
                "id": question["id"],
                "choice": "A",
                "score": 2,
                "reason": "brief evidence-based reason",
            }
            for question in sample["questions"]
        ],
        "total_score": 2 * len(sample["questions"]),
    }
    answer_template_text = json.dumps(answer_template, ensure_ascii=False, indent=2)
    question_count = len(sample["questions"])
    question_ids = ", ".join(question["id"] for question in sample["questions"])

    return (
        "Evaluate one HAVABench generated sample.\n\n"
        f"Metric: {sample.get('metric')}.\n"
        f"Dimension: {sample.get('dimension')}.\n"
        f"Evaluation modality rule: {modality_rule}\n\n"
        "Generation prompt used for this sample:\n"
        f"{prompt}\n\n"
        "Sample tags, if available:\n"
        f"{tags_text}\n\n"
        "Answer every listed question independently. Do not stop after Q1. "
        f"Your answers array must contain exactly {question_count} items, one for each question id "
        f"in this exact order: {question_ids}.\n"
        "Before scoring, inspect the relevant media in beginning, middle, and end segments internally; do not output this reasoning. "
        "Judge only the single property named by each question. Use only A, B, or C as the choice. "
        "Use this scoring rule: A=2, B=1, C=0. "
        "Set each item score to the numeric score for its choice, and set total_score to the sum of all item scores. "
        "Keep each reason brief and evidence-based. If the media is unclear, choose the lower score.\n\n"
        "Questions:\n"
        f"{questions}\n\n"
        "Return exactly one JSON object and no extra text. Use this complete schema shape, replacing choices, "
        "scores, reasons, and total_score with your actual evaluation:\n"
        f"{answer_template_text}"
    )


def build_modality_rule(sample: dict, media: PreparedMedia) -> str:
    dimension = sample.get("dimension")
    if media.modality == "audio":
        if dimension == "AT":
            return "Use the attached audio and the generation prompt text. Do not use video frames."
        return "Use only the attached audio. Ignore prompt correctness unless a question explicitly asks for it."
    if media.modality == "video":
        if dimension == "VT":
            return "Use the attached video frames and the generation prompt text. Do not use audio."
        return "Use only the attached video frames. Do not use audio."
    if media.modality == "audio_video":
        if dimension == "AVT":
            return "Use the attached video, the separately attached extracted audio, and the generation prompt text."
        return "Use the attached video and the separately attached extracted audio together."
    return f"Use the attached media according to modality={media.modality}."


def extract_openai_model(payload: dict) -> str | None:
    model = payload.get("model")
    return model if isinstance(model, str) and model else None


def extract_openai_message_text(payload: dict) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""

    texts: list[str] = []
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    texts.append(part["text"])
    return "\n\n".join(texts).strip()


def parse_json_object(text: str) -> dict | None:
    if not text:
        return None
    stripped = CODE_FENCE_RE.sub("", text.strip()).strip()
    decoder = json.JSONDecoder()
    for index, char in enumerate(stripped):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(stripped[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def normalize_freeform_answers(text: str, sample_questions: list[dict]) -> list[dict]:
    normalized: list[dict] = []
    for question in sample_questions:
        qid = question["id"]
        choice = parse_question_choice(text, qid) or (parse_choice(text) if len(sample_questions) == 1 else None)
        normalized.append(
            {
                "id": qid,
                "question": question["text"],
                "status": "ok" if choice is not None else "unparsed",
                "choice": choice,
                "score": score_choice(choice),
                "reason": None,
                "raw_text": text,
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


def score_choice(choice: str | None) -> int | None:
    normalized = normalize_choice(choice)
    if normalized == "A":
        return 2
    if normalized == "B":
        return 1
    if normalized == "C":
        return 0
    return None


def parse_choice(text: str) -> str | None:
    match = CHOICE_RE.search(text)
    if match is None:
        return None
    return match.group(1).upper()


def parse_question_choice(text: str, question_id: str) -> str | None:
    pattern = re.compile(rf"(?is)\b{re.escape(question_id)}\b.{{0,120}}\b([ABC])\b")
    match = pattern.search(text)
    if match is None:
        return None
    return match.group(1).upper()


def run_qwen3_omni(client: QwenOmniClient, sample: dict, media: PreparedMedia) -> dict:
    try:
        return client.evaluate_sample(sample, media)
    except Exception as exc:
        return {
            "status": "error",
            "backend": f"qwen3_omni_{client.config.normalized_api_format}",
            "model": client.config.model,
            "endpoint": client.config.endpoint_url,
            "error": f"{type(exc).__name__}: {exc}",
            "questions": [],
        }
