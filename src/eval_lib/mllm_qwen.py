from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from eval_lib.video_io import PreparedMedia, guess_mime_type, read_file_base64


OPENAI_CHAT_ENDPOINT_PATH = "/v1/chat/completions"
GEMINI_NATIVE_ENDPOINT_PATH = "/v1beta/models/{model}:generateContent"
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
    chat_template_kwargs: dict | None = None
    audio_as_image_url: bool = False

    @property
    def endpoint_url(self) -> str:
        base_url = self.base_url.rstrip("/")
        endpoint_path = self.resolved_endpoint_path.replace(
            "{model}",
            urllib.parse.quote(self.model, safe="-_."),
        )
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
        if self.normalized_api_format == "gemini_native":
            return GEMINI_NATIVE_ENDPOINT_PATH
        return JUDGE_ENDPOINT_PATH


class QwenOmniClient:
    """HTTP client for Qwen-Omni judges.

    Supported backends:
    - openai_chat: direct vLLM/OpenAI-compatible /v1/chat/completions.
    - gemini_native: native Gemini generateContent with inlineData media.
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
        if self.config.normalized_api_format == "gemini_native":
            return self._evaluate_gemini_native(sample, media)
        return self._evaluate_judge_http(sample, media)

    def _evaluate_openai_chat(self, sample: dict, media: PreparedMedia) -> dict:
        payload = self._build_openai_chat_payload(sample, media)
        response = self._post_json(payload)
        timing = response.pop("_havabench_timing", None)
        raw_text = extract_openai_message_text(response)
        parsed_payload = parse_json_object(raw_text)
        if isinstance(parsed_payload, dict):
            answers = self._normalize_answers(parsed_payload, sample["questions"])
        else:
            answers = normalize_freeform_answers(raw_text, sample["questions"])

        result = {
            "status": "ok",
            "backend": "qwen3_omni_openai_chat",
            "model": extract_openai_model(response) or self.config.model,
            "endpoint": self.config.endpoint_url,
            "raw_text": raw_text,
            "questions": answers,
        }
        if timing is not None:
            result["timing"] = timing
        return result

    def _evaluate_gemini_native(self, sample: dict, media: PreparedMedia) -> dict:
        payload = self._build_gemini_native_payload(sample, media)
        response = self._post_json(payload)
        timing = response.pop("_havabench_timing", None)
        raw_text = extract_gemini_message_text(response)
        if not raw_text:
            detail = json.dumps(response, ensure_ascii=False)[:2000]
            raise RuntimeError(f"Gemini response contained no text: {detail}")
        parsed_payload = parse_json_object(raw_text)
        if isinstance(parsed_payload, dict):
            answers = self._normalize_answers(parsed_payload, sample["questions"])
        else:
            answers = normalize_freeform_answers(raw_text, sample["questions"])

        result = {
            "status": "ok",
            "backend": "gemini_native",
            "model": self.config.model,
            "endpoint": self.config.endpoint_url,
            "raw_text": raw_text,
            "questions": answers,
        }
        if timing is not None:
            result["timing"] = timing
        return result

    def _evaluate_judge_http(self, sample: dict, media: PreparedMedia) -> dict:
        payload = self._build_judge_payload(sample, media)
        response = self._post_json(payload)
        timing = response.pop("_havabench_timing", None)
        result = {
            "status": "ok",
            "backend": "qwen3_omni_judge_http",
            "model": response.get("model") or self.config.model,
            "endpoint": self.config.endpoint_url,
            "questions": self._normalize_answers(response, sample["questions"]),
        }
        if timing is not None:
            result["timing"] = timing
        return result

    def _build_openai_chat_payload(self, sample: dict, media: PreparedMedia) -> dict:
        content = [
            {
                "type": "text",
                "text": build_judge_instruction(sample, media),
            }
        ]
        attach_reference_image = should_attach_reference_image(sample, media)
        if attach_reference_image:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": build_data_url(media.image_path)},
                }
            )
        if media.video_path is not None:
            video_url = {
                "url": build_data_url(media.video_path),
            }
            if self.config.video_num_frames is not None:
                video_url["num_frames"] = self.config.video_num_frames
            content.append({"type": "video_url", "video_url": video_url})

        if media.audio_path is not None:
            audio_data_url = build_data_url(media.audio_path)
            if self.config.audio_as_image_url:
                content.append(
                    {
                        "type": "image_url",
                        "image_url": audio_data_url,
                    }
                )
            else:
                content.append(
                    {
                        "type": "audio_url",
                        "audio_url": {"url": audio_data_url},
                    }
                )

        payload = {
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
        if self.config.chat_template_kwargs:
            payload["chat_template_kwargs"] = self.config.chat_template_kwargs
        return payload

    def _build_gemini_native_payload(self, sample: dict, media: PreparedMedia) -> dict:
        parts = [{"text": build_judge_instruction(sample, media)}]
        if should_attach_reference_image(sample, media):
            parts.append(build_gemini_inline_data_part(media.image_path))
        if media.video_path is not None:
            parts.append(build_gemini_inline_data_part(media.video_path))
        if media.audio_path is not None:
            parts.append(build_gemini_inline_data_part(media.audio_path))
        if not media.has_audio and not media.has_video:
            raise RuntimeError("Prepared media has neither audio nor video.")

        return {
            "systemInstruction": {
                "parts": [
                    {
                        "text": (
                            "You are a strict HAVABench multimodal evaluator. "
                            "Follow the requested input modality exactly and output valid JSON only."
                        )
                    }
                ]
            },
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": self.config.temperature,
                "maxOutputTokens": self.config.max_tokens,
                "responseMimeType": "application/json",
            },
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

        if should_attach_reference_image(sample, media):
            payload["reference_image"] = {
                "filename": media.image_path.name,
                "mime_type": guess_mime_type(media.image_path),
                "base64": read_file_base64(media.image_path),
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

        request_body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.config.endpoint_url,
            data=request_body,
            headers=headers,
            method="POST",
        )

        started_at = datetime.now(timezone.utc)
        start_time = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_sec) as response:
                body_bytes = response.read()
                status_code = response.status
                body = body_bytes.decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} from MLLM endpoint: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Failed to reach MLLM endpoint: {exc}") from exc
        finished_at = datetime.now(timezone.utc)
        elapsed_seconds = time.perf_counter() - start_time

        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"MLLM endpoint did not return valid JSON: {body}") from exc

        if not isinstance(parsed, dict):
            raise RuntimeError(f"MLLM endpoint must return a JSON object, got: {type(parsed).__name__}")
        parsed["_havabench_timing"] = {
            "request_started_at_utc": started_at.isoformat(),
            "request_finished_at_utc": finished_at.isoformat(),
            "elapsed_seconds": elapsed_seconds,
            "http_status": status_code,
            "request_bytes": len(request_body),
            "response_bytes": len(body_bytes),
        }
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
        "gemini": "gemini_native",
        "gemini_native": "gemini_native",
        "native_gemini": "gemini_native",
        "judge": "judge_http",
        "judge_http": "judge_http",
        "http_judge": "judge_http",
    }
    if normalized not in aliases:
        raise ValueError("Unsupported MLLM API format. Use openai_chat, gemini_native, or judge_http.")
    return aliases[normalized]


def build_data_url(path) -> str:
    return f"data:{guess_mime_type(path)};base64,{read_file_base64(path)}"


def build_gemini_inline_data_part(path) -> dict:
    return {
        "inlineData": {
            "mimeType": guess_mime_type(path),
            "data": read_file_base64(path),
        }
    }


def build_judge_instruction(sample: dict, media: PreparedMedia) -> str:
    questions = "\n\n".join(f"{question['id']}. {question['text']}" for question in sample["questions"])
    modality_rule = build_modality_rule(sample, media)
    question_style_rule = build_question_style_rule(sample)
    prompt = sample.get("prompt") or ""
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
    evidence_rule = build_expert_evidence_rule(sample)

    return (
        "Evaluate one HAVABench generated sample.\n\n"
        f"Metric: {sample.get('metric')}.\n"
        f"Dimension: {sample.get('dimension')}.\n"
        f"Evaluation modality rule: {modality_rule}\n\n"
        "Generation prompt used for this sample:\n"
        f"{prompt}\n\n"
        "Important anti-leakage rule: the generation prompt is only the requested target, not evidence that the generated media actually contains it. "
        "A quoted spoken line in the prompt is the intended target line, not an audio transcript. "
        "Never assume the audio or video matches the prompt; if a requested word, sound, object, action, or timing is not directly perceivable in the attached media, choose the lower score.\n\n"
        f"{evidence_rule}"
        "Answer every listed question independently. Do not stop after Q1. "
        f"Your answers array must contain exactly {question_count} items, one for each question id "
        f"in this exact order: {question_ids}.\n"
        f"{question_style_rule}"
        "If a reference image is attached, it appears before the generated video; use it only when the question asks about image grounding or image-to-video consistency. "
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


def build_expert_evidence_rule(sample: dict) -> str:
    evidence = sample.get("expert_evidence")
    if not evidence:
        return ""
    evidence_text = json.dumps(evidence, ensure_ascii=False, indent=2)
    return (
        "Auxiliary specialist observations are provided below. They are fallible and "
        "limited to the scope stated by each specialist. Reconcile them with the attached "
        "media instead of copying them. A specialist observation cannot prove a property "
        "outside its stated scope, and visible or audible media evidence takes priority "
        "when there is a conflict. The bundle intentionally contains no specialist final "
        "grade or human label.\n"
        f"{evidence_text}\n\n"
    )


def build_question_style_rule(sample: dict) -> str:
    question_text = "\n".join(str(question.get("text") or "") for question in sample.get("questions", []))
    normalized = question_text.lower()
    rules: list[str] = []
    if "camera trace evidence" in normalized or "camera-vs-scene distinction" in normalized:
        rules.append(
            "For camera-control trace questions, first build an internal start/middle/end camera trace. "
            "Use that trace to distinguish real camera/framing changes from ordinary body motion, object motion, generated text, or prompt wording. "
            "Keep Q1, Q2, Q3, and Q4 mutually consistent: if the requested camera operation is absent or not verifiable, do not give A for operation, transition, or camera-vs-scene evidence merely because the scene is readable or stable. "
            "Do not output the internal trace."
        )
    if "visible prompt-element checklist" in normalized or "prompt-specified action, order, or layout trace" in normalized:
        rules.append(
            "For prompt-following trace questions, first build an internal checklist of the prompt's visible subject, scene, composition, named props, anchors, requested actions/order/layout, and forbidden text constraints. "
            "Score only evidence visible in the media; do not infer success from the written prompt or from a single matching detail. "
            "If an element is too small, hidden, replaced, static when action was requested, or only appears as generated text/prompt leakage, choose the lower score. "
            "Keep Q1-Q4 mutually consistent when the clip collapses into a generic substitute, static image, unrelated scene, or title-card/prompt-reading behavior. "
            "Do not output the internal checklist."
        )
    if not rules:
        return ""
    return " ".join(rules) + "\n"


def build_modality_rule(sample: dict, media: PreparedMedia) -> str:
    dimension = sample.get("dimension")
    if media.modality == "audio":
        if dimension == "AT":
            return "Use the attached audio and the generation prompt text. Do not use video frames."
        return "Use only the attached audio. Ignore prompt correctness unless a question explicitly asks for it."
    if media.modality == "video":
        if dimension == "VT":
            if media.image_path is not None:
                return "Use the attached reference image, attached video frames, and the generation prompt text. Do not use audio."
            return "Use the attached video frames and the generation prompt text. Do not use audio."
        return "Use only the attached video frames. Do not use audio."
    if media.modality == "audio_video":
        if dimension == "AVT":
            return "Use the attached video, the separately attached extracted audio, and the generation prompt text."
        return "Use the attached video and the separately attached extracted audio together."
    return f"Use the attached media according to modality={media.modality}."


def should_attach_reference_image(sample: dict, media: PreparedMedia) -> bool:
    if media.image_path is None:
        return False
    return sample.get("dimension") in {"VT", "AVT"}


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


def extract_gemini_message_text(payload: dict) -> str:
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        return ""

    texts: list[str] = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        content = candidate.get("content")
        if not isinstance(content, dict):
            continue
        parts = content.get("parts")
        if not isinstance(parts, list):
            continue
        for part in parts:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                texts.append(part["text"])
    return "\n\n".join(texts).strip()


def parse_json_object(text: str) -> dict | None:
    if not text:
        return None
    stripped = CODE_FENCE_RE.sub("", text.strip()).strip()
    decoder = json.JSONDecoder()
    candidates: list[dict] = []
    for index, char in enumerate(stripped):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(stripped[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            candidates.append(parsed)

    if not candidates:
        return None

    for parsed in reversed(candidates):
        if isinstance(parsed.get("answers"), list) or isinstance(parsed.get("questions"), dict):
            return parsed

    answer_like = [
        parsed
        for parsed in candidates
        if isinstance(parsed.get("id"), str)
        and any(key in parsed for key in ("choice", "answer", "option"))
    ]
    if answer_like:
        return {"answers": answer_like}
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
    return parse_question_choice_from_segments(text, question_id)


def parse_question_choice_from_segments(text: str, question_id: str) -> str | None:
    """Recover choices from truncated thinking text without reading option lists.

    Qwen Thinking sometimes never reaches the JSON object, but its chain of
    thought still contains explicit conclusions such as `Q1 ... -> A` or
    `Choice: B`. Avoid generic `A:`/`B:` option text because the original
    question prompt also contains those labels.
    """

    qid = re.escape(question_id)
    marker_re = re.compile(rf"(?im)\b{qid}\b\s*[:：\.\)]?")
    markers = list(marker_re.finditer(text))
    if not markers:
        return None

    next_marker_re = re.compile(r"(?im)\bQ\d+\b\s*[:：\.\)]?")
    choice_patterns = [
        re.compile(rf"(?is)\b{qid}\b\s*[:：\.\)]\s*([ABC])\b"),
        re.compile(r"(?is)(?:final\s+choice|choice|answer|option|选项|答案)\s*(?:is|=|:|：)?\s*([ABC])\b"),
        re.compile(r"(?is)(?:->|=>)\s*([ABC])\b"),
        re.compile(r"(?is)\b(?:therefore|thus|so)\s*[:,：-]?\s*([ABC])\b"),
    ]

    for marker in reversed(markers):
        following = next_marker_re.search(text, marker.end())
        end = following.start() if following else min(len(text), marker.end() + 1200)
        segment = text[marker.start() : end]
        for pattern in choice_patterns:
            match = pattern.search(segment)
            if match:
                return match.group(1).upper()
    return None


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
