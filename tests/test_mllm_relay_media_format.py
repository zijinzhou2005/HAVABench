from pathlib import Path

from eval_lib.mllm_qwen import QwenOmniClient, QwenOmniConfig, extract_gemini_message_text
from eval_lib.video_io import PreparedMedia


def sample() -> dict:
    return {
        "id": 1,
        "dimension": "A",
        "metric": "A1_Speech_Naturalness",
        "prompt": "target",
        "questions": [{"id": "Q1", "text": "Judge the audio."}],
    }


def test_native_audio_url_container(tmp_path: Path) -> None:
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF")
    client = QwenOmniClient(QwenOmniConfig(base_url="http://localhost", model="test"))

    payload = client._build_openai_chat_payload(
        sample(),
        PreparedMedia(modality="audio", audio_path=audio),
    )

    media = payload["messages"][1]["content"][1]
    assert media["type"] == "audio_url"
    assert media["audio_url"]["url"].startswith("data:audio/x-wav;base64,")


def test_relay_audio_image_url_container(tmp_path: Path) -> None:
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF")
    client = QwenOmniClient(
        QwenOmniConfig(
            base_url="http://localhost",
            model="test",
            audio_as_image_url=True,
        )
    )

    payload = client._build_openai_chat_payload(
        sample(),
        PreparedMedia(modality="audio", audio_path=audio),
    )

    media = payload["messages"][1]["content"][1]
    assert media["type"] == "image_url"
    assert media["image_url"].startswith("data:audio/x-wav;base64,")


def test_gemini_native_audio_inline_data(tmp_path: Path) -> None:
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF")
    client = QwenOmniClient(
        QwenOmniConfig(
            base_url="http://35.220.164.252:3888",
            model="gemini-3.5-flash",
            api_format="gemini_native",
        )
    )

    payload = client._build_gemini_native_payload(
        sample(),
        PreparedMedia(modality="audio", audio_path=audio),
    )

    assert client.config.endpoint_url == (
        "http://35.220.164.252:3888/v1beta/models/gemini-3.5-flash:generateContent"
    )
    media = payload["contents"][0]["parts"][1]
    assert media == {
        "inlineData": {
            "mimeType": "audio/x-wav",
            "data": "UklGRg==",
        }
    }
    assert payload["generationConfig"]["responseMimeType"] == "application/json"


def test_extract_gemini_message_text() -> None:
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": '{"answers": ['},
                        {"text": '{"id": "Q1", "choice": "A"}]}'},
                    ]
                }
            }
        ]
    }

    assert extract_gemini_message_text(payload) == (
        '{"answers": [\n\n{"id": "Q1", "choice": "A"}]}'
    )
