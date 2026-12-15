import hashlib
import json

from video_generation.generation_receipt import (
    receipt_path_for_media,
    write_generation_receipt,
)


def test_generation_receipt_binds_prompt_media_and_reference(tmp_path) -> None:
    media = tmp_path / "sample.mp4"
    image = tmp_path / "reference.png"
    media.write_bytes(b"generated-video")
    image.write_bytes(b"reference-image")
    job = {
        "id": 7,
        "sample_id": "AV3_007",
        "mode": "i2v",
        "prompt": " exact prompt ",
        "prompt_field": "prompt_ovi",
        "image_path": str(image),
    }

    receipt_path = write_generation_receipt(
        media_path=media,
        job=job,
        model="ovi",
        generator_config={"seed": 7},
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))

    assert receipt_path == receipt_path_for_media(media)
    assert receipt["sample_id"] == "AV3_007"
    assert receipt["model"] == "ovi"
    assert receipt["prompt_sha256"] == hashlib.sha256(b"exact prompt").hexdigest()
    assert receipt["media_sha256"] == hashlib.sha256(b"generated-video").hexdigest()
    assert receipt["reference_image_sha256"] == hashlib.sha256(
        b"reference-image"
    ).hexdigest()
