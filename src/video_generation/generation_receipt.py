from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


RECEIPT_SCHEMA = "havabench_generation_receipt_v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def receipt_path_for_media(media_path: Path) -> Path:
    return media_path.with_suffix(media_path.suffix + ".generation.json")


def remove_generation_receipt(media_path: Path) -> None:
    receipt_path_for_media(media_path).unlink(missing_ok=True)


def verify_generation_receipt(
    *,
    media_path: Path,
    sample_id: str,
    model: str,
    prompt: str,
    reference_image_path: Path | None = None,
) -> dict[str, Any]:
    receipt_path = receipt_path_for_media(media_path)
    errors: list[str] = []
    receipt: dict[str, Any] | None = None

    if not media_path.is_file():
        errors.append("media_missing")
    elif media_path.stat().st_size <= 0:
        errors.append("media_empty")
    if not receipt_path.is_file():
        errors.append("receipt_missing")
    else:
        try:
            loaded = json.loads(receipt_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                errors.append("receipt_not_object")
            else:
                receipt = loaded
        except (OSError, ValueError, TypeError):
            errors.append("receipt_unreadable")

    expected_prompt = str(prompt or "").strip()
    if not expected_prompt:
        errors.append("expected_prompt_empty")

    if receipt is not None:
        expected = {
            "schema": RECEIPT_SCHEMA,
            "sample_id": str(sample_id),
            "model": str(model),
            "prompt_sha256": hashlib.sha256(
                expected_prompt.encode("utf-8")
            ).hexdigest(),
        }
        for field, value in expected.items():
            if receipt.get(field) != value:
                errors.append(f"{field}_mismatch")

        if media_path.is_file():
            media_hash = sha256_file(media_path)
            if receipt.get("media_sha256") != media_hash:
                errors.append("media_sha256_mismatch")
            if receipt.get("media_size_bytes") != media_path.stat().st_size:
                errors.append("media_size_mismatch")

        if reference_image_path is not None:
            if not reference_image_path.is_file():
                errors.append("reference_image_missing")
            elif receipt.get("reference_image_sha256") != sha256_file(
                reference_image_path
            ):
                errors.append("reference_image_sha256_mismatch")

    return {
        "status": "verified" if not errors else "failed",
        "verified": not errors,
        "errors": errors,
        "media_path": str(media_path),
        "receipt_path": str(receipt_path),
        "receipt": receipt,
    }


def write_generation_receipt(
    *,
    media_path: Path,
    job: dict[str, Any],
    model: str,
    generator_config: dict[str, Any] | None = None,
) -> Path:
    if not media_path.is_file():
        raise FileNotFoundError(f"Cannot receipt missing media: {media_path}")
    prompt = str(job.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("Generation receipt requires the exact non-empty prompt.")

    image_path = Path(job["image_path"]) if job.get("image_path") else None
    payload = {
        "schema": RECEIPT_SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_id": str(job.get("sample_id") or ""),
        "numeric_id": job.get("id"),
        "model": model,
        "generation_mode": job.get("mode"),
        "prompt_field": job.get("prompt_field"),
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "media_path": str(media_path),
        "media_size_bytes": media_path.stat().st_size,
        "media_sha256": sha256_file(media_path),
        "reference_image_path": str(image_path) if image_path else None,
        "reference_image_sha256": (
            sha256_file(image_path) if image_path and image_path.is_file() else None
        ),
        "generator_config": dict(generator_config or {}),
    }
    receipt_path = receipt_path_for_media(media_path)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=receipt_path.parent,
        prefix=f".{receipt_path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        Path(temporary_name).replace(receipt_path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise
    return receipt_path
