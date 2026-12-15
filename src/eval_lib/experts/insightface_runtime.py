from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


DEFAULT_INSIGHTFACE_MODEL_PACK = "buffalo_l"
DEFAULT_INSIGHTFACE_DET_SIZE = 640
DEFAULT_INSIGHTFACE_DET_THRESH = 0.50
DEFAULT_INSIGHTFACE_MAX_SAMPLED_FRAMES = 24
DEFAULT_INSIGHTFACE_MIN_VALID_FRAMES = 3


def build_default_insightface_runtime(cache_dir: Path) -> dict:
    providers = [
        provider.strip()
        for provider in os.getenv("INSIGHTFACE_PROVIDERS", "CPUExecutionProvider").split(",")
        if provider.strip()
    ]
    return {
        "root_dir": cache_dir / "insightface",
        "model_pack": DEFAULT_INSIGHTFACE_MODEL_PACK,
        "det_size": DEFAULT_INSIGHTFACE_DET_SIZE,
        "det_thresh": DEFAULT_INSIGHTFACE_DET_THRESH,
        "max_sampled_frames": DEFAULT_INSIGHTFACE_MAX_SAMPLED_FRAMES,
        "min_valid_frames": DEFAULT_INSIGHTFACE_MIN_VALID_FRAMES,
        "providers": providers or ["CPUExecutionProvider"],
    }


def resolve_model_pack_dir(root_dir: Path, model_pack: str) -> Path:
    return root_dir / "models" / model_pack


def require_local_model_pack(root_dir: Path, model_pack: str) -> Path:
    model_dir = resolve_model_pack_dir(root_dir, model_pack)
    if model_dir.exists() and any(model_dir.glob("*.onnx")):
        return model_dir
    raise FileNotFoundError(
        "InsightFace model pack is missing. "
        f"Expected local files under: {model_dir}. "
        "Please download and unpack the official model pack there before running evaluation."
    )


@lru_cache(maxsize=4)
def load_face_analysis(
    root_dir: str,
    model_pack: str,
    det_size: int,
    det_thresh: float,
    providers: tuple[str, ...],
):
    from insightface.app import FaceAnalysis

    root = str(Path(root_dir).expanduser())
    app = FaceAnalysis(
        name=model_pack,
        root=root,
        allowed_modules=["detection", "recognition"],
        providers=list(providers),
    )
    ctx_id = 0 if providers and providers[0] == "CUDAExecutionProvider" else -1
    app.prepare(
        ctx_id=ctx_id,
        det_size=(int(det_size), int(det_size)),
        det_thresh=float(det_thresh),
    )
    return app
