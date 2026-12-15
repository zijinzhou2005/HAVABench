from __future__ import annotations

import csv
import json
import subprocess
import tempfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from eval_lib.common import DEFAULT_EXPERT_CACHE_DIR, ensure_dir
from eval_lib.video_io import PreparedMedia


NISQA_GITHUB_OWNER = "gabrielmittag"
NISQA_GITHUB_REPO = "NISQA"
NISQA_DEFAULT_REF = "master"
NISQA_REQUIRED_METRICS = frozenset({"A1_Speech_Naturalness"})


@dataclass(frozen=True)
class NISQARuntimeConfig:
    python_bin: str
    repo_dir: Path
    quality_model_path: Path
    tts_model_path: Path
    batch_size: int = 1
    num_workers: int = 0
    repo_ref: str = NISQA_DEFAULT_REF
    resolved_sha: str | None = None
    cache_dir: Path = DEFAULT_EXPERT_CACHE_DIR
    auto_download: bool = False


@dataclass(frozen=True)
class PreparedNISQAAssets:
    repo_dir: Path
    repo_ref: str
    resolved_sha: str
    archive_url: str
    api_ref_url: str


def run_nisqa_quality(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    config = get_nisqa_config(runtime, need_quality=True)
    wav_path = require_audio_path(media)
    output_dir = prepare_nisqa_output_dir(runtime, sample, "nisqa_quality")
    row, csv_path = run_nisqa_predict(
        wav_path=wav_path,
        model_path=config.quality_model_path,
        config=config,
        output_dir=output_dir,
    )
    scores = {
        "mos": extract_float(row, ("mos_pred", "mos", "mos_hat")),
        "noisiness": extract_float(row, ("noi_pred", "noisiness_pred", "noi")),
        "coloration": extract_float(row, ("col_pred", "coloration_pred", "col")),
        "discontinuity": extract_float(row, ("dis_pred", "discontinuity_pred", "dis")),
        "loudness": extract_float(row, ("loud_pred", "loudness_pred", "loud")),
    }
    return {
        "status": "ok",
        "csv_path": str(csv_path),
        "scores": scores,
        "raw_row": row,
    }


def run_nisqa_tts(sample: dict, media: PreparedMedia, runtime: dict) -> dict:
    config = get_nisqa_config(runtime, need_tts=True)
    wav_path = require_audio_path(media)
    output_dir = prepare_nisqa_output_dir(runtime, sample, "nisqa_tts")
    row, csv_path = run_nisqa_predict(
        wav_path=wav_path,
        model_path=config.tts_model_path,
        config=config,
        output_dir=output_dir,
    )
    naturalness = extract_float(row, ("mos_pred", "naturalness_pred", "mos", "nat_pred"))
    return {
        "status": "ok",
        "csv_path": str(csv_path),
        "scores": {
            "naturalness": naturalness,
        },
        "raw_row": row,
    }


def prepare_nisqa_runtime_config(config_map: object) -> dict:
    if not isinstance(config_map, dict):
        return {}

    prepared = dict(config_map)
    prepared["repo_ref"] = str(prepared.get("repo_ref") or NISQA_DEFAULT_REF).strip() or NISQA_DEFAULT_REF
    prepared["cache_dir"] = str(
        Path(str(prepared.get("cache_dir") or DEFAULT_EXPERT_CACHE_DIR)).expanduser().resolve()
    )
    prepared["auto_download"] = bool(prepared.get("auto_download"))
    for key in ("repo_dir", "quality_model_path", "tts_model_path"):
        value = str(prepared.get(key) or "").strip()
        if value:
            prepared[key] = str(Path(value).expanduser().resolve())

    repo_dir_raw = str(prepared.get("repo_dir") or "").strip()
    if repo_dir_raw or not prepared["auto_download"]:
        return prepared

    cache_dir = Path(prepared["cache_dir"])
    assets = find_cached_nisqa_assets(
        cache_dir=cache_dir,
        repo_ref=prepared["repo_ref"],
    )
    if assets is None:
        assets = ensure_nisqa_assets(
            cache_dir=cache_dir,
            repo_ref=prepared["repo_ref"],
        )
    prepared["repo_dir"] = str(assets.repo_dir.resolve())
    if not str(prepared.get("quality_model_path") or "").strip():
        prepared["quality_model_path"] = str((assets.repo_dir / "weights" / "nisqa.tar").resolve())
    if not str(prepared.get("tts_model_path") or "").strip():
        prepared["tts_model_path"] = str((assets.repo_dir / "weights" / "nisqa_tts.tar").resolve())
    prepared["resolved_sha"] = assets.resolved_sha
    prepared["archive_url"] = assets.archive_url
    prepared["api_ref_url"] = assets.api_ref_url
    return prepared


def get_nisqa_config(
    runtime: dict,
    *,
    need_quality: bool = False,
    need_tts: bool = False,
) -> NISQARuntimeConfig:
    raw_config = runtime.get("nisqa")
    if isinstance(raw_config, dict) and raw_config.get("prepare_status") == "error":
        raise RuntimeError(str(raw_config.get("prepare_error") or "NISQA asset preparation failed."))

    config_map = prepare_nisqa_runtime_config(raw_config)
    if not isinstance(config_map, dict):
        raise RuntimeError("NISQA runtime config is missing.")

    python_bin = str(config_map.get("python_bin") or "").strip()
    repo_dir_raw = str(config_map.get("repo_dir") or "").strip()
    quality_model_raw = str(config_map.get("quality_model_path") or "").strip()
    tts_model_raw = str(config_map.get("tts_model_path") or "").strip()
    repo_ref = str(config_map.get("repo_ref") or NISQA_DEFAULT_REF).strip() or NISQA_DEFAULT_REF
    resolved_sha_raw = str(config_map.get("resolved_sha") or "").strip()
    cache_dir = Path(str(config_map.get("cache_dir") or DEFAULT_EXPERT_CACHE_DIR)).expanduser().resolve()
    auto_download = bool(config_map.get("auto_download"))

    missing: list[str] = []
    if not python_bin:
        missing.append("python_bin")
    if not repo_dir_raw:
        missing.append("repo_dir")
    if missing:
        raise RuntimeError(f"NISQA config missing required fields: {missing}")

    repo_dir = Path(repo_dir_raw).expanduser().resolve()
    quality_model_path = (
        Path(quality_model_raw).expanduser().resolve()
        if quality_model_raw
        else (repo_dir / "weights" / "nisqa.tar").resolve()
    )
    tts_model_path = (
        Path(tts_model_raw).expanduser().resolve()
        if tts_model_raw
        else (repo_dir / "weights" / "nisqa_tts.tar").resolve()
    )
    config = NISQARuntimeConfig(
        python_bin=python_bin,
        repo_dir=repo_dir,
        quality_model_path=quality_model_path,
        tts_model_path=tts_model_path,
        batch_size=int(config_map.get("batch_size", 1)),
        num_workers=int(config_map.get("num_workers", 0)),
        repo_ref=repo_ref,
        resolved_sha=resolved_sha_raw or None,
        cache_dir=cache_dir,
        auto_download=auto_download,
    )
    validate_nisqa_config(config, need_quality=need_quality, need_tts=need_tts)
    return config


def validate_nisqa_config(
    config: NISQARuntimeConfig,
    *,
    need_quality: bool = False,
    need_tts: bool = False,
) -> None:
    run_predict_path = config.repo_dir / "run_predict.py"
    if not run_predict_path.is_file():
        raise RuntimeError(f"NISQA repo does not contain run_predict.py: {run_predict_path}")
    if need_quality and not config.quality_model_path.is_file():
        raise RuntimeError(f"NISQA quality model not found: {config.quality_model_path}")
    if need_tts and not config.tts_model_path.is_file():
        raise RuntimeError(f"NISQA-TTS model not found: {config.tts_model_path}")


def require_audio_path(media: PreparedMedia) -> Path:
    if media.audio_path is None:
        raise RuntimeError("This evaluator requires an extracted audio path.")
    return media.audio_path


def prepare_nisqa_output_dir(runtime: dict, sample: dict, tag: str) -> Path:
    result_dir = runtime.get("result_dir")
    if not isinstance(result_dir, Path):
        raise RuntimeError("Result directory missing from runtime.")
    output_dir = result_dir / "_tmp_nisqa" / tag / f"{sample['metric']}_{sample['id']}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def run_nisqa_predict(
    *,
    wav_path: Path,
    model_path: Path,
    config: NISQARuntimeConfig,
    output_dir: Path,
) -> tuple[dict[str, str], Path]:
    wav_path = wav_path.expanduser().resolve()
    model_path = model_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    cmd = [
        config.python_bin,
        str(config.repo_dir / "run_predict.py"),
        "--mode",
        "predict_file",
        "--pretrained_model",
        str(model_path),
        "--deg",
        str(wav_path),
        "--output_dir",
        str(output_dir),
        "--num_workers",
        str(config.num_workers),
        "--bs",
        str(config.batch_size),
    ]
    result = subprocess.run(
        cmd,
        cwd=str(config.repo_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        stdout = (result.stdout or "").strip()
        excerpt = stderr or stdout or "no subprocess output captured"
        if len(excerpt) > 600:
            excerpt = excerpt[-600:]
        raise RuntimeError(
            f"NISQA run_predict.py failed with exit code {result.returncode}: {excerpt}"
        )
    return read_prediction_row(output_dir, wav_path)


def read_prediction_row(output_dir: Path, wav_path: Path) -> tuple[dict[str, str], Path]:
    csv_paths = sorted(output_dir.rglob("*.csv"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not csv_paths:
        raise RuntimeError(f"No NISQA csv output found under: {output_dir}")

    for csv_path in csv_paths:
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = [row for row in reader if row]
        if not rows:
            continue

        preferred = find_matching_row(rows, wav_path)
        if preferred is not None:
            return preferred, csv_path
        return rows[0], csv_path

    raise RuntimeError(f"NISQA produced csv files but no readable rows under: {output_dir}")


def find_matching_row(rows: list[dict[str, str]], wav_path: Path) -> dict[str, str] | None:
    wav_name = wav_path.name
    wav_str = str(wav_path)
    for row in rows:
        for value in row.values():
            if not isinstance(value, str):
                continue
            if wav_name in value or wav_str in value:
                return row
    return None


def extract_float(row: dict[str, str], candidate_keys: tuple[str, ...]) -> float | None:
    for key in candidate_keys:
        value = row.get(key)
        if value in (None, ""):
            continue
        try:
            return float(value)
        except ValueError:
            continue
    return None


def ensure_nisqa_assets(*, cache_dir: Path, repo_ref: str) -> PreparedNISQAAssets:
    resolved_sha = resolve_github_ref_to_sha(repo_ref)
    repo_dir = cache_dir / "nisqa" / resolved_sha
    archive_url = build_nisqa_archive_url(resolved_sha)
    api_ref_url = build_nisqa_ref_api_url(repo_ref)

    if not (repo_dir / "run_predict.py").is_file():
        download_and_extract_nisqa_repo(
            cache_dir=cache_dir,
            repo_dir=repo_dir,
            archive_url=archive_url,
        )
    ensure_nisqa_weights(repo_dir=repo_dir, resolved_sha=resolved_sha)
    persist_nisqa_ref_cache(cache_dir=cache_dir, repo_ref=repo_ref, resolved_sha=resolved_sha)
    return PreparedNISQAAssets(
        repo_dir=repo_dir,
        repo_ref=repo_ref,
        resolved_sha=resolved_sha,
        archive_url=archive_url,
        api_ref_url=api_ref_url,
    )


def find_cached_nisqa_assets(*, cache_dir: Path, repo_ref: str) -> PreparedNISQAAssets | None:
    ref_cache = load_nisqa_ref_cache(cache_dir)
    resolved_sha = ref_cache.get(repo_ref)
    if resolved_sha:
        repo_dir = cache_dir / "nisqa" / resolved_sha
        if (repo_dir / "run_predict.py").is_file():
            return PreparedNISQAAssets(
                repo_dir=repo_dir,
                repo_ref=repo_ref,
                resolved_sha=resolved_sha,
                archive_url=build_nisqa_archive_url(resolved_sha),
                api_ref_url=build_nisqa_ref_api_url(repo_ref),
            )

    cache_root = cache_dir / "nisqa"
    if not cache_root.is_dir():
        return None

    candidates = sorted(
        (
            path
            for path in cache_root.iterdir()
            if path.is_dir() and (path / "run_predict.py").is_file()
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        return None

    fallback_dir = candidates[0]
    fallback_sha = fallback_dir.name
    persist_nisqa_ref_cache(cache_dir=cache_dir, repo_ref=repo_ref, resolved_sha=fallback_sha)
    return PreparedNISQAAssets(
        repo_dir=fallback_dir,
        repo_ref=repo_ref,
        resolved_sha=fallback_sha,
        archive_url=build_nisqa_archive_url(fallback_sha),
        api_ref_url=build_nisqa_ref_api_url(repo_ref),
    )


def load_nisqa_ref_cache(cache_dir: Path) -> dict[str, str]:
    ref_cache_path = get_nisqa_ref_cache_path(cache_dir)
    if not ref_cache_path.is_file():
        return {}
    try:
        payload = json.loads(ref_cache_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, dict):
        return {}
    return {
        str(key): str(value)
        for key, value in payload.items()
        if isinstance(key, str) and isinstance(value, str)
    }


def persist_nisqa_ref_cache(*, cache_dir: Path, repo_ref: str, resolved_sha: str) -> None:
    ref_cache_path = get_nisqa_ref_cache_path(cache_dir)
    ensure_dir(ref_cache_path.parent)
    payload = load_nisqa_ref_cache(cache_dir)
    payload[repo_ref] = resolved_sha
    ref_cache_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def get_nisqa_ref_cache_path(cache_dir: Path) -> Path:
    return cache_dir / "nisqa" / "_ref_cache.json"


def resolve_github_ref_to_sha(repo_ref: str) -> str:
    payload = download_json(build_nisqa_ref_api_url(repo_ref))
    sha = str(payload.get("sha") or "").strip()
    if not sha:
        raise RuntimeError(f"Could not resolve NISQA GitHub ref '{repo_ref}' to a commit SHA.")
    return sha


def build_nisqa_ref_api_url(repo_ref: str) -> str:
    return (
        f"https://api.github.com/repos/{NISQA_GITHUB_OWNER}/"
        f"{NISQA_GITHUB_REPO}/commits/{repo_ref}"
    )


def build_nisqa_archive_url(resolved_sha: str) -> str:
    return (
        f"https://github.com/{NISQA_GITHUB_OWNER}/"
        f"{NISQA_GITHUB_REPO}/archive/{resolved_sha}.zip"
    )


def build_nisqa_weight_url(resolved_sha: str, filename: str) -> str:
    return (
        f"https://raw.githubusercontent.com/{NISQA_GITHUB_OWNER}/"
        f"{NISQA_GITHUB_REPO}/{resolved_sha}/weights/{filename}"
    )


def download_and_extract_nisqa_repo(*, cache_dir: Path, repo_dir: Path, archive_url: str) -> None:
    ensure_dir(cache_dir)
    ensure_dir(repo_dir.parent)

    with tempfile.TemporaryDirectory(prefix="nisqa_dl_", dir=str(cache_dir)) as tmp_dir_raw:
        tmp_dir = Path(tmp_dir_raw)
        archive_path = tmp_dir / "nisqa_repo.zip"
        download_file(archive_url, archive_path)

        extract_root = tmp_dir / "extract"
        with zipfile.ZipFile(archive_path, "r") as zip_handle:
            zip_handle.extractall(extract_root)

        extracted_repo = find_nisqa_repo_root(extract_root)
        if extracted_repo is None:
            raise RuntimeError(
                f"Downloaded NISQA archive does not contain run_predict.py: {archive_url}"
            )
        if repo_dir.exists():
            return
        extracted_repo.rename(repo_dir)


def find_nisqa_repo_root(extract_root: Path) -> Path | None:
    candidates = sorted(path.parent for path in extract_root.rglob("run_predict.py"))
    for candidate in candidates:
        if (candidate / "weights").is_dir():
            return candidate
    return candidates[0] if candidates else None


def ensure_nisqa_weights(*, repo_dir: Path, resolved_sha: str) -> None:
    weights_dir = repo_dir / "weights"
    ensure_dir(weights_dir)
    for filename in ("nisqa.tar", "nisqa_tts.tar"):
        weight_path = weights_dir / filename
        if weight_path.is_file():
            continue
        download_file(build_nisqa_weight_url(resolved_sha, filename), weight_path)


def download_json(url: str) -> dict:
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/vnd.github+json", "User-Agent": "HAVABench/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to download JSON from {url}: {exc}") from exc


def download_file(url: str, dest_path: Path) -> None:
    ensure_dir(dest_path.parent)
    request = urllib.request.Request(url, headers={"User-Agent": "HAVABench/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            with dest_path.open("wb") as handle:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to download {url}: {exc}") from exc
