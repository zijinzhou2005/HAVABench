from __future__ import annotations

import pytest

import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "agents/code/build_closed80_eval_inputs_20260728.py").exists():
    pytest.skip("build_closed80_eval_inputs_20260728.py is not part of this repo", allow_module_level=True)


def test_closed80_builder_writes_prompt_root_manifests(tmp_path: Path) -> None:
    subprocess.run(
        [
            str(ROOT / ".venv-qwen35-20260728/bin/python"),
            str(ROOT / "agents/code/build_closed80_eval_inputs_20260728.py"),
            "--output-root",
            str(tmp_path),
            "--allow-missing",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    for model in ("wan27", "seedance20_standard"):
        path = tmp_path / model / "prompt_root/manifest.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["model"] == model
        assert payload["metrics"] == 20
        assert payload["samples"] == 80
        assert payload["rows_per_metric"] == 4
        assert len(payload["packages"]) == 20


def test_selected80_evaluator_follows_media_symlinks() -> None:
    script = (
        ROOT / "scripts/run_mova_selected80_eval_after_generation.sh"
    ).read_text(encoding="utf-8")
    assert 'find -L "$VIDEO_ROOT/$VIDEO_MODEL"' in script
