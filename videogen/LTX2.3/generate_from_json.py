#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path


THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
VIDEOGEN_ROOT = REPO_ROOT / "videogen"

if str(VIDEOGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(VIDEOGEN_ROOT))


def inject_default_arg(argv: list[str], flag: str, value: str) -> list[str]:
    if flag in argv:
        return argv
    return [flag, value, *argv]


def main() -> None:
    argv = sys.argv[1:]
    argv = inject_default_arg(argv, "--prompt-root", str(REPO_ROOT / "data" / "prompts"))
    argv = inject_default_arg(argv, "--video-root", str(REPO_ROOT / "data" / "videos"))
    argv = inject_default_arg(argv, "--model-name", "ltx23")
    argv = inject_default_arg(argv, "--manifest-root", str(THIS_DIR / "manifests"))
    argv = inject_default_arg(argv, "--ltx-root", str(THIS_DIR / "repo"))

    if "--entry-script" not in argv and "--run" in argv:
        argv = ["--entry-script", str(THIS_DIR / "infer_one.py"), *argv]

    sys.argv = [sys.argv[0], *argv]

    from run_ltx23_batch import main as run_main

    run_main()


if __name__ == "__main__":
    main()
