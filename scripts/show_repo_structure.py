from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
IGNORE_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".idea",
    ".sii",
}
MAX_DEPTH = 3


def print_tree(path: Path, prefix: str = "", depth: int = 0) -> None:
    if depth > MAX_DEPTH:
        return

    entries = sorted(
        [
            entry
            for entry in path.iterdir()
            if not (entry.is_dir() and entry.name in IGNORE_DIRS)
        ],
        key=lambda entry: (entry.is_file(), entry.name.lower()),
    )

    for index, entry in enumerate(entries):
        is_last = index == len(entries) - 1
        branch = "└── " if is_last else "├── "
        print(f"{prefix}{branch}{entry.name}")

        if entry.is_dir() and depth < MAX_DEPTH:
            extension = "    " if is_last else "│   "
            print_tree(entry, prefix + extension, depth + 1)


if __name__ == "__main__":
    print(ROOT.name)
    print_tree(ROOT)
