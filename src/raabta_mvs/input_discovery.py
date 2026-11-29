"""List what is attached under /kaggle/input so a notebook can show candidate paths instead of guessing them.

Pipeline position: the settings-validation cell of every notebook. Nothing is selected automatically: the user copies
paths into the settings cell. Read-only.
"""

from __future__ import annotations

from pathlib import Path

INTERESTING_SUFFIXES = (".npy", ".csv", ".jsonl", ".json", ".pt", ".yaml", ".mp4", ".mov")


def describe_attached_inputs(root: str | Path = "/kaggle/input", maximum_depth: int = 4, maximum_folders: int = 200) -> list[dict]:
    """Folders (up to maximum_depth) that directly contain interesting files, with file counts by suffix."""
    root = Path(root)
    if not root.is_dir():
        return []
    found = []
    pending = [(root, 0)]
    while pending and len(found) < maximum_folders:
        folder, depth = pending.pop()
        counts: dict = {}
        subfolders = []
        try:
            for entry in folder.iterdir():
                if entry.is_dir():
                    subfolders.append(entry)
                elif entry.suffix.lower() in INTERESTING_SUFFIXES:
                    counts[entry.suffix.lower()] = counts.get(entry.suffix.lower(), 0) + 1
        except OSError:
            continue
        if counts:
            found.append({"folder": str(folder), "files": counts})
        if depth < maximum_depth and len(subfolders) < 500:
            pending.extend((subfolder, depth + 1) for subfolder in sorted(subfolders, reverse=True))
    return sorted(found, key=lambda item: item["folder"])


def check_paths_exist(paths: dict) -> list[str]:
    """Problems for settings that name paths that do not exist (None values are skipped)."""
    problems = []
    for name, value in paths.items():
        for path in (value if isinstance(value, (list, tuple)) else [value]):
            if path is not None and not Path(path).exists():
                problems.append(f"{name}: {path} does not exist")
    return problems
