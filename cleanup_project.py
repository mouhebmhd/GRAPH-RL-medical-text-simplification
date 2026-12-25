#!/usr/bin/env python3
"""
Conservative cleanup for GRAPH-RL-medical-text-simplification.

Default: audit only (dry run).
Apply:   python cleanup_project.py --apply

Only disposable caches and temporary/editor files are removed.
Research data, source code, tests, checkpoints, Git history, and evaluation
outputs are never deleted automatically.

Run this script from anywhere; by default it cleans the directory containing
this script. You can specify another project directory:
    python cleanup_project.py --root "D:/GRAPH-RL-medical-text-simplification"
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime
from pathlib import Path

SAFE_DIR_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".cache",
    ".ipynb_checkpoints",
}

SAFE_FILE_NAMES = {
    ".DS_Store",
    "Thumbs.db",
    "desktop.ini",
}

SAFE_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".tmp",
    ".temp",
    ".swp",
    ".swo",
    ".bak",
    ".orig",
}

# These are valuable research artifacts in this project. The script reports
# them for manual review but NEVER removes them.
REVIEW_DIRS = {
    "eval", "eval_r3", "eval_full", "eval_llm", "eval_profile",
    "eval_graph_cot_sample", "runs", "results", "figures", "fig_data",
}

REVIEW_SUFFIXES = {".pt", ".pth", ".ckpt", ".jsonl", ".csv", ".png", ".pdf"}

PROTECTED_DIRS = {
    ".git", "sipg_rl", "scripts", "tests", "data", "dashboard",
}


def is_inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def collect_safe_junk(root: Path) -> list[Path]:
    """Find only clearly disposable cache/temp items; do not follow symlinks."""
    found: list[Path] = []

    for current, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current)

        # Never traverse Git internals or a previous quarantine.
        dirnames[:] = [
            d for d in dirnames
            if d != ".git" and d != "_cleanup_quarantine"
        ]

        for dirname in list(dirnames):
            candidate = current_path / dirname
            if dirname in SAFE_DIR_NAMES:
                found.append(candidate)
                dirnames.remove(dirname)

        for filename in filenames:
            candidate = current_path / filename

            # Symlinks are intentionally left untouched.
            if candidate.is_symlink():
                continue

            if (
                filename in SAFE_FILE_NAMES
                or candidate.suffix.lower() in SAFE_SUFFIXES
                or filename.endswith("~")
            ):
                found.append(candidate)

    # Remove nested duplicates (e.g. a cache directory and files inside it).
    unique: list[Path] = []
    for path in sorted(found, key=lambda p: (len(p.parts), str(p))):
        if not any(is_inside(path, parent) for parent in unique):
            unique.append(path)
    return unique


def collect_review_items(root: Path) -> list[Path]:
    """List experiment outputs/checkpoints for human review, without deleting."""
    items: list[Path] = []
    for current, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current)
        dirnames[:] = [
            d for d in dirnames
            if d != ".git" and d != "_cleanup_quarantine"
        ]

        for dirname in dirnames:
            if dirname in REVIEW_DIRS:
                items.append(current_path / dirname)

        for filename in filenames:
            p = current_path / filename
            if p.is_symlink():
                continue
            if p.suffix.lower() in REVIEW_SUFFIXES:
                items.append(p)

    return sorted(set(items), key=lambda p: str(p).lower())


def remove_path(path: Path) -> None:
    if path.is_symlink():
        return
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description="Safely clean the SIPG-RL project.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Project root (default: directory containing this script).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually delete safe cache/temp files. Without this flag, audit only.",
    )
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Project directory does not exist: {root}")

    junk = collect_safe_junk(root)
    review = collect_review_items(root)

    print(f"\nProject: {root}")
    print(f"Mode: {'APPLY — safe junk will be deleted' if args.apply else 'DRY RUN — nothing will be deleted'}")
    print(f"\nDisposable cache/temp items: {len(junk)}")

    for path in junk:
        print(f"  {'DELETE' if args.apply else 'WOULD DELETE'}  {path.relative_to(root)}")

    if args.apply:
        errors = []
        for path in junk:
            try:
                remove_path(path)
            except Exception as exc:
                errors.append({"path": str(path), "error": str(exc)})
                print(f"  ERROR  {path}: {exc}")
    else:
        errors = []

    print(f"\nResearch artifacts requiring manual review: {len(review)}")
    for path in review:
        try:
            label = path.relative_to(root)
        except ValueError:
            label = path
        print(f"  REVIEW  {label}")

    report = {
        "project_root": str(root),
        "created_at": datetime.now().astimezone().isoformat(),
        "mode": "apply" if args.apply else "dry-run",
        "safe_junk_found": [str(p.relative_to(root)) for p in junk],
        "review_items": [str(p.relative_to(root)) for p in review],
        "errors": errors,
        "note": (
            "Only cache and temporary files are eligible for automatic deletion. "
            "Research outputs, datasets, checkpoints, source files and Git history "
            "are deliberately preserved."
        ),
    }

    report_path = root / "cleanup_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nReport written to: {report_path}")

    if not args.apply:
        print("\nNothing was changed. Inspect the report, then run with --apply to clean safe junk.")
    else:
        print("\nCleanup complete. Source code, datasets, tests, checkpoints and research outputs were preserved.")

    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
