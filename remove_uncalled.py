#!/usr/bin/env python3
"""
Find Python files that are not reachable from the project's known entry points.

Usage (from project root):
    python remove_uncalled.py                 # audit only
    python remove_uncalled.py --quarantine    # move candidates to _unused_quarantine/
    python remove_uncalled.py --delete        # permanently delete candidates

This is deliberately conservative:
- scripts/, tests/, dashboard/server.py and mcp_profile_server.py are entry points.
- imports are followed recursively using Python AST.
- files mentioned in project text/config files are protected.
- data, results, figures, checkpoints, Git history and non-Python artifacts
  are never deleted by this script.
- dynamic imports / plugin loading cannot be proven by static analysis.
"""

from __future__ import annotations

import argparse
import ast
import os
import shutil
from pathlib import Path

EXCLUDED_PARTS = {
    ".git", "__pycache__", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", "_unused_quarantine",
}
ENTRYPOINT_RELATIVE = {
    Path("dashboard/server.py"),
    Path("sipg_rl/dashboard/server.py"),
    Path("sipg_rl/mcp_profile_server.py"),
}
TEXT_SUFFIXES = {
    ".md", ".txt", ".sh", ".toml", ".ini", ".cfg", ".yaml", ".yml",
    ".json", ".html", ".ps1", ".bat",
}


def py_files(root: Path):
    for p in root.rglob("*.py"):
        if not any(part in EXCLUDED_PARTS for part in p.relative_to(root).parts):
            if p.is_file() and not p.is_symlink():
                yield p


def module_name(path: Path, root: Path) -> str:
    rel = path.relative_to(root).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def parse_imports(path: Path):
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, SyntaxError):
        return set()
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                found.add(node.module)
    return found


def module_index(root: Path):
    index = {}
    for p in py_files(root):
        name = module_name(p, root)
        index[name] = p
    return index


def resolve_import(name: str, index: dict[str, Path]):
    # Resolve exact module or the longest importable parent package.
    bits = name.split(".")
    for end in range(len(bits), 0, -1):
        candidate = ".".join(bits[:end])
        if candidate in index:
            return index[candidate]
    return None


def referenced_by_project_text(root: Path, target: Path) -> bool:
    rel = target.relative_to(root).as_posix()
    stem = target.stem
    for f in root.rglob("*"):
        if not f.is_file() or f == target:
            continue
        if any(part in EXCLUDED_PARTS for part in f.relative_to(root).parts):
            continue
        if f.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            content = f.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if rel in content or (stem and stem in content):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.cwd())
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--quarantine", action="store_true")
    mode.add_argument("--delete", action="store_true")
    args = ap.parse_args()

    root = args.root.resolve()
    if not root.is_dir():
        ap.error(f"Not a directory: {root}")

    files = list(py_files(root))
    index = module_index(root)

    # All user-invokable scripts and tests are treated as roots, even if not
    # called by another Python file: they may be launched manually.
    roots = set()
    for p in files:
        rel = p.relative_to(root)
        if (
            any(part in {"scripts", "tests"} for part in rel.parts)
            or len(rel.parts) == 1  # top-level Python scripts may be run manually
            or rel in ENTRYPOINT_RELATIVE
            or p.name == "conftest.py"
        ):
            roots.add(p)

    # Include package modules explicitly imported by the known entry points.
    reachable = set(roots)
    queue = list(roots)
    while queue:
        current = queue.pop()
        for imp in parse_imports(current):
            resolved = resolve_import(imp, index)
            if resolved and resolved not in reachable:
                reachable.add(resolved)
                queue.append(resolved)

    # Candidates must be unreachable and not named/referenced in project docs/config.
    candidates = []
    for p in files:
        rel = p.relative_to(root)
        if p in reachable:
            continue
        if any(part in {"scripts", "tests"} for part in rel.parts):
            continue
        if referenced_by_project_text(root, p):
            continue
        candidates.append(p)

    # Flag the nested package separately; it is a legacy duplicate candidate.
    nested_legacy = root / "sipg_rl" / "sipg_rl"
    if nested_legacy.is_dir():
        print("\nSPECIAL REVIEW: nested package candidate:")
        print(f"  {nested_legacy.relative_to(root)}")
        print("  No main-project imports were found for this nested package.")
        print("  Inspect its contents before removing it; do not assume all copies are redundant.")

    print(f"\nProject root: {root}")
    print(f"Python files scanned: {len(files)}")
    print(f"Entry-point files protected: {len(roots)}")
    print(f"Reachable Python files: {len(reachable)}")
    print(f"Unreferenced Python candidates: {len(candidates)}")

    if not candidates:
        print("\nNo unreferenced Python candidates found.")
        return

    for p in candidates:
        print("  CANDIDATE:", p.relative_to(root))

    if args.quarantine:
        quarantine = root / "_unused_quarantine"
        quarantine.mkdir(exist_ok=True)
        for p in candidates:
            destination = quarantine / p.relative_to(root)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(destination))
        print(f"\nMoved {len(candidates)} candidate(s) to {quarantine}.")
        print("Run your tests before deleting the quarantine.")
    elif args.delete:
        print("\nWARNING: static analysis cannot detect every dynamic import.")
        answer = input("Type DELETE to permanently remove these candidates: ")
        if answer != "DELETE":
            print("Cancelled.")
            return
        for p in candidates:
            p.unlink()
        print(f"\nPermanently deleted {len(candidates)} Python file(s).")
    else:
        print("\nAudit only: nothing was changed.")
        print("Use --quarantine first; run tests before considering --delete.")


if __name__ == "__main__":
    main()
