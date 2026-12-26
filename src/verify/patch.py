from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Patch:
    files: dict[str, str | None] = field(default_factory=dict)

    def without(self, path: str) -> "Patch":
        return Patch({p: c for p, c in self.files.items() if p != path})


def apply_patch(root: Path, patch: Patch) -> list[str]:
    problems = []
    base = root.resolve()
    for rel, content in patch.files.items():
        target = (root / rel).resolve()
        if base not in target.parents:
            problems.append(f"path outside repo: {rel}")
            continue
        if content is None:
            if target.exists():
                target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
    return problems


def developer_patch(repo: Path, before: str, after: str, java_only: bool = True) -> Patch:
    spec = ["--", "*.java"] if java_only else []
    out = subprocess.run(["git", "diff", "--name-status", "--no-renames", before, after, *spec],
                         cwd=repo, check=True, text=True, capture_output=True).stdout
    files: dict[str, str | None] = {}
    for line in out.splitlines():
        status, path = line.split("\t", 1)
        if status.startswith("D"):
            files[path] = None
        else:
            files[path] = subprocess.run(["git", "show", f"{after}:{path}"], cwd=repo, check=True,
                                         text=True, capture_output=True).stdout
    return Patch(files)