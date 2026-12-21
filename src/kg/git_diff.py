from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass
class FileDiff:
    old_path: str | None
    new_path: str | None
    removed: dict[int, str] = field(default_factory=dict)
    old_ranges: list[tuple[int, int]] = field(default_factory=list)


def parse_unified(diff: str) -> list[FileDiff]:
    files: list[FileDiff] = []
    cur: FileDiff | None = None
    old_no = 0
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            cur = FileDiff(None, None)
            files.append(cur)
        elif cur is None:
            continue
        elif line.startswith("--- "):
            p = line[4:].strip()
            cur.old_path = None if p == "/dev/null" else p.removeprefix("a/")
        elif line.startswith("+++ "):
            p = line[4:].strip()
            cur.new_path = None if p == "/dev/null" else p.removeprefix("b/")
        elif (m := _HUNK.match(line)):
            start, count = int(m.group(1)), int(m.group(2) or 1)
            old_no = start
            cur.old_ranges.append((start, start + count - 1) if count else (start, start))
        elif line.startswith("-") and not line.startswith("---"):
            cur.removed[old_no] = line[1:]
            old_no += 1
        elif line.startswith(" "):
            old_no += 1
    return files


def diff_commits(repo: Path, a: str, b: str) -> list[FileDiff]:
    out = subprocess.run(["git", "diff", "-U0", "--no-color", "--no-renames", a, b, "--", "*.java"],
                         cwd=repo, check=True, text=True, capture_output=True).stdout
    return parse_unified(out)