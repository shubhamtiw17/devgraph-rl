from __future__ import annotations

import subprocess
import time
from collections import OrderedDict
from pathlib import Path

from src.harness.build import (CACHE, CONTAINER_REPOS, DEFAULT_JDK, IMAGES, PREFLIGHT, REPOS,
                               RESOURCES, WORK, commit_for, ensure_repo, host_path,
                               make_worktree, remove_worktree)
from src.harness.junit_xml import parse_reports
from src.harness.targeted import TIMEOUT_S, TargetedResult, build_tool, clear_reports, command_for
from src.kg.test_select import Selection
from src.verify.patch import Patch, apply_patch

MAX_SANDBOXES = 3 

COLD_ONLY = {"hibernate-orm"}


def _docker(*args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], text=True, capture_output=True, timeout=timeout)


class WarmSandbox:
    def __init__(self, project: str, repo: Path, commit: str, jdk: int):
        self.project, self.repo, self.commit, self.jdk = project, repo, commit, jdk
        tag = f"{project}-{commit[:10]}"
        self.root = make_worktree(repo, commit, WORK / f"warm-{tag}")
        self.name = f"graft-warm-{tag}"
        self.tool = build_tool(self.root)
        self.runs = 0
        self._start()

    def _start(self) -> None:
        _docker("rm", "-f", self.name)                     # leftover from a crashed run
        for d in (CACHE / "m2", CACHE / "gradle"):
            d.mkdir(parents=True, exist_ok=True)
        p = _docker("run", "-d", "--name", self.name,
                    "-v", f"{host_path(self.root)}:/work",
                    "-v", f"{host_path(REPOS)}:{CONTAINER_REPOS}",
                    "-v", f"{host_path(RESOURCES)}:/harness:ro",
                    "-v", f"{host_path(CACHE / 'm2')}:/root/.m2",
                    "-v", f"{host_path(CACHE / 'gradle')}:/root/.gradle",
                    "-w", "/work", IMAGES.get(self.jdk, IMAGES[DEFAULT_JDK]),
                    "sleep", "infinity")
        if p.returncode != 0:
            raise RuntimeError(f"could not start {self.name}: {p.stderr[-500:]}")
        self.exec(PREFLIGHT + "true")

    def exec(self, command: str, timeout: int = TIMEOUT_S) -> tuple[int, str]:
        try:
            p = _docker("exec", "-w", "/work", self.name, "bash", "-lc", command, timeout=timeout)
            return p.returncode, p.stdout + p.stderr
        except subprocess.TimeoutExpired:
            return 124, "TIMEOUT"

    def close(self) -> None:
        if self.tool == "gradle":
            self.exec("./gradlew --stop >/dev/null 2>&1 || true", timeout=60)
        _docker("rm", "-f", self.name)
        remove_worktree(self.repo, self.root)

    def apply(self, patch: Patch) -> list[str]:
        return apply_patch(self.root, patch)

    def reset(self) -> bool:
        self.exec("git checkout -q -- . && git clean -fdq", timeout=120)
        code, out = self.exec("git status --porcelain", timeout=60)
        return code == 0 and out.strip() == ""

    def _warm_command(self, cmd: str) -> str:
        if self.tool == "gradle":
            return cmd.replace("./gradlew ", "./gradlew --daemon ")
        if self.runs > 0:
            return cmd.replace("mvn -B ", "mvn -B -o ")
        return cmd

    def run(self, sel: Selection, compile_only: bool = False,
            files: list[str] | None = None) -> TargetedResult:
        cmd, _ = command_for(self.root, sel, self.project, compile_only, files)
        clear_reports(self.root)
        t0 = time.time()
        code, out = self.exec(self._warm_command(cmd))
        if code != 0 and self.tool == "maven" and self.runs > 0 and "offline" in out.lower():
            code, out = self.exec(cmd)            
        self.runs += 1
        outcome = parse_reports(self.root, with_passed=True)
        return TargetedResult(code == 0, code, round(time.time() - t0, 1), outcome.total,
                              outcome.failed, outcome.passed_ids, out[-3000:])


class WarmPool:
    def __init__(self, max_size: int = MAX_SANDBOXES):
        self.max_size = max_size
        self._boxes: OrderedDict[tuple[str, str], WarmSandbox] = OrderedDict()

    def get(self, inst, state: str = "before") -> WarmSandbox:
        repo = ensure_repo(inst)
        commit = commit_for(inst, state, repo)
        key = (inst.projectName, commit)
        if key in self._boxes:
            self._boxes.move_to_end(key)
            return self._boxes[key]
        while len(self._boxes) >= self.max_size:
            _, old = self._boxes.popitem(last=False)
            old.close()
        box = WarmSandbox(inst.projectName, repo, commit, inst.compileJDK or DEFAULT_JDK)
        self._boxes[key] = box
        return box

    def close_all(self) -> None:
        while self._boxes:
            _, box = self._boxes.popitem()
            box.close()

    def __enter__(self) -> "WarmPool":
        return self

    def __exit__(self, *exc) -> None:
        self.close_all()