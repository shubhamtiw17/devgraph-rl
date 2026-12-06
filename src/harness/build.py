"""Build harness: check out an SWE-Refactor instance and run its build in Docker.

    python -m src.harness.build --id <uniqueId> --state after
    python -m src.harness.build --smoke            # one instance per project, 'after' state

Layout (all under data/, git-ignored):
    data/repos/<project>/        one partial clone per project (shared history)
    data/work/<uniqueId>-<state>/ disposable git worktree for one build
    data/logs/<uniqueId>-<state>.log
    data/cache/{m2,gradle}/      dependency caches shared by all builds
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from src.data.swe_refactor import Instance, load
from src.harness.junit_xml import parse_reports

DATA = Path("data")
REPOS, WORK, LOGS, CACHE = DATA / "repos", DATA / "work", DATA / "logs", DATA / "cache"
RESULTS = DATA / "harness_results.jsonl"

# Official Maven images ship Temurin JDKs for arm64 and amd64. Gradle projects
# use their own ./gradlew wrapper, which only needs a JDK.
IMAGES = {8: "maven:3.9-eclipse-temurin-8", 11: "maven:3.9-eclipse-temurin-11",
          17: "maven:3.9-eclipse-temurin-17", 21: "maven:3.9-eclipse-temurin-21"}
DEFAULT_JDK = 17
CONTAINER_REPOS = "/repos"
RESOURCES = Path(__file__).parent / "resources"
GRADLE_INIT = "/harness/ignore-test-failures.gradle"
TIMEOUT_S = 60 * 60


@dataclass
class BuildResult:
    uniqueId: str
    project: str
    state: str
    commit: str
    jdk: int
    ok: bool                    # compiled and the test phase ran to the end
    exit_code: int
    seconds: float
    log: str
    fixes: list[str] | None = None
    tests_total: int = 0
    tests_skipped: int = 0
    failed_tests: list[str] | None = None


def run(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, check=check, text=True, capture_output=True)


def ensure_repo(inst: Instance) -> Path:
    """Partial clone (no file contents until needed) once per project."""
    path = REPOS / inst.projectName
    if not (path / ".git").exists() and not (path / "HEAD").exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--filter=blob:none", "--no-checkout", inst.repo_url, str(path)])
    return path


def commit_for(inst: Instance, state: str, repo: Path) -> str:
    if state == "after":
        ref = inst.commitId
    elif state == "before":
        ref = f"{inst.commitId}^"
    else:
        raise ValueError(f"state must be 'before' or 'after', got {state!r}")
    if run(["git", "cat-file", "-e", f"{inst.commitId}^{{commit}}"], cwd=repo, check=False).returncode:
        run(["git", "fetch", "origin", inst.commitId], cwd=repo)
    return run(["git", "rev-parse", ref], cwd=repo).stdout.strip()


def make_worktree(repo: Path, commit: str, dest: Path) -> Path:
    # host_path(): git writes these paths into .git pointer files, which must match the
    # case-sensitive mount inside the container.
    remove_worktree(repo, dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    run(["git", "worktree", "add", "--detach", host_path(dest), commit], cwd=host_path(repo))
    # Point the worktree at the container-side copy of the repo (mounted at /repos),
    # independent of how the host spells its home directory.
    gitfile = dest / ".git"
    name = gitfile.read_text().strip().rsplit("/.git/worktrees/", 1)[1]
    gitfile.write_text(f"gitdir: {CONTAINER_REPOS}/{repo.name}/.git/worktrees/{name}\n")
    return dest


def remove_worktree(repo: Path, dest: Path) -> None:
    shutil.rmtree(dest, ignore_errors=True)
    run(["git", "worktree", "prune"], cwd=host_path(repo), check=False)


def host_path(p: Path) -> str:
    """Absolute path with the home prefix in its true case.

    macOS paths are case-insensitive but Docker VMs (Colima, Lima) are not:
    /Users/Shubham/... is an empty, auto-created dir if the real home is /Users/shubham.
    """
    s = str(p.resolve())
    home = str(Path.home())
    if s.lower().startswith(home.lower()) and not s.startswith(home):
        s = home + s[len(home):]
    return s


PREFLIGHT = ("git config --global --add safe.directory '*' 2>/dev/null; "
             'echo "[harness] /work entries: $(ls -A /work | wc -l)"; '
             'ls /work | head -20 | sed "s/^/[harness]   /"; ')


def docker_cmd(workdir: Path, jdk: int, command: str) -> list[str]:
    for d in (CACHE / "m2", CACHE / "gradle", REPOS):
        d.mkdir(parents=True, exist_ok=True)
    return [
        "docker", "run", "--rm",
        "-v", f"{host_path(workdir)}:/work",
        # worktree .git files point at /repos/<project>/.git/worktrees/<name>
        "-v", f"{host_path(REPOS)}:{CONTAINER_REPOS}",
        "-v", f"{host_path(RESOURCES)}:/harness:ro",
        "-v", f"{host_path(CACHE / 'm2')}:/root/.m2",
        "-v", f"{host_path(CACHE / 'gradle')}:/root/.gradle",
        "-w", "/work",
        IMAGES.get(jdk, IMAGES[DEFAULT_JDK]),
        "bash", "-lc", PREFLIGHT + command,
    ]


# Per-project extra arguments, appended after the generic fixes. Fill only from logs.
PROJECT_EXTRA: dict[str, str] = {
    "checkstyle": "-Djava.awt.headless=true",   # GUI tests need no display
    "junit5": "-x spotlessCheck",               # formatter plugin crashes fingerprinting its config
}

# Tests that cannot pass in a root, headless, history-less container. Applied
# identically to every system evaluated; each entry cites the failure it avoids.
PROJECT_TEST_EXCLUDES: dict[str, list[str]] = {
    # needs git history / a display
    "checkstyle": ["CommitValidationTest", "TreeTableTest", "MainFrameTest",
                   "MainTest#testExistingTargetFileButWithoutReadAccess"],   # root reads anything
    # root ignores read-only permissions
    "commons-io": ["FileUtilsTest#testForceDeleteReadOnlyFile",
                   "FileUtilsDeleteDirectoryLinuxTest#testThrowsOnNullList+testThrowsOnCannotDeleteFile",
                   "FileUtilsCleanDirectoryTest#testThrowsOnNullList+testThrowsOnCannotDeleteFile",
                   "FileFilterTest#testCanRead+testCanWrite"],
    # integration tests need a packaged PMD distribution
    "pmd": ["*IT"],
}


def add_test_excludes(cmd: str, excludes: list[str]) -> str:
    """Merge '!X' patterns into an existing -Dtest='...' or add a new one."""
    pats = ",".join(f"!{e}" for e in excludes)
    for q in ("'", '"'):
        key = f"-Dtest={q}"
        if key in cmd:
            start = cmd.index(key) + len(key)
            end = cmd.index(q, start)
            return cmd[:end] + "," + pats + cmd[end:]
    return cmd + f" -Dtest='{pats}'"


def effective_command(inst: Instance) -> tuple[str, list[str]]:
    """Dataset command plus documented, minimal fixes. Returns (command, fixes applied)."""
    cmd, fixes = inst.compileCommand.strip(), []
    if cmd.count("'") % 2:
        cmd += "'"
        fixes.append("closed unbalanced quote")
    is_mvn = cmd.startswith(("mvn", "./mvnw"))
    is_gradle = cmd.startswith(("./gradlew", "gradle"))
    if is_mvn and "-Dtest=" in cmd and "failIfNoSpecifiedTests" not in cmd:
        cmd += " -Dsurefire.failIfNoSpecifiedTests=false"
        fixes.append("allow -Dtest patterns that match nothing")
    if is_mvn and "maven.test.failure.ignore" not in cmd:
        cmd += " -Dmaven.test.failure.ignore=true"
        fixes.append("record test failures instead of stopping")
    if is_gradle and GRADLE_INIT not in cmd:
        cmd += f" --init-script {GRADLE_INIT} --continue"
        fixes.append("record test failures instead of stopping")
    if is_mvn and " -B" not in cmd:
        cmd += " -B"
        fixes.append("maven batch mode")
    if is_gradle and "--no-build-cache" not in cmd:
        cmd += " --no-build-cache"
        fixes.append("disable remote gradle build cache")
    if (ex := PROJECT_TEST_EXCLUDES.get(inst.projectName)) and is_mvn:
        cmd = add_test_excludes(cmd, ex)
        if "failIfNoSpecifiedTests" not in cmd:
            cmd += " -Dsurefire.failIfNoSpecifiedTests=false"
        fixes.append(f"exclude tests: {ex}")
    if extra := PROJECT_EXTRA.get(inst.projectName):
        cmd += " " + extra
        fixes.append(f"project extra: {extra}")
    return cmd, fixes


def build(inst: Instance, state: str = "after", keep: bool = False) -> BuildResult:
    repo = ensure_repo(inst)
    commit = commit_for(inst, state, repo)
    tag = f"{inst.uniqueId}-{state}"
    wt = make_worktree(repo, commit, WORK / tag)
    jdk = inst.compileJDK or DEFAULT_JDK
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{tag}.log"
    t0 = time.time()
    try:
        command, fixes = effective_command(inst)
        p = subprocess.run(docker_cmd(wt, jdk, command), text=True,
                           capture_output=True, timeout=TIMEOUT_S)
        code, out = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        command, fixes = effective_command(inst)
        code, out = 124, f"TIMEOUT after {TIMEOUT_S}s\n{e.stdout or ''}{e.stderr or ''}"
    outcome = parse_reports(wt)
    log.write_text(f"$ {command}\n# dataset: {inst.compileCommand}\n# fixes: {fixes}\n\n{out}")
    if not keep:
        remove_worktree(repo, wt)
    res = BuildResult(inst.uniqueId, inst.projectName, state, commit, jdk,
                      code == 0, code, round(time.time() - t0, 1), str(log), fixes,
                      outcome.total, outcome.skipped, sorted(outcome.failed))
    with RESULTS.open("a") as f:
        f.write(json.dumps(asdict(res)) + "\n")
    return res


def smoke_set(items: list[Instance]) -> list[Instance]:
    """First instance (by uniqueId) of each project: a cheap end-to-end check."""
    seen: dict[str, Instance] = {}
    for i in sorted(items, key=lambda x: x.uniqueId):
        seen.setdefault(i.projectName, i)
    return [seen[p] for p in sorted(seen)]


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--id")
    g.add_argument("--smoke", action="store_true")
    ap.add_argument("--state", default="after", choices=["before", "after"])
    ap.add_argument("--project", help="with --smoke: only this project")
    ap.add_argument("--failed", action="store_true", help="with --smoke: only projects whose last build failed")
    ap.add_argument("--keep", action="store_true", help="keep the worktree for inspection")
    a = ap.parse_args()

    items = load()
    if a.id:
        todo = [i for i in items if i.uniqueId == a.id]
        if not todo:
            raise SystemExit(f"unknown id {a.id}")
    else:
        todo = smoke_set(items)
        if a.project:
            todo = [i for i in todo if i.projectName == a.project]
        if a.failed and RESULTS.exists():
            last = {}
            for line in RESULTS.open():
                r = json.loads(line)
                last[r["project"]] = r["ok"]
            todo = [i for i in todo if last.get(i.projectName) is False]
    for inst in todo:
        print(f"-> {inst.projectName:28s} JDK {inst.compileJDK}  {inst.uniqueId[:20]}...", flush=True)
        r = build(inst, a.state, a.keep)
        nf = len(r.failed_tests or [])
        print(f"   {'PASS' if r.ok else 'FAIL'}  exit={r.exit_code}  {r.seconds}s  "
              f"tests={r.tests_total} failed={nf}  log={r.log}", flush=True)


if __name__ == "__main__":
    main()
