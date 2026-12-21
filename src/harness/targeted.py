from __future__ import annotations

import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.harness.build import GRADLE_INIT, PROJECT_EXTRA, docker_cmd
from src.harness.junit_xml import parse_reports
from src.kg.test_select import Selection

MAVEN_SKIPS = (
    "-Drat.skip=true -Dcheckstyle.skip=true -Dpmd.skip=true -Dcpd.skip=true -Dspotbugs.skip=true "
    "-Denforcer.skip=true -Djacoco.skip=true -Dmaven.javadoc.skip=true -Dlicense.skip=true "
    "-Dspotless.check.skip=true -Danimal.sniffer.skip=true -Djapicmp.skip=true -Drevapi.skip=true "
    "-Dmaven.source.skip=true -DfailIfNoTests=false -Dsurefire.failIfNoSpecifiedTests=false "
    "-Dmaven.test.failure.ignore=true"
)
# Style/doc tasks are disabled by a mounted init script (only if they exist).
GRADLE_SKIPS = "--init-script /harness/targeted-skips.gradle"
TIMEOUT_S = 30 * 60
REPORT_DIRS = ("surefire-reports", "failsafe-reports", "test-results")


def build_tool(root: Path) -> str:
    if (root / "gradlew").exists() or (root / "build.gradle").exists() or (root / "build.gradle.kts").exists():
        return "gradle"
    return "maven"


def module_of(root: Path, rel_file: str, tool: str) -> str:
    names = ("pom.xml",) if tool == "maven" else ("build.gradle", "build.gradle.kts")
    d = (root / rel_file).parent
    while True:
        if any((d / n).exists() for n in names):
            rel = d.relative_to(root).as_posix()
            return "" if rel == "." else rel
        if d == root or d == d.parent:
            return ""
        d = d.parent


_MODULE_RX = re.compile(r"<module>\s*([^<\s]+)\s*</module>")


def maven_reactor(root: Path, module: str) -> tuple[str, str]:
    if not module:
        return "", ""
    cur = root / module
    best = cur
    d = cur.parent
    while True:
        pom = d / "pom.xml"
        if not pom.exists():
            break
        listed = {(d / m).resolve() for m in _MODULE_RX.findall(pom.read_text(errors="replace"))}
        if best.resolve() not in listed and cur.resolve() not in listed:
            break
        cur = d
        if d == root:
            break
        d = d.parent
    reactor = cur.relative_to(root).as_posix()
    reactor = "" if reactor == "." else reactor
    rel = (root / module).relative_to(root / reactor if reactor else root).as_posix()
    return reactor, ("" if rel == "." else rel)


def command_for(root: Path, sel: Selection, project: str, compile_only: bool = False,
                files: list[str] | None = None) -> tuple[str, list[str]]:
    tool = build_tool(root)
    paths = files if compile_only else list(sel.by_file)
    modules = sorted({module_of(root, f, tool) for f in paths})
    parts = []
    if tool == "maven":
        by_reactor: dict[str, list[str]] = {}
        for m in modules:
            reactor, rel = maven_reactor(root, m)
            by_reactor.setdefault(reactor, []).append(rel)
        patt = ""
        if not compile_only:
            by_class: dict[str, list[str]] = {}
            for t in sel.tests:
                by_class.setdefault(t.class_fqn.rsplit(".", 1)[-1], []).append(t.method)
            patt = ",".join(f"{c}#{'+'.join(sorted(set(ms)))}" for c, ms in sorted(by_class.items()))
        for reactor, rels in sorted(by_reactor.items()):
            f = f"-f {reactor}/pom.xml " if reactor else ""
            pl = ",".join(r for r in rels if r)
            goal = "test-compile" if compile_only else f"test -Dtest='{patt}'"
            parts.append(f"mvn -B -q {f}{'-pl ' + pl + ' -am ' if pl else ''}{goal} {MAVEN_SKIPS}")
    else:
        flt = "" if compile_only else " ".join(f"--tests '{t.class_fqn}.{t.method}'" for t in sel.tests)
        task = "testClasses" if compile_only else "test"
        for m in modules:                       # -p: no project-name mapping needed
            where = f"-p {m} " if m else ""
            parts.append(f"./gradlew {where}{task} {flt} --no-build-cache --init-script {GRADLE_INIT} "
                         f"--continue {GRADLE_SKIPS}".replace("  ", " "))
    extra = PROJECT_EXTRA.get(project)
    if extra and tool == "maven":
        parts = [c if extra in c else f"{c} {extra}" for c in parts]
    return " && ".join(parts) if compile_only else " ; ".join(parts), modules


@dataclass
class TargetedResult:
    ok: bool 
    exit_code: int
    seconds: float
    total: int = 0
    failed: set[str] = field(default_factory=set)
    passed_ids: set[str] = field(default_factory=set)
    log_tail: str = ""


def clear_reports(root: Path) -> None:
    for name in REPORT_DIRS:
        for d in root.rglob(name):
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)


def run_targeted(root: Path, sel: Selection, project: str, jdk: int, compile_only: bool = False,
                 files: list[str] | None = None) -> TargetedResult:
    cmd, _ = command_for(root, sel, project, compile_only, files)
    clear_reports(root)
    t0 = time.time()
    try:
        p = subprocess.run(docker_cmd(root, jdk, cmd), text=True, capture_output=True, timeout=TIMEOUT_S)
        code, out = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        code, out = 124, "TIMEOUT"
    outcome = parse_reports(root, with_passed=True)
    return TargetedResult(code == 0, code, round(time.time() - t0, 1), outcome.total,
                          outcome.failed, outcome.passed_ids, out[-3000:])