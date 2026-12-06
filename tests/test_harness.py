import subprocess
from pathlib import Path

import pytest

from src.data.swe_refactor import Instance
from src.harness import build as hb


def _inst(commit="", jdk=11, cmd="mvn -q package", proj="gson", uid="u1"):
    return Instance.model_validate(dict(
        uniqueId=uid, projectName=proj, type="Extract Method", description="", commitId=commit,
        filePathBefore="A", filePathAfter="A", methodNameBefore="m", classNameBefore="c",
        sourceCodeBeforeRefactoring="", sourceCodeAfterRefactoring="",
        sourceCodeBeforeForWhole="", sourceCodeAfterForWhole="",
        compileCommand=cmd, compileJDK=jdk))


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    g = lambda *a: subprocess.run(["git", *a], cwd=r, check=True, capture_output=True, text=True)  # noqa: E731
    g("init", "-q")
    g("config", "user.email", "t@t"); g("config", "user.name", "t")
    (r / "f.txt").write_text("v1"); g("add", "."); g("commit", "-qm", "one")
    (r / "f.txt").write_text("v2"); g("commit", "-qam", "two")
    head = g("rev-parse", "HEAD").stdout.strip()
    parent = g("rev-parse", "HEAD^").stdout.strip()
    return r, head, parent


def test_commit_for_states(repo):
    r, head, parent = repo
    inst = _inst(commit=head)
    assert hb.commit_for(inst, "after", r) == head
    assert hb.commit_for(inst, "before", r) == parent
    with pytest.raises(ValueError):
        hb.commit_for(inst, "middle", r)


def test_worktree_checks_out_parent(repo, tmp_path):
    r, head, parent = repo
    wt = hb.make_worktree(r, parent, tmp_path / "wt")
    assert (wt / "f.txt").read_text() == "v1"
    wt = hb.make_worktree(r, head, tmp_path / "wt")       # re-create over existing
    assert (wt / "f.txt").read_text() == "v2"
    assert (wt / ".git").read_text() == f"gitdir: /repos/{r.name}/.git/worktrees/wt\n"
    hb.remove_worktree(r, wt)
    assert not wt.exists()


def test_docker_cmd_image_and_mounts(tmp_path, monkeypatch):
    monkeypatch.setattr(hb, "CACHE", tmp_path / "cache")
    cmd = hb.docker_cmd(tmp_path, 8, "mvn package")
    assert "maven:3.9-eclipse-temurin-8" in cmd
    assert cmd[-3:-1] == ["bash", "-lc"] and cmd[-1].endswith("mvn package")
    assert cmd[-1].startswith(hb.PREFLIGHT)
    assert any(c.endswith(":/root/.m2") for c in cmd)
    assert f"{hb.host_path(hb.REPOS)}:/repos" in cmd     # git worktrees resolve in-container
    assert "safe.directory" in cmd[-1]
    assert any(c.endswith(":/harness:ro") for c in cmd)
    assert hb.docker_cmd(tmp_path, 99, "x")[cmd.index("maven:3.9-eclipse-temurin-8")] == hb.IMAGES[17]


def test_smoke_set_one_per_project():
    items = [_inst(uid="b", proj="gson"), _inst(uid="a", proj="gson"), _inst(uid="c", proj="pmd")]
    s = hb.smoke_set(items)
    assert [(i.projectName, i.uniqueId) for i in s] == [("gson", "a"), ("pmd", "c")]


def test_host_path_fixes_home_case(monkeypatch, tmp_path):
    monkeypatch.setattr(hb.Path, "home", classmethod(lambda cls: Path("/Users/shubham")))
    monkeypatch.setattr(hb.Path, "resolve", lambda self: self)
    assert hb.host_path(Path("/Users/Shubham/Documents/x")) == "/Users/shubham/Documents/x"
    assert hb.host_path(Path("/Users/shubham/a")) == "/Users/shubham/a"
    assert hb.host_path(Path("/opt/data")) == "/opt/data"


def test_effective_command_fixes():
    c, f = hb.effective_command(_inst(cmd="mvn package -Dtest='!A,!B"))
    assert c.count("'") == 2 and "failIfNoSpecifiedTests=false" in c and " -B" in c
    assert "closed unbalanced quote" in f
    c, f = hb.effective_command(_inst(cmd="./gradlew clean build"))
    assert "--no-build-cache" in c and f"--init-script {hb.GRADLE_INIT} --continue" in c
    c, f = hb.effective_command(_inst(cmd="mvn -B package"))
    assert c == "mvn -B package -Dmaven.test.failure.ignore=true"


def test_error_excerpt_skips_passing_summaries(tmp_path):
    from src.harness.report import error_excerpt
    log = tmp_path / "x.log"
    log.write_text("[INFO] Tests run: 4, Failures: 0, Errors: 0\n"
                   "[ERROR] Tests run: 3, Failures: 1, Errors: 0 <<< FAILURE!\n"
                   "[ERROR] Re-run Maven using the -X switch\n"
                   "[ERROR] Failed to execute goal compile\n")
    out = error_excerpt(str(log))
    assert out == ["[ERROR] Tests run: 3, Failures: 1, Errors: 0 <<< FAILURE!",
                   "[ERROR] Failed to execute goal compile"]


def test_add_test_excludes_merges_or_adds():
    assert hb.add_test_excludes("mvn p -Dtest='!A' -B", ["B", "*IT"]) == "mvn p -Dtest='!A,!B,!*IT' -B"
    assert hb.add_test_excludes("mvn p", ["X"]) == "mvn p -Dtest='!X'"


def test_project_excludes_applied():
    c, f = hb.effective_command(_inst(proj="pmd", cmd="mvn package"))
    assert "-Dtest='!*IT'" in c and "failIfNoSpecifiedTests=false" in c
    assert any(x.startswith("exclude tests") for x in f)
