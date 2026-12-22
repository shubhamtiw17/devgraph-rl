from src.harness import warm
from src.harness.warm import WarmPool, WarmSandbox


def _box(tool: str, runs: int = 0) -> WarmSandbox:
    b = WarmSandbox.__new__(WarmSandbox)
    b.tool, b.runs = tool, runs
    return b


def test_gradle_uses_daemon():
    cmd = "./gradlew -p core test --tests 'a.B.c' ; ./gradlew -p api test"
    out = _box("gradle")._warm_command(cmd)
    assert out.count("./gradlew --daemon ") == 2


def test_maven_offline_only_after_first_run():
    cmd = "mvn -B -q -pl core -am test -Dtest='B#c'"
    assert _box("maven", 0)._warm_command(cmd) == cmd
    assert "mvn -B -o -q" in _box("maven", 1)._warm_command(cmd)


def test_pool_evicts_least_recently_used(monkeypatch):
    closed = []

    class Fake:
        def __init__(self, project, repo, commit, jdk):
            self.key = (project, commit)

        def close(self):
            closed.append(self.key)

    monkeypatch.setattr(warm, "WarmSandbox", Fake)
    monkeypatch.setattr(warm, "ensure_repo", lambda inst: inst.projectName)
    monkeypatch.setattr(warm, "commit_for", lambda inst, state, repo: inst.c)

    class I:
        def __init__(self, p, c):
            self.projectName, self.c, self.compileJDK = p, c, 17

    pool = WarmPool(max_size=2)
    a, b, c = I("a", "1"), I("b", "2"), I("c", "3")
    pool.get(a); pool.get(b); pool.get(a)      # a is now most recent
    pool.get(c)                                # evicts b
    assert closed == [("b", "2")]
    pool.close_all()
    assert set(closed) == {("b", "2"), ("a", "1"), ("c", "3")}