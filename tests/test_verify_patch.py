import subprocess

from src.verify.patch import Patch, apply_patch, developer_patch


def test_apply_and_delete(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a/Old.java").write_text("class Old {}")
    probs = apply_patch(tmp_path, Patch({"a/New.java": "class New {}", "a/Old.java": None, "../evil": "x"}))
    assert (tmp_path / "a/New.java").read_text() == "class New {}"
    assert not (tmp_path / "a/Old.java").exists()
    assert probs == ["path outside repo: ../evil"]


def test_developer_patch(tmp_path):
    g = lambda *a: subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True, text=True)
    g("init", "-q"); g("config", "user.email", "t@t"); g("config", "user.name", "t")
    (tmp_path / "A.java").write_text("class A {}")
    (tmp_path / "B.java").write_text("class B {}")
    (tmp_path / "x.txt").write_text("1")
    g("add", "."); g("commit", "-qm", "1")
    (tmp_path / "A.java").write_text("class A { int x; }")
    (tmp_path / "B.java").unlink()
    (tmp_path / "C.java").write_text("class C {}")
    (tmp_path / "x.txt").write_text("2")
    g("add", "-A"); g("commit", "-qm", "2")
    p = developer_patch(tmp_path, "HEAD^", "HEAD")
    assert p.files == {"A.java": "class A { int x; }", "B.java": None, "C.java": "class C {}"}
    assert set(p.without("B.java").files) == {"A.java", "C.java"}