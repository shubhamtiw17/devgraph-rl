from types import SimpleNamespace

import pytest

pytest.importorskip("tree_sitter_language_pack")

from src.kg.graph import build_kg
from src.verify.patch import Patch
from src.verify.stack import verify

BEFORE = {
    "src/main/java/p/A.java": """package p;
public class A {
    public static int helper(int x) { return x + 1; }
    public int run() { return helper(1) + 2; }
}
""",
    "src/main/java/p/B.java": "package p;\npublic class B {\n}\n",
    "src/main/java/p/C.java": "package p;\npublic class C { int go() { return A.helper(3); } }\n",
}
MOVED = {
    "src/main/java/p/A.java": """package p;
public class A {
    public int run() { return B.helper(1) + 2; }
}
""",
    "src/main/java/p/B.java": "package p;\npublic class B {\n    public static int helper(int x) { return x + 1; }\n}\n",
    "src/main/java/p/C.java": "package p;\npublic class C { int go() { return B.helper(3); } }\n",
}
MOVE_DESC = ("Move Method public helper(x int) : int from class p.A to public helper(x int) : int "
             "from class p.B")


def _repo(tmp_path, files):
    for rel, src in files.items():
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(src)
    return tmp_path


def _inst(type_=MOVE_DESC.split(" public")[0].replace("Move Method", "Move Method"), desc=MOVE_DESC,
          method="p.A#helper"):
    cls = method.rsplit("#", 1)[0].rsplit(".", 1)[-1]
    return SimpleNamespace(type=type_, description=desc, methodNameBefore=method, uniqueId="t1",
                           projectName="p", compileJDK=17, filePathBefore=f"src/main/java/p/{cls}.java")


def test_move_correct_patch_passes(tmp_path):
    wt = _repo(tmp_path, BEFORE)
    kg = build_kg(wt)
    rep = verify(_inst("Move Method"), kg, wt, Patch(MOVED), run_tests=False)
    assert rep.passed, rep.to_dict()
    assert rep.checks["kg"].detail["callers_checked"] == 2


def test_move_missing_caller_update_fails_kg(tmp_path):
    wt = _repo(tmp_path, BEFORE)
    kg = build_kg(wt)
    partial = Patch({k: v for k, v in MOVED.items() if not k.endswith("C.java")})
    rep = verify(_inst("Move Method"), kg, wt, partial, run_tests=False)
    assert rep.first_failure == "kg" and "p.C#go still calls helper" in rep.checks["kg"].reasons[0]


def test_move_not_done_fails_ast(tmp_path):
    wt = _repo(tmp_path, BEFORE)
    kg = build_kg(wt)
    rep = verify(_inst("Move Method"), kg, wt, Patch({}), run_tests=False)
    assert rep.first_failure == "ast" and "helper still in p.A" in rep.checks["ast"].reasons


def test_extract_method(tmp_path):
    wt = _repo(tmp_path, BEFORE)
    kg = build_kg(wt)
    extracted = {"src/main/java/p/A.java": """package p;
public class A {
    public static int helper(int x) { return x + 1; }
    public int run() { return helper(1) + two(); }
    private int two() { return 2; }
}
"""}
    inst = _inst("Extract Method", "Extract Method private two() : int extracted from public run() : int in class p.A",
                 "p.A#run")
    assert verify(inst, kg, wt, Patch(extracted), run_tests=False).passed
    wt2 = _repo(tmp_path / "x", BEFORE)
    assert verify(inst, build_kg(wt2), wt2, Patch({}), run_tests=False).first_failure == "ast"


def test_syntax_error_stops_early(tmp_path):
    wt = _repo(tmp_path, BEFORE)
    kg = build_kg(wt)
    rep = verify(_inst("Move Method"), kg, wt, Patch({"src/main/java/p/A.java": "class A { void f( }"}),
                 run_tests=False)
    assert rep.first_failure == "parse" and "ast" not in rep.checks


def test_move_into_receiver_type_is_not_stale(tmp_path):
    before = {
        "src/main/java/p/Util.java": "package p;\npublic class Util { static void wait(Listener l) {} }\n",
        "src/main/java/p/Listener.java": "package p;\npublic class Listener {\n}\n",
        "src/main/java/p/Old.java": "package p;\npublic class Old {\n    public void waitFor() {}\n}\n",
        "src/main/java/p/User.java": ("package p;\npublic class User {\n"
                                      "    void a() { Old o = new Old(); o.waitFor(); }\n"
                                      "    void b(Listener l) { l.toString(); }\n}\n"),
    }
    after = {
        "src/main/java/p/Old.java": "package p;\npublic class Old {\n}\n",
        "src/main/java/p/Listener.java": "package p;\npublic class Listener {\n    public void waitFor() {}\n}\n",
        "src/main/java/p/User.java": ("package p;\npublic class User {\n"
                                      "    void a() { Listener o = new Listener(); o.waitFor(); }\n"
                                      "    void b(Listener l) { l.toString(); }\n}\n"),
    }
    wt = _repo(tmp_path, before)
    kg = build_kg(wt)
    inst = _inst("Move Method", "Move Method public waitFor() : void from class p.Old to public waitFor() : void "
                 "from class p.Listener", "p.Old#waitFor")
    rep = verify(inst, kg, wt, Patch(after), run_tests=False)
    assert rep.passed, rep.to_dict()


def test_duplicate_source_trees_use_nearest_copy(tmp_path):
    before = {}
    for root in ("android", "main"):
        before[f"{root}/src/p/A.java"] = "package p;\npublic class A {\n    public static int helper(int x) { return x; }\n}\n"
        before[f"{root}/src/p/B.java"] = "package p;\npublic class B {\n}\n"
    moved_a = "package p;\npublic class A {\n}\n"
    moved_b = "package p;\npublic class B {\n    public static int helper(int x) { return x; }\n}\n"
    wt = _repo(tmp_path, before)
    kg = build_kg(wt)
    inst = _inst("Move Method", MOVE_DESC, "p.A#helper")
    inst.filePathBefore = "android/src/p/A.java"
    partial = Patch({"android/src/p/A.java": moved_a, "main/src/p/A.java": moved_a, "main/src/p/B.java": moved_b})
    rep = verify(inst, kg, wt, partial, run_tests=False)
    assert rep.first_failure == "ast" and "helper not found in p.B" in rep.checks["ast"].reasons


def test_duplicate_trees_new_nested_target_only_in_other_copy(tmp_path):
    before = {}
    for root in ("android", "main"):
        before[f"{root}/src/p/A.java"] = "package p;\npublic class A {\n    public static int helper(int x) { return x; }\n}\n"
        before[f"{root}/src/p/T.java"] = "package p;\npublic class T {\n}\n"
    wt = _repo(tmp_path, before)
    kg = build_kg(wt)
    desc = ("Move Method public helper(x int) : int from class p.A to public helper(x int) : int "
            "from class p.T.Inner")
    inst = _inst("Move Method", desc, "p.A#helper")
    inst.filePathBefore = "android/src/p/A.java"
    moved_a = "package p;\npublic class A {\n}\n"
    moved_t = ("package p;\npublic class T {\n    static class Inner {\n"
               "        public static int helper(int x) { return x; }\n    }\n}\n")
    partial = Patch({"android/src/p/A.java": moved_a, "main/src/p/A.java": moved_a, "main/src/p/T.java": moved_t})
    rep = verify(inst, kg, wt, partial, run_tests=False)
    assert rep.first_failure == "ast" and "helper not found in p.T.Inner" in rep.checks["ast"].reasons


def test_inline_into_same_name_overload(tmp_path):
    before = {"src/main/java/p/A.java": ("package p;\npublic class A {\n"
        "    boolean isName(String a) { return isName(a, \"x\"); }\n"
        "    boolean isName(String a, String b) { return a.equals(b); }\n}\n")}
    wt = _repo(tmp_path, before)
    kg = build_kg(wt)
    desc = ("Inline Method private isName(a String, b String) : boolean inlined to "
            "package isName(a String) : boolean in class p.A")
    inst = _inst("Inline Method", desc, "p.A#isName")
    after = "package p;\npublic class A {\n    boolean isName(String a) { return a.equals(\"x\"); }\n}\n"
    rep = verify(inst, kg, wt, Patch({"src/main/java/p/A.java": after}), run_tests=False)
    assert rep.checks["ast"].ok, rep.checks["ast"].reasons
