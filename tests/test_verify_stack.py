from types import SimpleNamespace

import pytest

pytest.importorskip("tree_sitter_language_pack")

from src.kg.graph import build_kg  # noqa: E402
from src.verify.patch import Patch  # noqa: E402
from src.verify.stack import verify  # noqa: E402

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
    # guava-style: the same classes in android/ and main/; the task is about the android copy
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
    # the android target is left out; only the main copy is patched -> must fail
    partial = Patch({"android/src/p/A.java": moved_a, "main/src/p/A.java": moved_a, "main/src/p/B.java": moved_b})
    rep = verify(inst, kg, wt, partial, run_tests=False)
    assert rep.first_failure == "ast" and "helper not found in p.B" in rep.checks["ast"].reasons


def test_duplicate_trees_new_nested_target_only_in_other_copy(tmp_path):
    # move into a nested class that the patch creates; the android copy is left out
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
    # pmd-style: isName(a, b) is inlined into its overload isName(a)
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


def test_deps_flags_moved_method_using_old_helper(tmp_path):
    before = {
        "src/main/java/p/A.java": ("package p;\npublic class A {\n    private int base = 1;\n"
            "    public int helper(int x) { return x + twice(x); }\n"
            "    int twice(int x) { return 2 * x; }\n}\n"),
        "src/main/java/p/C.java": "package p;\npublic class C {\n}\n",
    }
    wt = _repo(tmp_path, before)
    kg = build_kg(wt)
    desc = "Move Method public helper(x int) : int from class p.A to public helper(x int) : int from class p.C"
    inst = _inst("Move Method", desc, "p.A#helper")
    a_after = ("package p;\npublic class A {\n    private int base = 1;\n"
               "    int twice(int x) { return 2 * x; }\n}\n")
    bad_c = "package p;\npublic class C {\n    public int helper(int x) { return x + twice(x) + base; }\n}\n"
    rep = verify(inst, kg, wt, Patch({"src/main/java/p/A.java": a_after, "src/main/java/p/C.java": bad_c}),
                 run_tests=False)
    assert not rep.checks["deps"].ok
    joined = " ".join(rep.checks["deps"].reasons)
    assert "twice()" in joined and "field base" in joined


def test_deps_accepts_self_contained_move(tmp_path):
    before = {
        "src/main/java/p/A.java": "package p;\npublic class A {\n    public static int helper(int x) { return x + 1; }\n}\n",
        "src/main/java/p/C.java": "package p;\npublic class C {\n}\n",
    }
    wt = _repo(tmp_path, before)
    kg = build_kg(wt)
    desc = "Move Method public helper(x int) : int from class p.A to public helper(x int) : int from class p.C"
    inst = _inst("Move Method", desc, "p.A#helper")
    good_c = "package p;\npublic class C {\n    public static int helper(int x) { return x + 1; }\n}\n"
    rep = verify(inst, kg, wt, Patch({"src/main/java/p/A.java": "package p;\npublic class A {\n}\n",
                                      "src/main/java/p/C.java": good_c}), run_tests=False)
    assert rep.checks["deps"].ok, rep.checks["deps"].reasons


def test_deps_allows_enum_members_and_static_imports(tmp_path):
    before = {
        "src/main/java/p/A.java": ("package p;\npublic class A {\n"
            "    public static String label(E e) { return e.name(); }\n}\n"),
        "src/main/java/p/E.java": "package p;\nimport static java.util.Objects.requireNonNull;\npublic enum E {\n    X;\n}\n",
    }
    wt = _repo(tmp_path, before)
    kg = build_kg(wt)
    desc = "Move Method public label(e E) : String from class p.A to public label() : String from class p.E"
    inst = _inst("Move Method", desc, "p.A#label")
    e_after = ("package p;\nimport static java.util.Objects.requireNonNull;\npublic enum E {\n    X;\n"
               "    public String label() { return requireNonNull(name()); }\n}\n")
    rep = verify(inst, kg, wt, Patch({"src/main/java/p/A.java": "package p;\npublic class A {\n}\n",
                                      "src/main/java/p/E.java": e_after}), run_tests=False)
    assert rep.checks["deps"].ok, rep.checks["deps"].reasons


def test_imports_flags_new_unimported_repo_type(tmp_path):
    before = {
        "src/main/java/p/A.java": "package p;\npublic class A {\n    public static int helper(int x) { return x + 1; }\n}\n",
        "src/main/java/q/U.java": "package q;\nimport p.A;\npublic class U {\n    int f() { return A.helper(1); }\n}\n",
        "src/main/java/r/Calc.java": "package r;\npublic class Calc {\n}\n",
    }
    wt = _repo(tmp_path, before)
    kg = build_kg(wt)
    desc = "Move Method public helper(x int) : int from class p.A to public helper(x int) : int from class r.Calc"
    inst = _inst("Move Method", desc, "p.A#helper")
    c_after = "package r;\npublic class Calc {\n    public static int helper(int x) { return x + 1; }\n}\n"
    u_no_import = "package q;\nimport p.A;\npublic class U {\n    int f() { return Calc.helper(1); }\n}\n"
    patch = {"src/main/java/p/A.java": "package p;\npublic class A {\n}\n",
             "src/main/java/r/Calc.java": c_after, "src/main/java/q/U.java": u_no_import}
    rep = verify(inst, kg, wt, Patch(dict(patch)), run_tests=False)
    assert not rep.checks["imports"].ok and "U.java uses Calc" in rep.checks["imports"].reasons[0]


# ---- week 4: graph sub-goals (reward C) ------------------------------------------------
def test_subgoals_move_as_copy():
    """Round-1 failure mode: method added to the target but not removed from the source."""
    from types import SimpleNamespace as NS
    from src.kg.java_parser import parse_java
    from src.verify.stack import Check, Report, subgoals
    before = {"A.java": parse_java("package p; class A { void f() {} } class B { }", "A.java")}
    copy = {"A.java": parse_java("package p; class A { void f() {} } class B { void f() {} }", "A.java")}
    moved = {"A.java": parse_java("package p; class A { } class B { void f() {} }", "A.java")}
    inst = NS(type="Move Method", methodNameBefore="p.A#f")
    imp = NS(target=NS(target_class="p.B", target_method=None, new_name=None))
    rep = Report({k: Check(True) for k in ("kg", "deps", "imports")})
    g_copy, g_moved = dict(subgoals(inst, imp, before, copy, rep)), dict(subgoals(inst, imp, before, moved, rep))
    assert g_copy["present in target"] and not g_copy["removed from source"]
    assert all(g_moved.values())

