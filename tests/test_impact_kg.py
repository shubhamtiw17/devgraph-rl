from types import SimpleNamespace

import pytest

pytest.importorskip("tree_sitter_language_pack")

from src.kg.graph import build_kg  # noqa: E402
from src.kg.impact import predict_impact  # noqa: E402

# ------------------------------------------------------------ prediction on a small repo

REPO = {
    "src/main/java/p/A.java": """
package p;
public class A {
    public int helper(int x) { return x + 1; }
    public int useTwice() { return helper(1) + helper(2); }
    public int other() { return 0; }
}""",
    "src/main/java/p/C.java": """
package p;
public class C { int go(A a) { return a.helper(3); } }""",
    "src/main/java/p/B.java": "package p; public class B { }",
    "src/main/java/p/Sub.java": "package p; public class Sub extends A { @Override public int helper(int x) { return x; } }",
}


@pytest.fixture(scope="module")
def kg(tmp_path_factory):
    root = tmp_path_factory.mktemp("imp")
    for rel, src in REPO.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src)
    return build_kg(root)


def _inst(type_, desc, method="p.A#helper"):
    return SimpleNamespace(type=type_, description=desc, methodNameBefore=method)


def test_move_includes_callers_overrides_and_target(kg):
    imp = predict_impact(kg, _inst("Move Method",
          "Move Method public helper(x int) : int from class p.A to public helper(x int) : int from class p.B"))
    roles = {kg.g.nodes[n]["id"]: r for n, r in imp.methods.items()}
    assert roles == {"p.A#helper": "source", "p.A#useTwice": "caller", "p.C#go": "caller", "p.Sub#helper": "override"}
    assert imp.target_exists and "src/main/java/p/B.java" in imp.files
    assert imp.files == {"src/main/java/p/A.java", "src/main/java/p/C.java", "src/main/java/p/Sub.java",
                         "src/main/java/p/B.java"}


def test_extract_touches_only_source(kg):
    imp = predict_impact(kg, _inst("Extract Method",
          "Extract Method private part() : int extracted from public useTwice() : int in class p.A", "p.A#useTwice"))
    assert {kg.g.nodes[n]["id"] for n in imp.methods} == {"p.A#useTwice"}
    assert imp.files == {"src/main/java/p/A.java"}


def test_inline_marks_target_caller(kg):
    imp = predict_impact(kg, _inst("Inline Method",
          "Inline Method public helper(x int) : int inlined to public useTwice() : int in class p.A"))
    roles = {kg.g.nodes[n]["id"]: r for n, r in imp.methods.items()}
    assert roles["p.A#useTwice"] == "caller" and roles["p.C#go"] == "caller"


def test_impact_narrows_overloads_and_respects_package_visibility(tmp_path):
    files = {
        "src/main/java/p/H.java": ("package p;\npublic class H {\n"
            "    public static boolean is(String a, String b) { return is(1, b); }\n"
            "    static boolean is(int a, String b) { return true; }\n}\n"),
        "src/main/java/q/U.java": "package q;\npublic class U {\n    boolean f() { return p.H.is(\"x\", \"y\"); }\n}\n",
    }
    for k, v in files.items():
        (tmp_path / k).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / k).write_text(v)
    kg = build_kg(tmp_path)
    inst = SimpleNamespace(type="Inline Method", methodNameBefore="p.H#is",
        description="Inline Method package is(a int, b String) : boolean inlined to public is(a String, b String) : boolean in class p.H")
    imp = predict_impact(kg, inst)
    assert len(imp.source_nodes) == 1 and "int" in imp.source_nodes[0]
    assert "src/main/java/q/U.java" not in imp.files      # package-private: not callable from q
