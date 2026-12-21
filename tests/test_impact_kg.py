from types import SimpleNamespace

import pytest

pytest.importorskip("tree_sitter_language_pack")

from src.kg.graph import build_kg  # noqa: E402
from src.kg.impact import predict_impact  # noqa: E402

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