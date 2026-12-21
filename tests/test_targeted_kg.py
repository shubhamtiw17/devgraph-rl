import pytest

pytest.importorskip("tree_sitter_language_pack")

from src.harness.mutate import MUTANT_BODY, mutate_method
from src.kg.graph import build_kg
from src.kg.test_select import select_tests

SRC = """package a;
public class Calc {
    public int add(int x, int y) {
        return x + y;
    }
    public abstract static class Shape { abstract double area(); }
}
"""


def test_mutate_replaces_only_that_body(tmp_path):
    f = tmp_path / "Calc.java"
    f.write_text(SRC)
    assert mutate_method(f, "add", 3)
    text = f.read_text()
    assert MUTANT_BODY.decode() in text and "return x + y" not in text and "abstract double area();" in text
    assert not mutate_method(f, "add", 99)
    g = tmp_path / "Calc2.java"
    g.write_text(SRC)
    assert not mutate_method(g, "area", 6)


def test_select_tests_nearest_first(tmp_path):
    files = {
        "src/main/java/a/Calc.java": SRC,
        "src/main/java/a/Use.java": "package a; public class Use { int go() { return new Calc().add(1, 2); } }",
        "src/test/java/a/CalcTest.java": """package a;
import org.junit.jupiter.api.Test;
class CalcTest { @Test void direct() { new Calc().add(1, 1); } @Test void viaUse() { new Use().go(); }
  @Test void unrelated() {} }""",
    }
    for rel, s in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(s)
    kg = build_kg(tmp_path)
    (add,) = kg.find_methods("a.Calc#add")
    sel = select_tests(kg, [add], k=20)
    assert [(t.method, t.distance, t.via) for t in sel.tests] == [("direct", 1, "graph"), ("viaUse", 2, "graph")]
    assert [t.method for t in select_tests(kg, [add], k=1).tests] == ["direct"]


def test_jdk_receiver_is_not_linked_by_name(tmp_path):
    files = {
        "src/main/java/a/StopWatch.java": "package a; public class StopWatch { public long getTime() { return 1; } }",
        "src/test/java/a/DateTest.java": """package a;
import java.util.Date;
import org.junit.jupiter.api.Test;
class DateTest { @Test void jdk() { Date d = new Date(); d.getTime(); } }""",
        "src/test/java/a/StopWatchTest.java": """package a;
import org.junit.jupiter.api.Test;
class StopWatchTest { @Test void real() { new StopWatch().getTime(); } }""",
    }
    for rel, s in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(s)
    kg = build_kg(tmp_path)
    (gt,) = kg.find_methods("a.StopWatch#getTime")
    assert [kg.g.nodes[c]["id"] for c in kg.callers(gt)] == ["a.StopWatchTest#real"]
    assert kg.stats.calls_external >= 1
    sel = select_tests(kg, [gt])
    assert [(t.method, t.via) for t in sel.tests] == [("real", "graph")]