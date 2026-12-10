import pytest

pytest.importorskip("tree_sitter_language_pack")

from src.kg.graph import build_kg, java_files  # noqa: E402

FILES = {
    "src/main/java/a/Base.java": """
package a;
public abstract class Base {
    protected Helper helper = new Helper();
    public abstract int size();
    protected void log(String s) { helper.write(s); }
}""",
    "src/main/java/a/Helper.java": """
package a;
public class Helper {
    public Helper() {}
    public void write(String s) {}
    public static String fmt(String s, Object... args) { return s; }
}""",
    "src/main/java/a/Box.java": """
package a;
import b.Util;
public class Box extends Base implements Comparable<Box> {
    private int n;
    public Box(int n) { super(); this.n = n; }
    @Override public int size() { return n; }
    public int compareTo(Box o) { return Integer.compare(size(), o.size()); }
    public String show() {
        log("x");
        String s = Helper.fmt("%d", n);
        return Util.trim(s);
    }
    static class Inner { int twice(Box b) { return b.size() * 2 + helperCount(); } }
    static int helperCount() { return 0; }
}""",
    "src/main/java/b/Util.java": """
package b;
public final class Util { public static String trim(String s) { return s.trim(); } }""",
    "src/test/java/a/BoxTest.java": """
package a;
import org.junit.jupiter.api.Test;
class BoxTest {
    @Test void showWorks() { Box b = new Box(3); b.show(); }
}""",
    "src/test/resources/inputs/Weird.java": "class Weird { void ignored() {} }",
    "target/generated/Gen.java": "class Gen {}",
    "src/main/java/org/x/build/Tool.java": "package org.x.build; public class Tool {}",
}


@pytest.fixture(scope="module")
def kg(tmp_path_factory):
    root = tmp_path_factory.mktemp("repo")
    for rel, src in FILES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src)
    return build_kg(root)


def one(kg, method_id):
    ids = kg.find_methods(method_id)
    assert len(ids) == 1, (method_id, ids)
    return ids[0]


def test_skips_resources_and_build_output(kg):
    assert {p.name for p in java_files(kg.root)} == {"Base.java", "Helper.java", "Box.java", "Util.java",
                                                     "BoxTest.java", "Tool.java"}   # package named build kept


def test_types_and_inheritance(kg):
    assert set(kg.types) == {"a.Base", "a.Helper", "a.Box", "a.Box.Inner", "b.Util", "a.BoxTest", "org.x.build.Tool"}
    assert kg.supertypes("a.Box") == ["a.Base"]                   # Comparable is external
    assert ("type:a.Box", "type:a.Box.Inner") in {(u, v) for u, v, d in kg.g.edges(data=True) if d["rel"] == "nests"}


def test_overrides(kg):
    size = one(kg, "a.Box#size")
    assert [v for _, v, d in kg.g.out_edges(size, data=True) if d["rel"] == "overrides"] == [one(kg, "a.Base#size")]


def test_call_resolution(kg):
    show = one(kg, "a.Box#show")
    callees = {kg.g.nodes[c]["id"] for c in kg.callees(show)}
    assert callees == {"a.Base#log", "a.Helper#fmt", "b.Util#trim"}   # inherited, static+varargs, import
    log = one(kg, "a.Base#log")
    assert {kg.g.nodes[c]["id"] for c in kg.callees(log)} == {"a.Helper#write"}   # field type
    twice = one(kg, "a.Box.Inner#twice")
    assert {kg.g.nodes[c]["id"] for c in kg.callees(twice)} == {"a.Box#size", "a.Box#helperCount"}  # param + outer
    ctor = one(kg, "a.Box#Box")
    assert {kg.g.nodes[c]["id"] for c in kg.callees(ctor)} == set()   # super() of abstract Base has no ctor


def test_tests_link_to_production(kg):
    show = one(kg, "a.Box#show")
    assert [kg.g.nodes[t]["id"] for t in kg.tests_for(show)] == ["a.BoxTest#showWorks"]
    trim = one(kg, "b.Util#trim")                                 # reached in 2 hops
    assert [kg.g.nodes[t]["id"] for t in kg.tests_for(trim)] == ["a.BoxTest#showWorks"]
    assert kg.tests_for(trim, depth=1) == []


def test_stats_and_cache(kg, tmp_path):
    s = kg.stats
    assert s.files == 6 and s.parse_errors == 0 and s.tests == 1
    assert 0 < s.repo_resolution <= 1
    p = tmp_path / "kg.pkl.gz"
    kg.save(p)
    again = type(kg).load(p)
    assert again.g.number_of_edges() == kg.g.number_of_edges()


MODERN = {
    "src/main/java/m/Shape.java": "package m; public interface Shape { double area(); }",
    "src/main/java/m/Circle.java": """
package m;
public class Circle implements Shape {
    private final double r;
    public Circle(double r) { this.r = r; }
    @Override public double area() { return Calc.square(r) * 3.14; }
    public Circle scaled(double f) { return new Circle(r * f); }
}""",
    "src/main/java/m/Calc.java": """
package m;
public final class Calc {
    public static double square(double x) { return x * x; }
    public static Factory factory() { return new Factory(); }
}""",
    "src/main/java/m/Factory.java": """
package m;
public class Factory { public Circle unit() { return new Circle(1); } }""",
    "src/main/java/m/Report.java": """
package m;
import static m.Calc.square;
public class Report {
    double total(Shape s) {
        var c = new Circle(2);
        var u = Calc.factory().unit();
        double a = c.scaled(2).area();
        return s.area() + square(a) + u.area();
    }
}""",
    "src/test/java/m/ShapeSuiteTest.java": """
package m;
import org.junit.jupiter.api.Test;
class ShapeSuiteTest { @Test void anyShape() { Shape s = new Circle(1); s.area(); } }""",
    "src/test/java/m/CalcTest.java": """
package m;
import org.junit.jupiter.api.Test;
class CalcTest { @Test void nothingCalled() {} }""",
}


@pytest.fixture(scope="module")
def mkg(tmp_path_factory):
    root = tmp_path_factory.mktemp("modern")
    for rel, src in MODERN.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src)
    return build_kg(root)


def test_var_chained_and_static_import(mkg):
    total = one(mkg, "m.Report#total")
    callees = {mkg.g.nodes[c]["id"] for c in mkg.callees(total)}
    assert "m.Circle#scaled" in callees          # var c = new Circle(..) -> c.scaled
    assert "m.Circle#area" in callees            # c.scaled(2).area(): return type of scaled
    assert "m.Factory#unit" in callees           # Calc.factory().unit(): return type of factory
    assert "m.Calc#square" in callees            # static import
    assert "m.Shape#area" in callees             # s.area() on the interface


def test_tests_through_interface_dispatch(mkg):
    area = one(mkg, "m.Circle#area")
    tests, how = mkg.relevant_tests(area)
    assert how == "graph" and [mkg.g.nodes[t]["id"] for t in tests] == ["m.ShapeSuiteTest#anyShape"]


def test_tests_by_convention_fallback(mkg):
    factory = one(mkg, "m.Calc#factory")
    assert mkg.tests_for(factory) == []
    tests, how = mkg.relevant_tests(factory)
    assert how == "convention" and [mkg.g.nodes[t]["id"] for t in tests] == ["m.CalcTest#nothingCalled"]


REFS = {
    "src/main/java/r/Group.java": """
package r;
import java.util.List;
public class Group {
    private void internalPrepend(String s) {}
    public void prependAll(List<String> items) { items.forEach(this::internalPrepend); }
    public static Group create() { return java.util.Optional.of(1).map(x -> new Group()).orElseGet(Group::new); }
}""",
    "src/main/java/r/Chain.java": """
package r;
public class Chain {
    void a() { b(); } void b() { c(); } void c() { d(); } void d() { e(); } void e() { leaf(); }
    void leaf() {}
}""",
    "src/main/java/r/HighLevelEncoder.java": "package r; public class HighLevelEncoder { void lookAhead() {} }",
    "src/test/java/r/ChainTest.java": """
package r;
import org.junit.jupiter.api.Test;
class ChainTest { @Test void deep() { new Chain().a(); } @Test void shallow() { new Chain().leaf(); } }""",
    "src/test/java/r/HighLevelEncodeTestCase.java": """
package r;
import org.junit.Test;
public class HighLevelEncodeTestCase { @Test public void encodes() {} }""",
}


@pytest.fixture(scope="module")
def rkg(tmp_path_factory):
    root = tmp_path_factory.mktemp("refs")
    for rel, src in REFS.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src)
    return build_kg(root)


def test_method_references_are_calls(rkg):
    prepend = one(rkg, "r.Group#internalPrepend")
    assert [rkg.g.nodes[c]["id"] for c in rkg.callers(prepend)] == ["r.Group#prependAll"]
    ctor = rkg.find_methods("r.Group#Group")          # implicit default ctor is not declared
    assert ctor == []


def test_deep_tests_ranked_by_distance(rkg):
    leaf = one(rkg, "r.Chain#leaf")
    ranked = [(rkg.g.nodes[t]["id"], d) for t, d in rkg.tests_with_distance(leaf)]
    assert ranked == [("r.ChainTest#shallow", 1), ("r.ChainTest#deep", 6)]
    assert rkg.tests_for(leaf, depth=3) == [one(rkg, "r.ChainTest#shallow")]
    deep = one(rkg, "r.ChainTest#deep")                # new Chain().a(): type from implicit ctor
    assert [(rkg.g.nodes[v]["id"], d["conf"]) for _, v, d in rkg.g.out_edges(deep, data=True)
            if d["rel"] == "calls"] == [("r.Chain#a", "exact")]


def test_convention_by_name_stem_same_package(rkg):
    la = one(rkg, "r.HighLevelEncoder#lookAhead")
    tests, how = rkg.relevant_tests(la)
    assert how == "convention" and [rkg.g.nodes[t]["id"] for t in tests] == ["r.HighLevelEncodeTestCase#encodes"]