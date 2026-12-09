import pytest

pytest.importorskip("tree_sitter_language_pack")

from src.kg.java_parser import parse_java  # noqa: E402

SRC = """
package com.acme.util;

import java.util.List;
import static java.util.Objects.requireNonNull;

public class Strings extends Base implements Comparable<Strings>, Cloneable {
    private final List<String> items;
    static int COUNT = 0;

    public Strings(List<String> items) {
        this.items = requireNonNull(items);
        helper();
    }

    @Override
    public int compareTo(Strings o) { return Integer.compare(size(), o.size()); }

    int size() { return items.size(); }

    static String join(String sep, String... parts) {
        StringBuilder sb = new StringBuilder();
        for (String p : parts) { sb.append(p).append(sep); }
        return sb.toString();
    }

    static String join(List<String> parts) { return join(",", parts.toArray(new String[0])); }

    private void helper() {}

    static class Inner {
        void run() { Runnable r = () -> System.out.println("x"); r.run(); }
    }

    enum Mode { A, B; boolean isA() { return this == A; } }
}

interface Shape extends Comparable<Shape> { double area(); }

record Point(int x, int y) { Point { if (x < 0) throw new IllegalArgumentException(); } }
"""

TEST_SRC = """
package com.acme;
import org.junit.jupiter.api.Test;
class StringsTest {
    @Test void joins() { Strings.join(",", "a"); }
    void testOld() {}
    void notATest() {}
}
"""


@pytest.fixture(scope="module")
def jf():
    return parse_java(SRC, "Strings.java")


def test_package_imports(jf):
    assert jf.package == "com.acme.util"
    assert jf.imports == ["java.util.List", "static java.util.Objects.requireNonNull"]
    assert not jf.has_errors


def test_types_and_nesting(jf):
    assert jf.type_fqns() == {
        "com.acme.util.Strings", "com.acme.util.Strings.Inner", "com.acme.util.Strings.Mode",
        "com.acme.util.Shape", "com.acme.util.Point",
    }
    s = next(t for t in jf.types if t.name == "Strings")
    assert s.kind == "class" and s.superclass == "Base"
    assert s.interfaces == ["Comparable<Strings>", "Cloneable"]
    assert ("List<String>", "items") in s.fields and ("int", "COUNT") in s.fields
    shape = next(t for t in jf.types if t.name == "Shape")
    assert shape.kind == "interface" and shape.interfaces == ["Comparable<Shape>"]
    assert next(t for t in jf.types if t.name == "Point").kind == "record"


def test_method_ids_match_dataset_format(jf):
    ids = jf.method_ids()
    for want in ["com.acme.util.Strings#Strings", "com.acme.util.Strings#compareTo",
                 "com.acme.util.Strings#join", "com.acme.util.Strings.Inner#run",
                 "com.acme.util.Strings.Mode#isA", "com.acme.util.Shape#area",
                 "com.acme.util.Point#Point"]:
        assert want in ids, want


def test_overloads_varargs_and_signatures(jf):
    sigs = {m.signature for m in jf.methods if m.name == "join"}
    assert sigs == {"com.acme.util.Strings#join(String,String...)",
                    "com.acme.util.Strings#join(List<String>)"}


def test_annotations_modifiers_lines(jf):
    m = next(m for m in jf.methods if m.name == "compareTo")
    assert m.annotations == ["Override"] and "public" in m.modifiers
    assert m.return_type == "int" and m.params == ["Strings"]
    assert m.start_line < m.end_line or m.start_line == m.end_line
    ctor = next(m for m in jf.methods if m.name == "Strings")
    assert ctor.is_constructor and ctor.return_type is None


def test_calls(jf):
    ctor = next(m for m in jf.methods if m.name == "Strings")
    assert [(c.name, c.receiver) for c in ctor.calls] == [("requireNonNull", None), ("helper", None)]
    join = next(m for m in jf.methods if m.signature.endswith("(String,String...)"))
    names = [(c.name, c.receiver) for c in join.calls]
    assert ("<init>", "StringBuilder") in names and ("toString", "sb") in names
    run = next(m for m in jf.methods if m.name == "run")
    assert {c.name for c in run.calls} == {"println", "run"}     # lambda body included


def test_test_detection():
    t = parse_java(TEST_SRC)
    flags = {m.name: m.is_test for m in t.methods}
    assert flags == {"joins": True, "testOld": True, "notATest": False}


def test_syntax_errors_are_flagged_not_fatal():
    bad = parse_java("class A { void f( { }")
    assert bad.has_errors