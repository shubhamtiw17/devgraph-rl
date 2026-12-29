"""Step 4.3a part 2: minimal Move answers built from the task."""
from types import SimpleNamespace as NS

import networkx as nx
import pytest

pytest.importorskip("tree_sitter_language_pack")

from src.kg.java_parser import parse_java  # noqa: E402
from src.rl.minimal import minimal_move  # noqa: E402

SRC = """package p;

class Outer {
  void keep() {}

  static class Inner {
    /** Doc. */
    @Test
    void testX() {
      check();
    }

    void other() {}
  }
}
"""


def _setup(tmp_path, text, target="p.Outer", type_="Move Method", new=None):
    (tmp_path / "p").mkdir()
    (tmp_path / "p/Outer.java").write_text(text)
    g = nx.DiGraph()
    g.add_node(f"type:{target}", file="p/Outer.java")
    kg = NS(g=g, methods={})
    inst = NS(type=type_, methodNameBefore="p.Outer.Inner#testX", filePathBefore="p/Outer.java")
    imp = NS(target=NS(source_class="p.Outer.Inner", target_class=target, new_name=new), methods={})
    return inst, kg, imp


def test_nested_to_outer_moves_not_copies(tmp_path):
    inst, kg, imp = _setup(tmp_path, SRC)
    files, why = minimal_move(inst, kg, imp, tmp_path)
    assert why == "ok"
    out = files["p/Outer.java"]
    assert out.count("void testX()") == 1 and out.count("/** Doc. */") == 1
    jf = parse_java(out, "p/Outer.java")
    owners = {m.name: m.class_fqn for m in jf.methods}
    assert owners["testX"] == "p.Outer" and owners["other"] == "p.Outer.Inner"
    assert "\n  void testX() {\n    check();\n  }\n}" in out          # re-indented one level out


def test_rename(tmp_path):
    inst, kg, imp = _setup(tmp_path, SRC, type_="Move And Rename Method", new="testY")
    files, _ = minimal_move(inst, kg, imp, tmp_path)
    out = files["p/Outer.java"]
    assert "void testY()" in out and "testX" not in out


def test_instance_method_with_callers_is_not_built(tmp_path):
    inst, kg, imp = _setup(tmp_path, SRC)
    imp.methods = {"m:caller": "caller"}
    files, why = minimal_move(inst, kg, imp, tmp_path)
    assert files is None and "callers" in why


def test_visible_edits_apply_and_move(tmp_path):
    """SFT run 2: the answer is written as edits whose SEARCH lines are all in the prompt."""
    from src.agents.prompts import apply_edits, parse_edits
    from src.rl.minimal import minimal_move_edits
    from src.rl.sft_data import _block
    inst, kg, imp = _setup(tmp_path, SRC)
    shown = {l.strip() for l in SRC.splitlines()}
    edits, why = minimal_move_edits(inst, kg, imp, tmp_path, shown)
    assert why == "ok"
    text = "\n\n".join(_block(p, s, r) for p, s, r in edits)
    files, problems = apply_edits(tmp_path, parse_edits(text), None, ["p/Outer.java"])
    assert not problems
    owners = {m.name: m.class_fqn for m in parse_java(files["p/Outer.java"], "p/Outer.java").methods}
    assert owners["testX"] == "p.Outer" and owners["other"] == "p.Outer.Inner"


def test_visible_edits_refuse_unseen_lines(tmp_path):
    from src.rl.minimal import minimal_move_edits
    inst, kg, imp = _setup(tmp_path, SRC)
    shown = {l.strip() for l in SRC.splitlines() if "check()" not in l}    # method body not shown
    edits, why = minimal_move_edits(inst, kg, imp, tmp_path, shown)
    assert edits is None and "not shown" in why
