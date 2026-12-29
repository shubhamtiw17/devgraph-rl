"""Step 4.3a: developer patch -> SEARCH/REPLACE blocks must reproduce the developer's file."""
from src.agents.prompts import apply_edits, parse_edits
from src.rl.sft_data import _focused, _visible, make_blocks, task_names

OLD = """package p;

class A {
  void f() {
    int x = 1;
    log(x);
  }

  void g() {
    log(2);
  }
}

class B {
  void h() {
    log(3);
  }
}
"""

# Move f from A to B: a removal near the top and an insertion near the bottom (two blocks)
NEW = OLD.replace("""  void f() {
    int x = 1;
    log(x);
  }

""", "").replace("""    log(3);
  }
}""", """    log(3);
  }

  void f() {
    int x = 1;
    log(x);
  }
}""")


def _apply(tmp_path, old, blocks):
    (tmp_path / "A.java").write_text(old)
    files, problems = apply_edits(tmp_path, parse_edits("\n\n".join(blocks)), None, ["A.java"])
    assert not problems
    return files["A.java"]


def test_blocks_reproduce_move(tmp_path):
    blocks = make_blocks("A.java", OLD, NEW)
    assert len(blocks) == 2
    assert _apply(tmp_path, OLD, blocks).rstrip("\n") == NEW.rstrip("\n")


def test_repeated_lines_get_widened_until_unique(tmp_path):
    old = "class A {\n  }\n  }\n  }\n  int a;\n}\n"
    new = "class A {\n  }\n  }\n  }\n  int b;\n}\n"
    blocks = make_blocks("A.java", old, new)
    assert _apply(tmp_path, old, blocks).rstrip("\n") == new.rstrip("\n")


def test_new_file_and_visibility():
    blk = make_blocks("q/C.java", None, "package q;\nclass C {}\n")
    assert parse_edits(blk[0])[0].search == ""
    assert _visible(make_blocks("A.java", OLD, NEW), OLD) == 1.0
    assert _visible(make_blocks("A.java", OLD, NEW), "unrelated prompt") == 0.0


def test_focus_drops_blocks_of_other_methods():
    old = "class A {\n  void f() {\n    a();\n  }\n" + "  int pad;\n" * 12 + "  void k() {\n    b();\n  }\n}\n"
    new = old.replace("    a();\n", "    a2();\n").replace("    b();\n", "    b2();\n")
    blocks = make_blocks("A.java", old, new)
    assert len(blocks) == 2
    kept = _focused(blocks, task_names("Extract Method private f() : void extracted from x"))
    assert len(kept) == 1 and "a2();" in kept[0]
