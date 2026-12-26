"""Parsers and edit application for the agent prompts (no model, no tree-sitter)."""
from src.agents.prompts import Edit, apply_edits, is_accept, parse_edits, parse_plan

ANSWER = """<think>let me plan</think>
Here you go:
<<<<<<< SEARCH src/p/A.java
    int f() {
        return 1;
    }
=======
    int f() {
        return g();
    }

    int g() {
        return 1;
    }
>>>>>>> REPLACE
<<<<<<< SEARCH src/p/B.java
        a.f();
=======
        a.g();
>>>>>>> REPLACE
"""

A = "package p;\nclass A {\n    int f() {\n        return 1;\n    }\n}\n"


def test_parse_edits_reads_all_blocks_and_ignores_think():
    edits = parse_edits(ANSWER)
    assert [e.path for e in edits] == ["src/p/A.java", "src/p/B.java"]
    assert "return g();" in edits[0].replace and edits[1].search == "        a.f();"


def test_parse_plan_extracts_json():
    plan = parse_plan('<think>x</think> ok {"steps": [{"file": "A.java", "method": "f", "action": "x"}]}')
    assert plan["steps"][0]["file"] == "A.java"
    assert parse_plan("no json here") is None
    assert parse_plan('{"other": 1}') is None


def test_apply_edits_unique_match(tmp_path):
    (tmp_path / "src/p").mkdir(parents=True)
    (tmp_path / "src/p/A.java").write_text(A)
    files, problems = apply_edits(tmp_path, parse_edits(ANSWER)[:1])
    assert not problems and "int g()" in files["src/p/A.java"]


def test_apply_edits_reports_missing_and_ambiguous(tmp_path):
    (tmp_path / "A.java").write_text("x\nx\n")
    _, problems = apply_edits(tmp_path, [Edit("A.java", "x", "y"), Edit("A.java", "zzz", "y")])
    assert "found 2 times" in problems[0] and "found 0 times" in problems[1]


def test_apply_edits_tolerates_trailing_spaces(tmp_path):
    (tmp_path / "A.java").write_text("int a;   \nint b;\n")
    files, problems = apply_edits(tmp_path, [Edit("A.java", "int a;\nint b;", "int c;")])
    assert not problems and files["A.java"] == "int c;\n"


def test_apply_edits_rejects_paths_outside_repo(tmp_path):
    _, problems = apply_edits(tmp_path, [Edit("../evil.java", "", "x")])
    assert "outside" in problems[0]


def test_accept():
    assert is_accept("<think>fine</think>\nACCEPT") and not is_accept("<<<<<<< SEARCH a")


NO_PATH = """<<<<<<< SEARCH
        return 1;
=======
        return 2;
>>>>>>> REPLACE
"""


def test_block_without_path_is_parsed_and_resolved_by_content(tmp_path):
    (tmp_path / "src/p").mkdir(parents=True)
    (tmp_path / "src/p/A.java").write_text(A)
    (tmp_path / "src/p/B.java").write_text("class B {}\n")
    edits = parse_edits(NO_PATH)
    assert len(edits) == 1 and edits[0].path == ""
    files, problems = apply_edits(tmp_path, edits, candidates=["src/p/B.java", "src/p/A.java"])
    assert not problems and "return 2;" in files["src/p/A.java"]


def test_package_style_path_is_resolved(tmp_path):
    (tmp_path / "src/main/java/p").mkdir(parents=True)
    (tmp_path / "src/main/java/p/A.java").write_text(A)
    edits = [Edit("p.A.java", "        return 1;", "        return 3;")]
    files, problems = apply_edits(tmp_path, edits, candidates=["src/main/java/p/A.java"])
    assert not problems and "return 3;" in files["src/main/java/p/A.java"]


def test_unresolvable_edit_is_reported(tmp_path):
    (tmp_path / "A.java").write_text("x\n")
    _, problems = apply_edits(tmp_path, [Edit("", "nothing like this", "y")], candidates=["A.java"])
    assert "could not tell which file" in problems[0]


def test_code_on_the_search_line_is_search_text():
    e = parse_edits("<<<<<<< SEARCH         return 1;\n    }\n=======\n         return 2;\n    }\n>>>>>>> REPLACE")[0]
    assert e.path == "" and e.search.startswith("return 1;")
