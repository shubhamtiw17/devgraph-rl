from types import SimpleNamespace

import pytest

pytest.importorskip("tree_sitter_language_pack")

from src.agents.prompts import build_context, planner_prompt, single_prompt  # noqa: E402
from src.kg.graph import build_kg  # noqa: E402
from src.kg.impact import predict_impact  # noqa: E402

FILES = {
    "src/main/java/p/A.java": "package p;\npublic class A {\n    public static int helper(int x) {\n        return x + 1;\n    }\n}\n",
    "src/main/java/p/B.java": "package p;\npublic class B {\n    int use() {\n        return A.helper(2);\n    }\n}\n",
    "src/main/java/p/C.java": "package p;\npublic class C {\n    void other() {}\n}\n",
}


def test_context_has_source_callers_and_target(tmp_path):
    for k, v in FILES.items():
        (tmp_path / k).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / k).write_text(v)
    kg = build_kg(tmp_path)
    desc = ("Move Method public helper(x int) : int from class p.A to public helper(x int) : int "
            "from class p.C")
    inst = SimpleNamespace(type="Move Method", methodNameBefore="p.A#helper", description=desc)
    imp = predict_impact(kg, inst)
    ctx = build_context(kg, imp, tmp_path, inst.type, desc)
    assert "return x + 1;" in ctx.source[0].text
    assert any("A.helper(2)" in s.text for s in ctx.callers)
    assert ctx.target_file == "src/main/java/p/C.java" and "other()" in ctx.target_outline
    assert ctx.target_tail and "void other() {}" in ctx.target_tail.text
    for prompt in (planner_prompt(ctx), single_prompt(ctx)):
        assert "A.helper(2)" in prompt and "Move Method" in prompt


def test_context_uses_the_task_tree_in_duplicate_trees(tmp_path):
    # guava-style: identical classes under android/ and the main tree; the task is in android/
    files = {}
    for root in ("android/src/main/java", "src/main/java"):
        pad = "\n" * (3 if root.startswith("android") else 0)        # copies differ in lines
        files[f"{root}/p/A.java"] = f"package p;{pad}\npublic class A {{\n    public static int helper(int x) {{\n        return x + 1;\n    }}\n}}\n"
        files[f"{root}/p/C.java"] = "package p;\npublic class C {\n    void other() {}\n}\n"
    for k, v in files.items():
        (tmp_path / k).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / k).write_text(v)
    kg = build_kg(tmp_path)
    desc = "Move Method public helper(x int) : int from class p.A to public helper(x int) : int from class p.C"
    inst = SimpleNamespace(type="Move Method", methodNameBefore="p.A#helper", description=desc)
    ctx = build_context(kg, predict_impact(kg, inst), tmp_path, inst.type, desc,
                        anchor="android/src/main/java/p/A.java")
    assert ctx.source[0].file.startswith("android/") and "return x + 1;" in ctx.source[0].text
    assert ctx.target_file.startswith("android/")
