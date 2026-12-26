"""Pipeline state machine with a scripted fake model."""
from types import SimpleNamespace

import pytest

from src.agents.pipeline import TaskState, advance, run_local, start
from src.agents.prompts import Context

CTX = Context("Move Method", "Move Method ... from class p.A to ... from class p.C")


def test_state_roundtrips_through_json():
    st = start("t1", CTX, "multi")
    back = TaskState.from_json(st.to_json())
    assert back.stage == "plan" and back.pending == st.pending


def test_unparseable_plan_and_missing_blocks_finish(tmp_path):
    st = advance(start("t1", CTX, "multi"), "sorry, no plan", None, None, tmp_path)
    assert st.done and st.outcome == "plan: unparseable"
    st = advance(start("t2", CTX, "single"), "no blocks here", None, None, tmp_path)
    assert st.done and st.outcome == "static: fail" and st.failures == ["no edit blocks in the answer"]


# ------------------------------------------------------------------ end to end (tree-sitter)

FILES = {
    "src/main/java/p/A.java": "package p;\npublic class A {\n    public static int helper(int x) {\n        return x + 1;\n    }\n}\n",
    "src/main/java/p/B.java": "package p;\npublic class B {\n    int use() {\n        return A.helper(2);\n    }\n}\n",
    "src/main/java/p/C.java": "package p;\npublic class C {\n    void other() {}\n}\n",
}
DESC = "Move Method public helper(x int) : int from class p.A to public helper(x int) : int from class p.C"
PLAN = '{"steps": [{"file": "src/main/java/p/A.java", "method": "helper", "action": "move to C"}]}'
MOVE = """<<<<<<< SEARCH src/main/java/p/A.java
    public static int helper(int x) {
        return x + 1;
    }
=======
>>>>>>> REPLACE
<<<<<<< SEARCH src/main/java/p/C.java
    void other() {}
=======
    void other() {}

    public static int helper(int x) {
        return x + 1;
    }
>>>>>>> REPLACE
"""
CALLER = """<<<<<<< SEARCH src/main/java/p/B.java
        return A.helper(2);
=======
        return C.helper(2);
>>>>>>> REPLACE
"""


def _setup(tmp_path):
    pytest.importorskip("tree_sitter_language_pack")
    from src.agents.prompts import build_context
    from src.kg.graph import build_kg
    from src.kg.impact import predict_impact
    for k, v in FILES.items():
        (tmp_path / k).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / k).write_text(v)
    kg = build_kg(tmp_path)
    inst = SimpleNamespace(type="Move Method", description=DESC, methodNameBefore="p.A#helper",
                           uniqueId="t1", projectName="p", compileJDK=17,
                           filePathBefore="src/main/java/p/A.java")
    ctx = build_context(kg, predict_impact(kg, inst), tmp_path, inst.type, DESC)
    return inst, kg, ctx


def _model(answers):
    it = iter(answers)
    return lambda prompt: next(it)


def test_multi_agent_fixes_a_stale_caller(tmp_path):
    inst, kg, ctx = _setup(tmp_path)
    # the editor forgets the caller; the graph check flags it; the verifier fixes it
    st = run_local(inst, kg, tmp_path, ctx, _model([PLAN, MOVE, MOVE + CALLER, "ACCEPT"]))
    assert st.outcome == "static: pass", (st.outcome, st.failures)
    assert [t["stage"] for t in st.transcript] == ["plan", "edit", "verify"]
    assert "C.helper(2)" in st.files["src/main/java/p/B.java"]
    assert (tmp_path / "src/main/java/p/B.java").read_text() == FILES["src/main/java/p/B.java"]  # restored


def test_single_agent_complete_patch_passes(tmp_path):
    inst, kg, ctx = _setup(tmp_path)
    st = run_local(inst, kg, tmp_path, ctx, _model([MOVE + CALLER]), mode="single")
    assert st.outcome == "static: pass", st.failures


def test_gated_overrides_accept_while_checks_fail(tmp_path):
    inst, kg, ctx = _setup(tmp_path)
    # editor forgets the caller; verifier says ACCEPT (rejected), then fixes it
    st = run_local(inst, kg, tmp_path, ctx, _model([PLAN, MOVE, "ACCEPT", MOVE + CALLER]), mode="gated")
    assert st.outcome == "static: pass", (st.outcome, st.failures)
    assert "previous answer was ACCEPT" in st.transcript[-1]["prompt"]


def test_multi_trusts_accept(tmp_path):
    inst, kg, ctx = _setup(tmp_path)
    st = run_local(inst, kg, tmp_path, ctx, _model([PLAN, MOVE, "ACCEPT"]), mode="multi")
    assert st.outcome == "accepted despite failures"
