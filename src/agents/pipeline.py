from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.agents.prompts import (Context, apply_edits, context_files, editor_prompt, is_accept, parse_edits,
                                parse_plan, planner_prompt, single_prompt, verifier_prompt)
from src.kg.graph import CodeKG
from src.verify.patch import Patch
from src.verify.stack import verify

MAX_FIX = 2                 # Verifier rounds after the first edit
REJECTED = ("IMPORTANT: your previous answer was ACCEPT, but the automatic checks still FAIL. "
            "ACCEPT is not allowed until every problem listed below is fixed.\n\n")


@dataclass
class TaskState:
    uid: str
    mode: str                                   # multi | single
    stage: str                                  # plan | edit | verify | single | done
    pending: str | None = None                  # prompt waiting for a model answer
    plan: dict | None = None
    edits_text: str = ""                        # all accepted edit blocks so far
    files: dict[str, str] = field(default_factory=dict)   # patched file contents
    fix_round: int = 0
    static_ok: bool | None = None
    failures: list[str] = field(default_factory=list)
    outcome: str = ""                           # why it finished
    transcript: list[dict] = field(default_factory=list)  # (stage, prompt, answer), for the paper
    ctx: dict = field(default_factory=dict)     # the Context, stored so a batch can resume it

    @property
    def done(self) -> bool:
        return self.stage == "done"

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(s: str) -> "TaskState":
        return TaskState(**json.loads(s))


def _ctx(st: TaskState) -> Context:
    d = dict(st.ctx)
    from src.agents.prompts import Snippet
    d["source"] = [Snippet(**s) for s in d["source"]]
    d["callers"] = [Snippet(**s) for s in d["callers"]]
    if d.get("target_tail"):
        d["target_tail"] = Snippet(**d["target_tail"])
    return Context(**d)


def start(uid: str, ctx: Context, mode: str = "multi") -> TaskState:
    multi = mode in ("multi", "gated")
    st = TaskState(uid, mode, "plan" if multi else "single", ctx=asdict(ctx))
    st.pending = planner_prompt(ctx) if multi else single_prompt(ctx)
    return st


def static_check(inst, kg: CodeKG, root: Path, files: dict[str, str]) -> tuple[bool, list[str]]:
    """apply -> parse -> AST -> graph on `root`, then restore every touched file."""
    saved = {p: ((root / p).read_text(errors="replace") if (root / p).exists() else None) for p in files}
    try:
        rep = verify(inst, kg, root, Patch(dict(files)), run_tests=False)
    finally:
        for p, old in saved.items():
            if old is None:
                (root / p).unlink(missing_ok=True)
            else:
                (root / p).write_text(old)
    reasons = [r for c in rep.checks.values() if not c.ok for r in c.reasons]
    return rep.passed, reasons


def _finish(st: TaskState, outcome: str) -> TaskState:
    st.stage, st.pending, st.outcome = "done", None, outcome
    return st


def _apply_and_check(st: TaskState, answer: str, inst, kg, root: Path, base: dict | None) -> list[str]:
    edits = parse_edits(answer)
    if not edits:
        return ["no edit blocks in the answer"]
    files, problems = apply_edits(root, edits, base, context_files(_ctx(st)))
    st.files = files
    st.edits_text = answer
    if problems:
        return problems
    ok, reasons = static_check(inst, kg, root, files)
    st.static_ok = ok
    return reasons


def advance(st: TaskState, answer: str, inst, kg: CodeKG, root: Path) -> TaskState:
    st.transcript.append({"stage": st.stage, "prompt": st.pending, "answer": answer})
    ctx = _ctx(st)

    if st.stage == "plan":
        st.plan = parse_plan(answer)
        if st.plan is None:
            return _finish(st, "plan: unparseable")
        st.stage, st.pending = "edit", editor_prompt(ctx, st.plan)
        return st

    if st.stage in ("edit", "single"):
        st.failures = _apply_and_check(st, answer, inst, kg, root, None)
        if not st.failures:
            st.static_ok = True
            if st.mode == "single":
                return _finish(st, "static: pass")
            st.stage, st.pending = "verify", verifier_prompt(ctx, st.edits_text, [])
            return st
        st.static_ok = False
        if st.mode == "single":
            return _finish(st, "static: fail")
        st.stage, st.pending = "verify", verifier_prompt(ctx, st.edits_text, st.failures)
        return st

    if st.stage == "verify":
        if is_accept(answer):
            if st.static_ok or st.mode != "gated":
                return _finish(st, "static: pass" if st.static_ok else "accepted despite failures")
            st.fix_round += 1                     # gated: the checks, not the LLM, decide
            if st.fix_round >= MAX_FIX:
                return _finish(st, "static: fail after fixes")
            st.pending = (REJECTED + verifier_prompt(ctx, st.edits_text, st.failures))
            return st
        st.fix_round += 1
        failures = _apply_and_check(st, answer, inst, kg, root, None)
        if parse_edits(answer):                  # a fix was proposed: it replaces the old edits
            st.failures = failures
            st.static_ok = not failures
        if st.static_ok or st.fix_round >= MAX_FIX:
            return _finish(st, "static: pass" if st.static_ok else "static: fail after fixes")
        st.pending = verifier_prompt(ctx, st.edits_text, st.failures)
        return st

    raise ValueError(f"advance() on finished task {st.uid}")


def run_local(inst, kg: CodeKG, root: Path, ctx: Context, model, mode: str = "multi") -> TaskState:
    """Drive one task with any callable `model(prompt) -> answer` (tests, or an API)."""
    st = start(inst.uniqueId, ctx, mode)
    while not st.done:
        st = advance(st, model(st.pending), inst, kg, root)
    return st
