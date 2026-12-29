from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.agents.pipeline import TaskState, advance, start
from src.agents.prompts import build_context
from src.data.swe_refactor import load
from src.harness.build import WORK, commit_for, ensure_repo, make_worktree, remove_worktree
from src.kg.check_kg import kg_for
from src.kg.impact import predict_impact

RUNS = Path("data/agents")


def _dir(run: str) -> Path:
    d = RUNS / run
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_states(run: str) -> dict[str, TaskState]:
    f = _dir(run) / "states.jsonl"
    if not f.exists():
        return {}
    return {s.uid: s for s in (TaskState.from_json(l) for l in f.read_text().splitlines() if l.strip())}


def save_states(run: str, states: dict[str, TaskState]) -> None:
    f = _dir(run) / "states.jsonl"
    tmp = f.with_suffix(".tmp")
    tmp.write_text("".join(s.to_json() + "\n" for s in states.values()))
    tmp.replace(f)                                   # never leave a half-written state file


def pick_tasks(n: int, split: str = "train") -> list:
    by_type: dict[str, list] = {}
    for i in sorted(load(), key=lambda x: x.uniqueId):
        if i.split == split:
            by_type.setdefault(i.type, []).append(i)
    def spread(items: list) -> list:
        by_p: dict[str, list] = {}
        for i in sorted(items, key=lambda x: x.uniqueId):
            by_p.setdefault(i.projectName, []).append(i)
        qs, out = list(by_p.values()), []
        while any(qs):
            for q in qs:
                if q:
                    out.append(q.pop(0))
        return out
    queues = [spread(v) for _, v in sorted(by_type.items())]
    out = []
    while len(out) < n and any(queues):
        for q in queues:
            if q and len(out) < n:
                out.append(q.pop(0))
    return out


class _Worktree:
    def __init__(self, inst):
        self.inst = inst

    def __enter__(self) -> Path:
        self.repo = ensure_repo(self.inst)
        self.wt = make_worktree(self.repo, commit_for(self.inst, "before", self.repo),
                                WORK / f"agent-{self.inst.uniqueId[:36]}")
        return self.wt

    def __exit__(self, *exc) -> None:
        remove_worktree(self.repo, self.wt)


def write_batch(run: str, states: dict[str, TaskState]) -> Path | None:
    pending = [s for s in states.values() if not s.done]
    if not pending:
        return None
    d = _dir(run)
    k = len(list(d.glob("batch_*.jsonl"))) + 1
    out = d / f"batch_{run}_{k:03d}.jsonl"
    with out.open("w") as f:
        for s in pending:
            f.write(json.dumps({"id": s.uid, "stage": s.stage, "prompt": s.pending}) + "\n")
    return out


def cmd_export(a) -> None:
    states = load_states(a.run)
    new = [i for i in pick_tasks(a.n) if i.uniqueId not in states]
    for inst in new:
        try:
            kg = kg_for(inst, "before")
            with _Worktree(inst) as wt:
                ctx = build_context(kg, predict_impact(kg, inst), wt, inst.type, inst.description,
                                    anchor=inst.filePathBefore)
            states[inst.uniqueId] = start(inst.uniqueId, ctx, a.mode)
            print(f"new  {inst.projectName:18s} {inst.type}", flush=True)
        except Exception as e:
            print(f"ERR  {inst.projectName:18s} {inst.type:24s} {repr(e)[:120]}", flush=True)
    save_states(a.run, states)
    out = write_batch(a.run, states)
    print(f"\n{len(states)} tasks in run '{a.run}'; batch: {out}")


def cmd_import(a) -> None:
    states = load_states(a.run)
    answers = {}
    for line in Path(a.answers).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            answers[r["id"]] = r["answer"]
    by_id = {i.uniqueId: i for i in load()}
    for uid, ans in answers.items():
        st = states.get(uid)
        if st is None or st.done:
            continue
        inst = by_id[uid]
        try:
            kg = kg_for(inst, "before")
            with _Worktree(inst) as wt:
                states[uid] = advance(st, ans, inst, kg, wt)
        except Exception as e:
            st.stage, st.pending, st.outcome = "done", None, f"error: {repr(e)[:150]}"
        s = states[uid]
        print(f"{(s.outcome or s.stage):28s} {inst.projectName:18s} {inst.type}", flush=True)
        save_states(a.run, states)                    # after every task: safe to interrupt
    out = write_batch(a.run, states)
    print(f"\nnext batch: {out}" if out else "\nall tasks finished")
    cmd_status(a)


def cmd_rescore(a) -> None:
    states = load_states(a.run)
    by_id = {i.uniqueId: i for i in load()}
    for uid, st in states.items():
        if not st.transcript or st.transcript[-1]["stage"] not in ("edit", "single"):
            continue
        last = st.transcript.pop()
        st.stage, st.pending, st.outcome = last["stage"], last["prompt"], ""
        st.static_ok, st.failures, st.files, st.edits_text = None, [], {}, ""
        inst = by_id[uid]
        try:
            kg = kg_for(inst, "before")
            with _Worktree(inst) as wt:
                states[uid] = advance(st, last["answer"], inst, kg, wt)
        except Exception as e:
            st.stage, st.pending, st.outcome = "done", None, f"error: {repr(e)[:150]}"
        s = states[uid]
        print(f"static_ok={s.static_ok!s:5s} {inst.projectName:18s} {inst.type:24s} "
              f"{(s.failures or [''])[0][:90]}", flush=True)
        save_states(a.run, states)
    for old in sorted(_dir(a.run).glob("batch_*.jsonl"), key=lambda p: p.stat().st_mtime)[-1:]:
        old.unlink()                                    # the last batch was built from old results
    out = write_batch(a.run, states)
    print(f"\nnext batch: {out}")


def cmd_recheck(a) -> None:
    from src.agents.pipeline import static_check
    states = load_states(a.run)
    by_id = {i.uniqueId: i for i in load()}
    flipped = 0
    passing = [s for s in states.values() if s.done and s.outcome == "static: pass"]
    for st in passing:
        inst = by_id[st.uid]
        kg = kg_for(inst, "before")
        with _Worktree(inst) as wt:
            ok, reasons = static_check(inst, kg, wt, st.files)
        if not ok:
            flipped += 1
            st.outcome, st.static_ok, st.failures = "static: fail (recheck)", False, reasons
            print(f"now FAIL  {inst.projectName:15s} {inst.type:24s} {reasons[0][:90]}", flush=True)
    save_states(a.run, states)
    print(f"\n{a.run}: {flipped} of {len(passing)} previously passing patches fail the current checks")
    cmd_status(a)


def cmd_status(a) -> None:
    states = load_states(a.run)
    by_type: dict[str, Counter] = {}
    for s in states.values():
        t = s.ctx.get("task_type", "?")
        by_type.setdefault(t, Counter())[s.outcome if s.done else f"pending ({s.stage})"] += 1
    total = Counter(s.outcome if s.done else "pending" for s in states.values())
    print(f"run '{a.run}': {len(states)} tasks  " + "  ".join(f"{k}: {v}" for k, v in total.most_common()))
    for t, c in sorted(by_type.items()):
        print(f"  {t:24s} " + "  ".join(f"{k}: {v}" for k, v in c.most_common()))
    done = [s for s in states.values() if s.done]
    if done:
        ok = sum(s.outcome == "static: pass" for s in done)
        print(f"static pass rate: {ok}/{len(done)} = {ok / len(done):.1%}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--run", required=True)
    e.add_argument("--mode", choices=["multi", "gated", "single"], default="multi")
    e.add_argument("--n", type=int, default=50)
    i = sub.add_parser("import")
    i.add_argument("--run", required=True)
    i.add_argument("--answers", required=True)
    r = sub.add_parser("rescore")
    r.add_argument("--run", required=True)
    c = sub.add_parser("recheck")
    c.add_argument("--run", required=True)
    s = sub.add_parser("status")
    s.add_argument("--run", required=True)
    a = ap.parse_args()
    {"export": cmd_export, "import": cmd_import, "rescore": cmd_rescore, "recheck": cmd_recheck, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()