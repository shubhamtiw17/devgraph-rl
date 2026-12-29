from __future__ import annotations

import argparse
import difflib
import json
import re
from collections import Counter
from pathlib import Path

from src.agents.batch import _Worktree
from src.agents.prompts import build_context, context_files, single_prompt
from src.harness.build import commit_for, ensure_repo, host_path
from src.kg.check_kg import kg_for
from src.kg.impact import predict_impact
from src.rl.minimal import MOVE_TYPES, minimal_move_edits
from src.rl.rollouts import task_pool
from src.rl.score import score_one
from src.verify.patch import developer_patch

OUT = Path("data/sft")
CONTEXT = 2


def _block(path: str, search: list[str], replace: list[str]) -> str:
    s = "\n".join(search) + "\n" if search else ""
    r = "\n".join(replace) + "\n" if replace else ""
    return f"<<<<<<< SEARCH {path}\n{s}=======\n{r}>>>>>>> REPLACE"


def make_blocks(path: str, old: str | None, new: str) -> list[str]:
    if old is None:
        return [_block(path, [], new.rstrip("\n").splitlines())]
    a, b = old.splitlines(), new.splitlines()
    whole = "\n".join(a)
    out = []
    for group in difflib.SequenceMatcher(None, a, b, autojunk=False).get_grouped_opcodes(CONTEXT):
        i1, i2, j1, j2 = group[0][1], group[-1][2], group[0][3], group[-1][4]
        while True:
            search = "\n".join(a[i1:i2])
            if search.strip() and whole.count(search) == 1:
                break
            if i1 == 0 and i2 == len(a):
                break
            if i1 > 0 and j1 > 0:
                i1, j1 = i1 - 1, j1 - 1
            if i2 < len(a) and j2 < len(b):
                i2, j2 = i2 + 1, j2 + 1
            elif i1 == 0 or j1 == 0:
                break
        out.append(_block(path, a[i1:i2], b[j1:j2]))
    return out


def _search_lines(blk: str) -> list[str]:
    body = blk.split("\n", 1)[1]
    search = body.split("=======\n", 1)[0]
    return [l.strip() for l in search.splitlines()
            if l.strip() and not l.strip().startswith(("import ", "package "))]


def _visible(blocks: list[str], prompt: str) -> float:
    shown = {l.strip() for l in prompt.splitlines()}
    lines = [l for b in blocks for l in _search_lines(b)]
    return round(sum(l in shown for l in lines) / len(lines), 3) if lines else 1.0


def task_names(description: str) -> set[str]:
    """Method names in a SWE-Refactor description ('Move Method public f() : void from ...')."""
    return set(re.findall(r"(\w+)\(", description))


def _focused(blocks: list[str], names: set[str]) -> list[str]:
    keep = [b for b in blocks if any(re.search(rf"\b{re.escape(n)}\b", b) for n in names)]
    imports = [b for b in blocks if b not in keep and _search_lines(b) == [] and "import " in b]
    return keep + imports if keep else blocks


def _try(inst, kg, wt, ctx, cands: list[list[str]], max_chars: int) -> tuple[str | None, str]:
    why = "no candidate"
    for cand in cands:
        completion = "\n\n".join(cand)
        if len(completion) > max_chars:
            why = f"too long ({len(completion)} chars)"
            continue
        reward, stage, reasons, _ = score_one(inst, kg, wt, ctx, completion)
        if reward == 1.0:
            return completion, "ok"
        why = f"fails own checks at {stage}: {(reasons or [''])[0][:100]}"
    return None, why


def one(inst, max_chars: int, answers: set[str]) -> tuple[dict | None, str]:
    kg = kg_for(inst, "before")
    imp = predict_impact(kg, inst)
    repo = ensure_repo(inst)
    patch = developer_patch(Path(host_path(repo)), commit_for(inst, "before", repo),
                            commit_for(inst, "after", repo))
    with _Worktree(inst) as wt:
        ctx = build_context(kg, imp, wt, inst.type, inst.description, anchor=inst.filePathBefore)
        prompt = single_prompt(ctx)
        shown = set(context_files(ctx))
        blocks = []
        for path, new in sorted(patch.files.items()):
            exists = (wt / path).is_file()
            if new is None or (exists and path not in shown):
                continue
            old = (wt / path).read_text(errors="replace") if exists else None
            blocks += make_blocks(path, old, new)
        completion, why, source, used = None, "no change in a shown file", "developer", []
        if blocks:
            focused = _focused(blocks, task_names(inst.description))
            for cand in [focused] + ([blocks] if focused != blocks else []):
                completion, why = _try(inst, kg, wt, ctx, [cand], max_chars)
                if completion:
                    used = cand
                    break
            if completion in answers:
                completion, why = None, "same answer as another task (one commit, several refactorings)"
        if completion is None and inst.type in MOVE_TYPES:
            shown_lines = {l.strip() for l in prompt.splitlines()}
            medits, mwhy = minimal_move_edits(inst, kg, imp, wt, shown_lines)
            if medits:
                mblocks = [_block(p, s, r) for p, s, r in medits]
                mcomp, mwhy = _try(inst, kg, wt, ctx, [mblocks], max_chars)
                if mcomp:
                    completion, why, source, used = mcomp, "ok", "minimal", mblocks
            if completion is None:
                why = f"{why} | minimal: {mwhy}"
        if completion is None:
            return None, why
    return {"id": inst.uniqueId, "type": inst.type, "project": inst.projectName,
            "prompt": prompt, "completion": completion, "source": source,
            "blocks": len(used), "visible": _visible(used, prompt)}, "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N tasks (0 = all)")
    ap.add_argument("--max-chars", type=int, default=8000, help="skip longer completions (~2k tokens)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pool, eval_ids = task_pool()
    pool = sorted(pool, key=lambda i: i.uniqueId)[: a.limit or None]
    out, skip = OUT / "train.jsonl", OUT / "skipped.jsonl"
    done, answers = set(), set()
    if out.exists():
        answers = {json.loads(l)["completion"] for l in out.read_text().splitlines() if l.strip()}
    for f in (out, skip):
        if f.exists():
            done |= {json.loads(l)["id"] for l in f.read_text().splitlines() if l.strip()}
    for inst in pool:
        if inst.uniqueId in done:
            continue
        try:
            row, why = one(inst, a.max_chars, answers)
        except Exception as e:
            row, why = None, f"error: {repr(e)[:120]}"
        if row:
            answers.add(row["completion"])
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")
        else:
            with skip.open("a") as f:
                f.write(json.dumps({"id": inst.uniqueId, "type": inst.type,
                                    "project": inst.projectName, "why": why}) + "\n")
        print(f"{'ok  ' if row else 'skip'} {inst.projectName:18s} {inst.type:24s} "
              f"{'' if row else why}", flush=True)

    rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()] if out.exists() else []
    skips = [json.loads(l) for l in skip.read_text().splitlines() if l.strip()] if skip.exists() else []
    print(f"\n{len(rows)} examples, {len(skips)} skipped (eval tasks excluded: {len(eval_ids)})")
    print(f"{'type':24s} {'kept':>5s} {'visible':>8s}  (mean share of SEARCH lines shown in the prompt)")
    t_all = Counter(r["type"] for r in rows)
    for t in sorted(t_all):
        vis = [r["visible"] for r in rows if r["type"] == t]
        n_min = sum(r.get("source") == "minimal" for r in rows if r["type"] == t)
        print(f"{t:24s} {t_all[t]:5d} {sum(vis) / len(vis):8.0%}   ({n_min} minimal)")
    print("\nwhy skipped:")
    for k, n in Counter(s["why"].split(" | ")[0].split(":")[0].split(" (")[0] for s in skips).most_common():
        print(f"  {n:4d}  {k}")


if __name__ == "__main__":
    main()
