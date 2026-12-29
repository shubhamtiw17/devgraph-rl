from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from src.rl.sft_pack import SYSTEM

RL, SFT = Path("data/rl"), Path("data/sft")
MAX_PER_TASK = 2
CAP = 40
VAL_SHARE = 0.10


def select(rows: list[dict], max_per_task: int, cap: int, seed: int) -> list[dict]:
    by_task = defaultdict(dict)
    for r in rows:
        if r.get("reward") == 1.0:
            by_task[r["id"]].setdefault(r["completion"].strip(), r)
    rng = random.Random(seed)
    tasks = sorted(by_task)
    rng.shuffle(tasks)
    n_val = round(len(tasks) * VAL_SHARE)
    val_tasks = set(tasks[:n_val])
    per_group: Counter = Counter()
    out = []
    for uid in sorted(by_task, key=lambda u: (u in val_tasks, u)):
        answers = sorted(by_task[uid].values(), key=lambda r: len(r["completion"]))[:max_per_task]
        r0 = answers[0]
        key = (r0["project"], r0["type"])
        for r in answers:
            if per_group[key] >= cap:
                break
            per_group[key] += 1
            out.append({"id": uid, "type": r["type"], "project": r["project"], "source": "rft",
                        "split": "val" if uid in val_tasks else "train",
                        "prompt": [{"role": "system", "content": SYSTEM},
                                   {"role": "user", "content": r["prompt"]}],
                        "completion": [{"role": "assistant", "content": r["completion"].strip()}]})
    rng.shuffle(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, nargs="+", required=True,
                    help="base-model rounds only (no adapter), e.g. 1 2")
    ap.add_argument("--max-per-task", type=int, default=MAX_PER_TASK)
    ap.add_argument("--cap", type=int, default=CAP)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = []
    for n in a.rounds:
        f = RL / f"round_{n:03d}" / "rewards.jsonl"
        got = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        print(f"round {n}: {len(got)} samples, {sum(r['reward'] == 1.0 for r in got)} pass, "
              f"{len({r['id'] for r in got if r['reward'] == 1.0})} tasks with a pass")
        rows += got
    out = select(rows, a.max_per_task, a.cap, a.seed)
    SFT.mkdir(parents=True, exist_ok=True)
    (SFT / "rft_pack.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    print(f"\n{len(out)} examples from {len({r['id'] for r in out})} tasks\n")
    print(f"{'type':24s} {'train':>6s} {'val':>4s}")
    for t in sorted({r['type'] for r in out}):
        g = [r for r in out if r["type"] == t]
        print(f"{t:24s} {sum(r['split'] == 'train' for r in g):6d} {sum(r['split'] == 'val' for r in g):4d}")
    print("\nprojects:", dict(Counter(r["project"] for r in out).most_common()))
    print(f"\n-> {SFT / 'rft_pack.jsonl'}")


if __name__ == "__main__":
    main()
