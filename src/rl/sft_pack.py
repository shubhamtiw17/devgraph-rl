from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SFT = Path("data/sft")
SYSTEM = "You are an expert Java developer. Follow the requested output format exactly."
MAX_PER_PROJECT_TYPE = 60
VAL_SHARE = 0.10


def build(rows: list[dict], cap: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["project"], r["type"])].append(r)
    kept = []
    for key in sorted(groups):
        g = sorted(groups[key], key=lambda r: r["id"])
        rng.shuffle(g)
        kept += g[:cap]
    by_type = defaultdict(list)
    for r in kept:
        by_type[r["type"]].append(r)
    out = []
    for t in sorted(by_type):
        g = by_type[t]
        rng.shuffle(g)
        n_val = round(len(g) * VAL_SHARE) if len(g) >= 10 else 0
        for k, r in enumerate(g):
            out.append({"id": r["id"], "type": r["type"], "project": r["project"],
                        "source": r.get("source", "developer"),
                        "split": "val" if k < n_val else "train",
                        "prompt": [{"role": "system", "content": SYSTEM},
                                   {"role": "user", "content": r["prompt"]}],
                        "completion": [{"role": "assistant", "content": r["completion"]}]})
    rng.shuffle(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=MAX_PER_PROJECT_TYPE)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-visible", type=float, default=1.0,
                    help="keep examples whose share of SEARCH lines shown in the prompt is at least this")
    a = ap.parse_args()
    all_rows = [json.loads(l) for l in (SFT / "train.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in all_rows if r.get("visible", 0) >= a.min_visible]
    print(f"{len(all_rows)} examples, {len(rows)} with visible >= {a.min_visible}")
    for t in sorted({r['type'] for r in all_rows}):
        print(f"  {t:24s} {sum(r['type'] == t for r in rows):4d} of {sum(r['type'] == t for r in all_rows)}")
    out = build(rows, a.cap, a.seed)
    (SFT / "sft_pack.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    print(f"\n{len(rows)} examples -> {len(out)} after the cap of {a.cap} per (project, type)\n")
    print(f"{'type':24s} {'train':>6s} {'val':>4s} {'minimal':>8s}")
    for t in sorted({r['type'] for r in out}):
        g = [r for r in out if r["type"] == t]
        print(f"{t:24s} {sum(r['split'] == 'train' for r in g):6d} {sum(r['split'] == 'val' for r in g):4d} "
              f"{sum(r['source'] == 'minimal' for r in g):8d}")
    print("\nprojects:", dict(Counter(r["project"] for r in out).most_common()))
    print(f"\n-> {SFT / 'sft_pack.jsonl'}  (upload this one file to Kaggle)")


if __name__ == "__main__":
    main()
