"""RFT selection: only passing, distinct answers; val split by task; per-group cap."""
from src.rl.rft_pack import select


def _r(uid, comp, reward, typ="Extract Method", proj="pmd"):
    return {"id": uid, "completion": comp, "reward": reward, "type": typ, "project": proj, "prompt": "p"}


def test_only_passes_distinct_and_capped():
    rows = [_r("a", "x", 1.0), _r("a", "x ", 1.0), _r("a", "yy", 1.0), _r("a", "zzz", 1.0),
            _r("b", "q", 0.0)] + [_r(f"t{i}", f"c{i}", 1.0) for i in range(20)]
    out = select(rows, max_per_task=2, cap=10, seed=0)
    assert all(r["id"] != "b" for r in out)
    assert sum(r["id"] == "a" for r in out) <= 2
    assert len(out) <= 10
    tasks_val = {r["id"] for r in out if r["split"] == "val"}
    assert not tasks_val & {r["id"] for r in out if r["split"] == "train"}
