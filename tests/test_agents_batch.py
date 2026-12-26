"""Batch round-trip without Docker or a model."""
import json
from types import SimpleNamespace

from src.agents import batch
from src.agents.pipeline import start
from src.agents.prompts import Context


def test_pick_tasks_round_robin_over_types(monkeypatch):
    items = [SimpleNamespace(uniqueId=f"{t}{k}", type=t, projectName=f"p{k}", split="train")
             for t in ("Move Method", "Inline Method", "Extract Method") for k in range(3)]
    items.append(SimpleNamespace(uniqueId="z", type="Move Method", projectName="q", split="test"))
    monkeypatch.setattr(batch, "load", lambda: items)
    picked = batch.pick_tasks(4)
    assert len({p.type for p in picked[:3]}) == 3 and all(p.split == "train" for p in picked)
    six = batch.pick_tasks(6)
    assert six[0].projectName != six[3].projectName    # projects rotate within a type


def test_states_and_batch_files(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "RUNS", tmp_path)
    states = {u: start(u, Context("Move Method", "d"), "multi") for u in ("a", "b")}
    batch.save_states("r", states)
    back = batch.load_states("r")
    assert set(back) == {"a", "b"} and back["a"].stage == "plan"
    out = batch.write_batch("r", back)
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert out.name == "batch_r_001.jsonl" and {r["id"] for r in rows} == {"a", "b"}
    assert all(r["stage"] == "plan" and "Planner" in r["prompt"] for r in rows)
