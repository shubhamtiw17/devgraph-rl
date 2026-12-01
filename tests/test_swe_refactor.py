import json
from pathlib import Path

import pytest

from src.data import swe_refactor as sr

FIX = Path(__file__).parent / "fixtures" / "swe_refactor_mini.json"


def test_load_and_types():
    items = sr.load(FIX)
    assert len(items) == 4
    assert all(i.type in sr.REFACTORING_TYPES for i in items)
    assert items[0].extraField == 1          # unknown fields are kept


def test_split_is_project_disjoint():
    parts = sr.split(sr.load(FIX))
    train_p = {i.projectName for i in parts["train"]}
    test_p = {i.projectName for i in parts["test"]}
    assert train_p.isdisjoint(test_p)
    assert test_p <= sr.TEST_PROJECTS
    assert {i.uniqueId for i in parts["test"]} == {"id1", "id2"}


def test_all_projects_have_urls():
    assert sr.TEST_PROJECTS <= sr.REPO_URLS.keys()
    assert len(sr.REPO_URLS) == 18


def test_duplicate_ids_rejected(tmp_path):
    rows = json.loads(FIX.read_text())
    rows[1]["uniqueId"] = rows[0]["uniqueId"]
    p = tmp_path / "dup.json"
    p.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="duplicate"):
        sr.load(p)


def test_write_split(tmp_path):
    out = tmp_path / "split.json"
    sr.write_split(sr.load(FIX), out)
    d = json.loads(out.read_text())
    assert d["test"] == ["id1", "id2"] and d["train"] == ["id0", "id3"]
