"""Checks the evaluation set itself is well formed."""

import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "eval/questions.jsonl").exists(), reason="eval set not written yet")
def test_questions_are_valid():
    docs = {
        d["id"] for d in yaml.safe_load((ROOT / "configs/documents.yaml").read_text())["documents"]
    }
    rows = [
        json.loads(line)
        for line in (ROOT / "eval/questions.jsonl").read_text().splitlines()
        if line
    ]
    assert len(rows) >= 50
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        assert r["question"].strip()
        if r["answerable"]:
            assert r["reference_answer"].strip()
            assert r["gold"], r["id"]
            for g in r["gold"]:
                assert g["doc_id"] in docs, r["id"]
                assert g["pages"] and all(isinstance(p, int) and p > 0 for p in g["pages"])
        else:
            assert r["gold"] == []
    assert sum(not r["answerable"] for r in rows) >= 8
    assert sum(r["language"] == "fr" for r in rows) >= 8
