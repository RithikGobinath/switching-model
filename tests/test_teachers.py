"""Checks for training/teachers.py: marking and comparing. No GPU or downloads needed."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import baseline as b  # noqa: E402
from training import teachers as t  # noqa: E402

LAW = [dict(id=f"q{n}", key=f"q{n}", prompt="?", choices=["ja", "nein"], gold="B", image=None, group="de") for n in range(4)]


def save(folder, model, texts, finished=True):
    path = folder / model / "legal.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(dict(id=f"q{n}", text=x, tokens=3, finished=finished)) + "\n"
                            for n, x in enumerate(texts)))


@pytest.fixture
def questions(monkeypatch):
    monkeypatch.setattr(b, "sandbox_ready", lambda: True)
    monkeypatch.setattr(t, "practice_questions", lambda bench: LAW if bench == "legal" else [])


def test_marks_and_compares(tmp_path, questions):
    save(tmp_path, "Qwen3.5-2B", ["Answer: B", "Answer: A", "Answer: A", "Answer: A"])
    save(tmp_path, "Qwen3.5-9B", ["Answer: A", "Answer: B", "Answer: B", "Answer: B"], finished=False)
    t.main(["mark", "--out", str(tmp_path)])
    found = json.loads((tmp_path / "summary.json").read_text())["law"]
    assert found["Qwen3.5-2B"]["right"] == 25 and found["Qwen3.5-2B"]["finished"] == 100
    assert found["Qwen3.5-9B"]["right"] == 75 and found["Qwen3.5-9B"]["right_and_finished"] == 0
    assert (found["Qwen3.5-9B"]["gap"]["better"], found["Qwen3.5-9B"]["gap"]["worse"]) == (3, 1)


def test_refuses_answers_to_other_questions(tmp_path, questions):
    save(tmp_path, "Qwen3.5-2B", ["Answer: B"])
    with pytest.raises(SystemExit, match="other legal questions"):
        t.main(["mark", "--out", str(tmp_path)])


def test_only_practice_questions(monkeypatch):
    items = [dict(id=str(n), key=str(n)) for n in range(200)]
    monkeypatch.setitem(b.LOADERS, "legal", lambda: items)
    picked = t.practice_questions("legal")
    assert picked and all(b.split_of("legal", i["key"]) == "dev" for i in picked)
