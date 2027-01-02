"""Checks for training/own_answers.py: which questions, which answers. No GPU or downloads needed."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("peft")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import baseline as b  # noqa: E402
from training import own_answers as o  # noqa: E402
from training import train as t  # noqa: E402

needs_sandbox = pytest.mark.skipif(not b.sandbox_ready(), reason="bubblewrap isn't installed")
LAW = dict(id="law-0", **o.multiple_choice("x", "Was gilt?", ["ja", "nein", "vielleicht", "nie"], "B"))


def answer(text, finished=True):
    return dict(text=text, tokens=len(text.split()), finished=finished)


def test_law_questions_look_like_the_benchmark(monkeypatch):
    row = dict(id="1", question="Was gilt?", choices=["ja", "nein", "vielleicht", "nie"], gold=1, language="de")
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *a, **k: [row]))
    assert b.load_legal()[0]["prompt"] == LAW["prompt"]


@pytest.mark.parametrize("text, finished, right", [
    ("Weil es so ist.\n\nAnswer: B", True, True),
    ("Weil es so ist.\n\n**Antwort: B**", True, True),
    ("Weil es so ist.\n\nAnswer: C", True, False),
    ("Weil es so ist.\n\nAnswer: B", False, False),                  # ran out of room
    ("Answer: B\n\nAber vielleicht auch nicht.", True, False),        # doesn't end with the answer
    ("", True, False),
])
def test_only_right_and_finished_answers_count(text, finished, right):
    assert o.is_right(LAW, answer(text, finished)) is right


def test_open_answers_are_graded_by_value():
    q = dict(id="v", choices=None, gold="7/2")
    assert o.is_right(q, answer("Halve it.\n\nAnswer: 3.5")) and not o.is_right(q, answer("Halve it.\n\nAnswer: 4"))


@pytest.mark.parametrize("right, kept", [
    ((True, False, False, False), 0),             # could be a lucky guess
    ((True, True, False, False), 2), ((True, True, True, False), 2),
    ((True, True, True, True), 1)])               # easy, so it has little to teach
def test_lucky_guesses_are_left_out(right, kept):
    answers = [answer(f"Way {k}.\n\nAnswer: B") for k in range(4)]
    picked = o.choose(LAW, answers, right)
    assert len(picked) == kept and all(right[answers.index(a)] for a in picked)
    assert len(o.choose(dict(id="v", choices=None), answers, right)) == (1 if all(right) else min(2, sum(right)))
    assert len(o.choose(LAW, [answers[0]] * 4, (True,) * 4)) == 1     # the same answer only once


def test_a_bigger_model_is_picked_more_strictly():
    answers = [answer(f"Way {k}.\n\nAnswer: B") for k in range(2)]
    strict = dict(most=1, agree=1)
    assert len(o.choose(LAW, answers, (True, True), **strict)) == 1
    assert o.choose(LAW, answers, (True, False), **strict) == []                       # could be a lucky guess
    assert o.choose(dict(id="v", choices=None), answers, (False, True), **strict) == [answers[1]]


TESTS = ["\nassert inc(1) == 2\n", "assert inc(2) == 3", "assert inc(-1) == 0", "assert inc(0) == 1"]
CODE_ROW = dict(input="Add one.", average_test_score="1.0", unit_tests=json.dumps(TESTS),
                output="```python\ndef helper(x):\n    return x\n\ndef inc(x):\n    return helper(x) + 1\n```")


def test_code_questions_show_one_test():
    q, why = o.code_question(CODE_ROW)
    assert why is None and q["entry_point"] == "inc"
    assert "inc(1) == 2" in q["prompt"] and "inc(2)" not in q["prompt"] and "inc(2)" in q["test"]
    for bad in (dict(unit_tests=json.dumps(TESTS[:2])), dict(unit_tests="[oops"), dict(average_test_score="0.9"),
                dict(unit_tests=json.dumps([t.replace("inc", "other") for t in TESTS]))):
        assert o.code_question(CODE_ROW | bad)[0] is None
    assert o.code_question(CODE_ROW, {"inc"})[0] is None              # named like a benchmark function


@needs_sandbox
def test_picking(tmp_path):
    q = dict(id="code-0", **o.code_question(CODE_ROW)[0])
    q.pop("reference")
    good, bad = "```python\ndef inc(x):\n    return x + 1\n```", "```python\ndef inc(x):\n    return x\n```"
    (tmp_path / "questions").mkdir()
    (tmp_path / "tries").mkdir()
    o.write_rows(tmp_path / "questions/code.jsonl", [q])
    o.write_rows(tmp_path / "tries/code.jsonl", [dict(id="code-0", answers=[answer(bad), answer(good)])])
    o.write_rows(tmp_path / "questions/law.jsonl", [LAW, dict(LAW, id="law-1")])
    texts = [answer(f"Way {k}.\n\nAnswer: B") for k in range(3)]
    o.write_rows(tmp_path / "tries/law.jsonl", [dict(id="law-0", answers=texts),
                                                dict(id="law-1", answers=[*texts, answer("No.\n\nAnswer: A")])])
    o.main(["pick", "law", "code", "--out", str(tmp_path)])
    code, = b.read_rows(tmp_path / "code.jsonl")
    assert code["target"] == good and code["prompt"] == q["prompt"]
    law = b.read_rows(tmp_path / "law.jsonl")
    assert [e["question"] for e in law] == ["law-1", "law-1", "law-0"]      # the easy one last, and once
    facts = json.loads((tmp_path / "notes/law.json").read_text())
    assert facts["right_and_finished"] == 6 and facts["examples"] == 3 and facts["example_questions"] == 2
    assert facts["from_easy_questions"] == 1


def test_both_answers_to_a_question_stay_on_one_side(tmp_path):
    rows = [dict(id=f"law-{k}-{r}", question=f"law-{k}", prompt="p", target="t", tokens=1) for k in range(300) for r in (0, 1)]
    o.write_rows(tmp_path / "law.jsonl", rows)
    train, held = t.read_data(tmp_path, ("law",))
    assert len(train) + len(held) == 600 and 48 <= len(held) <= 49
    assert not {r["question"] for r in train} & {r["question"] for r in held}
