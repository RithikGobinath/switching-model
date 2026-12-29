"""Checks for grading, the code sandbox and question selection. No GPU or downloads needed.

    pip install pytest
    pytest
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import baseline as b  # noqa: E402

LAW = dict(choices=["i", "i and ii", "ii and iii", "None of the statements"], gold="B")
ANGLE = dict(choices=["135°", "140°", "145°", "150°"], gold="145°")
WHOLE = dict(choices=None, answer_type="integer", gold="1000", precision=None)
DECIMAL = dict(choices=None, answer_type="float", gold="1.2", precision=1.0)
LIST = dict(choices=None, answer_type="list", gold="[1, 2.5]", precision=None)


@pytest.mark.parametrize("raw", [
    ["i", "i and ii", "ii", "None"],
    "['i', 'i and ii', 'ii', 'None']",
    "['i' 'i and ii' 'ii' 'None']",
    "['i' \"it's ii\" 'ii'\n 'None']",
])
def test_choices_are_read_from_any_format(raw):
    assert len(b.parse_choices(raw, 4)) == 4


def test_wrong_number_of_choices_is_an_error():
    with pytest.raises(ValueError):
        b.parse_choices("['a', 'b']", 4)


@pytest.mark.parametrize("text, correct", [
    ("Reasoning.\nAnswer: B", True),
    ("Answer: **B**", True),
    ("**Answer:** B) i and ii", True),
    ("Answer: (B)", True),
    ("Answer: B.", True),
    ("answer: i and ii", True),
    ("Answer: option B", True),
    ("Antwort: B", True),
    ("Answer: $\\boxed{B}$", True),
    ("\\boxed{B}", True),
    ("Answer: <B>", True),
    ("Answer: C\nWait.\nAnswer: B", True),
    ("Answer: A", False),
    ("Answer: C) ii and iii", False),
    ("Answer: A and B", False),
    ("Answer: E", False),
    ("I choose B", False),
    ("<think>Answer: B</think> Answer: A", False),
])
def test_legal(text, correct):
    assert b.grade_text("legal", LAW, text)[1] is correct


@pytest.mark.parametrize("text, readable", [
    ("Answer: A", True), ("Answer: A and B", False), ("Answer: Both", False), ("No idea", False)])
def test_unreadable_answers_are_flagged(text, readable):
    assert b.grade_text("legal", LAW, text)[2] is readable


@pytest.mark.parametrize("item, text, correct", [
    (ANGLE, "Answer: C", True),
    (ANGLE, "Answer: 145°", True),
    (ANGLE, "Answer: (C) 145°", True),
    (ANGLE, "Answer: D", False),
    (WHOLE, "Answer: 1,000 g", True),
    (WHOLE, "Answer: V = 1000 g", True),
    (WHOLE, "Answer: 100", False),
    (WHOLE, "Answer: many", False),
    (DECIMAL, "Answer: 1.21 J", True),
    (DECIMAL, "Answer: 6/5", True),
    (DECIMAL, "Answer: $\\frac{6}{5}$", True),
    (DECIMAL, "Answer: -1.2", False),
    (LIST, "Answer: [1, 2.5]", True),
    (LIST, "Answer: [1, 2]", False),
])
def test_visual(item, text, correct):
    assert b.grade_text("visual", item, text)[1] is correct


TASK = dict(
    stub='from typing import List\n\ndef helper(x):\n    return x\n\n'
         'def add(a: int, b: int) -> int:\n    """Add two numbers."""\n',
    test="def check(candidate):\n    assert candidate(1, 2) == 3\n    assert candidate(3, 4) == 7\n",
    entry_point="add")


def grade_code(body):
    code = b.find_code(f"Here:\n```python\ndef add(a, b):\n{body}\n```\nDone", "add")
    return b.run_code(TASK, code)


needs_sandbox = pytest.mark.skipif(not b.sandbox_ready(), reason="bubblewrap isn't installed")


@needs_sandbox
@pytest.mark.parametrize("body, result", [
    ("    return a + b", "pass"),
    ("    return helper(a) + b", "pass"),
    ("    return a - b", "fail"),
    ("    return (", "fail"),
    ("    import sys; sys.exit(0)", "fail"),
    ("    x = bytearray(8 << 30)\n    return a + b", "fail"),
])
def test_code(body, result):
    assert grade_code(body) == result


@needs_sandbox
@pytest.mark.parametrize("root, result", [("-xs[0] / xs[1]", "pass"), ("-xs[0] / xs[1] - 5", "fail")])
def test_the_broken_published_test_is_repaired(root, result):
    published = ("def _poly(xs, x):\n    return sum(c * x ** i for i, c in enumerate(xs))\n"
                 "def check(candidate):\n    for inp in [[[-10, 2]], [[8, 4]]]:\n"
                 "        assert _poly(*candidate(*inp), inp) <= 0.0001\n")
    item = dict(stub='def find_zero(xs):\n    """Find x."""\n', entry_point="find_zero",
                test=b.repair_test(published))
    assert b.run_code(item, f"def find_zero(xs):\n    return {root}") == result


@needs_sandbox
def test_endless_code_is_stopped(monkeypatch):
    monkeypatch.setattr(b, "CODE_SECONDS", 2)
    assert grade_code("    while True: pass") == "timeout"


@needs_sandbox
def test_code_cannot_delete_files(tmp_path):
    victim = Path(__file__).with_name("victim.tmp")
    victim.write_text("keep me")
    try:
        grade_code(f"    import os\n    os.remove({str(victim)!r})\n    return a + b")
        assert victim.exists()
    finally:
        victim.unlink(missing_ok=True)


@needs_sandbox
def test_code_has_no_network():
    body = ("    import socket\n    try:\n        socket.create_connection(('1.1.1.1', 53), 2)\n"
            "        return 0\n    except OSError:\n        return a + b")
    assert grade_code(body) == "pass"


def test_missing_code_is_unreadable():
    assert b.find_code("I can't do that.", "add") is None


def test_practice_and_test_questions_never_overlap():
    items = [dict(id=str(i), key=str(i)) for i in range(3000)]
    dev = {i["id"] for i in b.choose("legal", items, "dev", 0, 0)}
    test = {i["id"] for i in b.choose("legal", items, "test", 0, 0)}
    assert not dev & test and len(dev | test) == 3000


def test_a_larger_n_only_adds_questions():
    items = [dict(id=str(i), key=str(i)) for i in range(3000)]
    small = b.choose("legal", items, "dev", 50, 0)
    assert b.choose("legal", items, "dev", 200, 0)[:50] == small
