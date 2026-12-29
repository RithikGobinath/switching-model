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
ANGLE = dict(choices=["135°", "140°", "145°", "150°", "155°"], gold="C")
PICTURES = dict(choices=list("ABCDE"), gold="C")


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
    ("B", True),
    ("B\n", True),
    ("Long reasoning that never ends\n\nAnswer: B", True),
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
    (PICTURES, "Answer: C", True),
    (PICTURES, "Answer: (C)", True),
    (PICTURES, "Answer: A", False),
])
def test_visual_choices(item, text, correct):
    assert b.grade_text("visual", item, text)[1] is correct


@pytest.mark.parametrize("gold, answer, correct", [
    ("60", "60", True), ("60", "60 cm", True), ("60", "60cm", True), ("60", "x = 60", True),
    ("60", "60.0", True), ("60", "60°", True), ("60", "$60^{\\circ}$", True), ("60", "60 bricks in total", True),
    ("60", "61", False), ("60", "60.01", False), ("60", "6", False), ("60", "many", False),
    ("1200", "1,200", True), ("0.5", "1/2", True), ("0.5", "\\frac{1}{2}", True), ("-3", "3", False),
    ("7/3", "\\frac{7}{3}", True), ("7/3", "2.333", True), ("7/3", "2.3", False),
    ("$\\boxed{\\frac{16}{7}}$", "\\boxed{\\frac{16}{7}}", True), ("\\frac{360}7", "360/7", True),
    ("4\\sqrt{2}", "4\\sqrt{2}", True), ("4\\sqrt{2}", "4√2", True), ("4\\sqrt{2}", "5.657", True),
    ("4\\sqrt{2}", "4\\sqrt{3}", False), ("4\\sqrt{2}", "4", False),
    ("$\\frac{3 \\sqrt{6}}{2}$", "\\dfrac{3\\sqrt{6}}{2}", True), ("$5+\\sqrt{19}$", "\\sqrt{19}+5", True),
    ("25\\pi", "25π", True), ("25\\pi", "78.54", True), ("25\\pi", "25", False),
    ("\\pi", "\\pi \\approx 3.14", True), ("96\\pi+120", "120 + 96\\pi \\text{ cm}^2", True),
    ("\\frac{3}{4}\\pi{inches}", "3\\pi/4", True), ("8\\sqrt{3}{squareinches}", "8\\sqrt{3}", True),
    ("$2(\\sqrt{2}-1)$", "2\\sqrt{2}-2", True), ("$\\frac{90}{23}^{\\circ}$", "90/23", True),
    ("(3,-4)", "(3, -4)", True), ("(3,-4)", "(3, 4)", False), ("1:2", "1:2", True), ("C", "C", True),
    ("$\\frac{3^{1008}-1}{3^{1009}}$", "1/3", False),
])
def test_open_answers(gold, answer, correct):
    item = dict(choices=None, gold=gold)
    assert b.grade_text("visual", item, f"Some working.\nAnswer: {answer}")[1] is correct


def test_deeply_nested_boxes_are_read():
    assert b.final_answer("So \\boxed{\\frac{\\sqrt{3}}{2}}.") == "\\frac{\\sqrt{3}}{2}"


@pytest.mark.parametrize("text", ["__import__('os')", "9**9**9**9", "sqrt(-1)", "1/0", "x+1", ""])
def test_only_plain_arithmetic_is_worked_out(text):
    assert b.value_of(text) is None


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


def test_batches_keep_every_question_and_shrink_for_long_ones():
    items = [dict(id=i, prompt="x" * n) for i, n in enumerate([100] * 40 + [7500] * 7)]
    groups = list(b.batches(items, 16))
    assert sorted(i["id"] for g in groups for i in g) == list(range(47))
    assert max(len(g) for g in groups) == 16
    assert all(len(g) * max(len(i["prompt"]) for i in g) <= b.BATCH_CHARS for g in groups)


def test_a_question_longer_than_the_limit_still_runs_alone():
    items = [dict(id=i, prompt="x" * (b.BATCH_CHARS + 1)) for i in range(2)]
    assert [len(g) for g in b.batches(items, 16)] == [1, 1]


def test_both_kinds_of_memory_error_are_recognised():
    assert b.out_of_memory(RuntimeError("CUDA driver error: out of memory"))
    assert not b.out_of_memory(RuntimeError("shape mismatch"))
