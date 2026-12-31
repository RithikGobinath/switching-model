"""Checks for grading, the code sandbox and question selection. No GPU or downloads needed.

    pip install pytest
    pytest
"""
import sys
import types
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


@pytest.mark.parametrize("text, read", [
    ("So 50.\n\nFinal Answer:\n\nAnswer: E", "E"),
    ("### Final Answer:\n\nAnswer: 24 + 4\u03c0", "24 + 4\u03c0"),
    ("**Final Answer:**\n\n**Answer: E**", "E"),
    ("Final Answer:\nE", "E"),
    ("Final Answer: E", "E"),
    ("The answer: maybe B.\nAnswer: C", "C"),
    ("Antwort:\n\nAnswer: D", "D"),
    ("Answer: B\nAnswer:", "B"),
])
def test_a_heading_above_the_answer_is_not_the_answer(text, read):
    assert b.final_answer(text) == read


def test_regrading_fixes_old_grades_and_keeps_a_copy(monkeypatch, tmp_path):
    import json
    from scripts import regrade
    items = [dict(id=str(i), key=str(i), group="all", choices=["1", "2", "3", "4", "5"], gold="E")
             for i in range(40)]
    monkeypatch.setitem(b.LOADERS, "visual", lambda: items)
    picked = b.choose("visual", items, "test", 0, 0)
    old = [dict(id=i["id"], group="all", gold="E", read=None, correct=False, readable=False, cut_off=False,
                tokens=5, seconds=1.0, output="Final Answer:\n\nAnswer: E") for i in picked]
    (tmp_path / "run.json").write_text(json.dumps(dict(split="test", seed=0)))
    path = tmp_path / "visual.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in old))

    regrade.main(tmp_path)                              # only looks
    assert b.read_rows(path) == old
    regrade.main(tmp_path, save=True)
    assert all(r["correct"] and r["readable"] and r["read"] == "E" for r in b.read_rows(path))
    assert b.read_rows(tmp_path / "visual.before_regrade.jsonl") == old
    assert json.loads((tmp_path / "summary.json").read_text())["visual"]["score"] == 1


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


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def __call__(self, text):
        return {"input_ids": text.split()}


class FakeProcessor:
    chat_template = ""
    tokenizer = FakeTokenizer()

    def apply_chat_template(self, chat, **_):
        return chat[0]["content"][-1]["text"]


def run_fake(monkeypatch, needs, limit, size=16, full_above=10**9):
    """Runs answer_all with a pretend model that needs a set number of tokens per question."""
    seen = dict(calls=0, biggest=0)

    def write(model, processor, texts, images, max_new_tokens, allowed=None):
        seen["calls"] += 1
        seen["biggest"] = max(seen["biggest"], len(texts))
        if len(texts) > full_above:
            raise RuntimeError("CUDA driver error: out of memory")
        if allowed:
            return [(chr(options[1]), 1, False) for options in allowed]
        out = []
        for text in texts:
            if text.endswith("Answer:"):
                out.append((" 42\nmore", 5, False))
                continue
            need = needs[int(text.split()[0])] - text.count("~")
            n = min(need, max_new_tokens)
            out.append(("~" * n + ("\nAnswer: A" if n == need else ""), n, n == need))
        return out

    monkeypatch.setattr(b, "write", write)
    items = [dict(id=str(i), prompt=f"{i} q", image=None, choices=None if i % 3 == 0 else list("ABCD"))
             for i in range(len(needs))]
    saved = []
    skipped = b.answer_all(None, FakeProcessor(), items, size, limit,
                           lambda a, cut: saved.append((a.item["id"], a.text, a.tokens, cut)))
    return saved, skipped, seen


def test_every_question_is_answered_once_and_the_limit_holds(monkeypatch):
    needs = [10, 600, 5000, 1500, 512, 1024, 2048, 2049] * 5
    saved, skipped, seen = run_fake(monkeypatch, needs, limit=2048)
    assert sorted(int(s[0]) for s in saved) == list(range(40)) and not skipped
    assert seen["biggest"] <= 16
    for uid, text, tokens, cut in saved:
        need = needs[int(uid)]
        assert cut == (need > 2048)
        assert text.count("~") == min(need, 2048)
        final = b.final_answer(text)
        assert final == ("A" if not cut else "42" if int(uid) % 3 == 0 else "B")


def test_a_full_gpu_means_smaller_groups_not_lost_questions(monkeypatch):
    monkeypatch.setattr(b, "BATCH_TOKENS", 60)
    saved, skipped, _ = run_fake(monkeypatch, [700, 100] * 6, limit=1024, full_above=5)
    assert len(saved) == 12 and not skipped


def test_groups_shrink_for_long_answers():
    class A:
        def __init__(self, length):
            self.length = length
    waiting = [A(n) for n in [100] * 40 + [3000] * 7]
    groups = []
    while waiting:
        groups.append(b.take(waiting, 16, b.BATCH_TOKENS))
    assert sum(len(g) for g in groups) == 47 and max(len(g) for g in groups) == 16
    assert all(len(g) == 1 or len(g) * max(a.length for a in g) <= b.BATCH_TOKENS for g in groups)


def test_prompts_have_no_placeholder_to_copy():
    assert "<" not in b.FINISH + b.A_LETTER + b.A_VALUE


def test_both_kinds_of_memory_error_are_recognised():
    assert b.out_of_memory(RuntimeError("CUDA driver error: out of memory"))
    assert not b.out_of_memory(RuntimeError("shape mismatch"))


MBPP_TASK = dict(stub="", entry_point="add",
                 test="def assertion(out, exp, atol):\n    assert out == exp\n\n"
                      "for inp, exp in zip([[1, 2], [3, 4]], [3, 7]):\n    assertion(add(*inp), exp, 0)\n")


@needs_sandbox
@pytest.mark.parametrize("code, result", [
    ("def add(a, b):\n    return a + b", "pass"),
    ("def add(a, b):\n    return a - b", "fail"),
    ("def plus(a, b):\n    return a + b", "fail"),
    ("", "fail"),
])
def test_mbpp_code(code, result):
    assert b.run_code(MBPP_TASK, code) == result


def test_mbpp_questions(monkeypatch):
    row = dict(task_id=2, prompt="Write a function to add two numbers.", code="def add(a, b):\n    return a + b",
               test_list=["assert add(1, 2) == 3", "assert add(3, 4) == 7"], test=MBPP_TASK["test"])
    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=lambda *a, **k: [row]))
    item, = b.load_mbpp()
    assert item["entry_point"] == "add" and item["id"] == "Mbpp/2"
    assert "add(1, 2) == 3" in item["prompt"]                # the name has to be given...
    assert "add(3, 4) == 7" not in item["prompt"]            # ...but no more of the tests than needed
    row["test"] = "print('no tests')"
    with pytest.raises(ValueError):
        b.load_mbpp()
