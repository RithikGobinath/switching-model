"""Tests for the training data and the training itself. No GPU or downloads needed."""
import json
import os
import signal
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("peft")
pytest.importorskip("transformers")
import baseline as b  # noqa: E402
from training import prepare_data as d  # noqa: E402
from training import train as t  # noqa: E402

LONG = "Ein Verkäufer liefert dem Käufer eine mangelhafte Sache und verweigert danach jede weitere Leistung"


# ---------------------------------------------------------------- data

class FakeBench:
    def __init__(self, *texts, pictures=(), exams=(), names=()):
        self.runs = set().union(*map(d.runs, texts)) if texts else set()
        self.pictures, self.exams, self.names = set(pictures), set(exams), set(names)
    has_text = d.Benchmarks.has_text
    has_picture = d.Benchmarks.has_picture


@pytest.mark.parametrize("text, found", [
    (f"Neue Frage. {LONG.upper()}! Was gilt?", True),
    (" ".join(LONG.split()[:10]), True),
    (" ".join(LONG.split()[:9]) + " etwas anderes", False),
    ("Something else entirely, with no words in common at all between the two of them.", False),
])
def test_shared_wording_is_found(text, found):
    assert FakeBench(LONG).has_text("harmless", text) is found


def drawing(size=300, shift=0, line=6, kind="house"):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (size + shift, size), "white")
    p, s = ImageDraw.Draw(im), size / 300
    at = lambda *xy: [(x * s + shift, y * s) for x, y in xy]    # noqa: E731
    if kind == "house":
        p.line(at((50, 250), (50, 120), (150, 40), (250, 120), (250, 250), (50, 250)), fill="black", width=line)
        p.rectangle(at((120, 170), (180, 250)), fill="blue")
    else:
        p.ellipse(at((40, 40), (260, 260)), outline="black", width=line)
        p.line(at((150, 150), (150, 40)), fill="black", width=line)
    return im


def test_copies_of_a_picture_are_found_and_others_are_not():
    from PIL import Image
    bench = FakeBench(pictures=[d.fingerprint(drawing())])
    assert bench.has_picture(drawing(600, line=12))             # larger
    assert bench.has_picture(drawing(shift=80))                 # wider margin
    assert bench.has_picture(drawing().convert("L"))            # no colour
    assert not bench.has_picture(drawing(kind="clock"))
    assert bench.has_picture(Image.new("RGB", (50, 50), "white"))   # blank: can't tell, so leave it out


@pytest.mark.parametrize("raw, clean", [
    ("Der Heiligungs-\ndienst und der Leitungs- \ndienst.", "Der Heiligungsdienst und der Leitungsdienst."),
    ("Die Rechts- und\nHandlungsf\u00e4higkeit fehlt.", "Die Rechts- und Handlungsf\u00e4higkeit fehlt."),
    ("Die Rechts-\nund Handlungsf\u00e4higkeit.", "Die Rechts- und Handlungsf\u00e4higkeit."),
    ("Kein Vertrag. (1)\nEine Anfechtung (0.5)\n- Irrtum (2 Punkte)", "Kein Vertrag.\nEine Anfechtung\n- Irrtum"),
    ("Es braucht eine Bewilligung (1). Das Gesuch (\u00a7 312 PBG) (1).", "Es braucht eine Bewilligung. Das Gesuch (\u00a7 312 PBG)."),
    ("Nach Art. 5 (1), auch Abs. 2 (3).", "Nach Art. 5 (1), auch Abs. 2 (3)."),
    ("Siehe Art. 5 (1)\n\nund \u00a7 7 (2)", "Siehe Art. 5 (1)\n\nund \u00a7 7 (2)"),
    ("Pros:\n- quick\n- cheap\n1. First\na) then", "Pros:\n- quick\n- cheap\n1. First\na) then"),
])
def test_leftovers_from_exam_papers_are_removed(raw, clean):
    assert d.tidy(raw) == clean


WORK = "### Setup\nThe whole is 24 and the picture shows it cut into two equal parts, so each part is half of 24."


def visual(marked="12", **more):
    return dict(dict(source="MMK12", question="<image>Find x.", image=drawing(), answer="\\boxed{12}", is_consistent=True,
                     qwen3vl_235b_thinking_response=f"<think>\nOkay, hmm.\n</think>\n\n{WORK}\n\n---\n\n"
                                                    f"Therefore, the final answer is <answer>{marked}</answer>."), **more)


def test_visual_example_keeps_only_the_write_up():
    e, why = d.visual_example(visual())
    assert why is None and e["target"] == f"{WORK}\n\nAnswer: 12"
    assert e["prompt"] == f"Find x.\n\n{b.FINISH}{b.A_VALUE}"
    for bad in (dict(source="GameQA-140K"), dict(image=None), dict(is_consistent=False), dict(answer="13"),
                dict(qwen3vl_235b_thinking_response="<think>x</think>12")):
        assert d.visual_example(visual(**bad))[0] is None


@pytest.mark.parametrize("marked, key, answer", [
    ("C", "C", "C"), ("(C)", "24", "C"), ("C", "24 yuan", "C"), ("C", "30", None), ("C", "B", None),
    ("24", "24", None),                             # a value, though the question has options
    ("E", "E", None),                               # not one of the options
])
def test_the_answer_has_to_match_the_key_when_there_are_options(marked, key, answer):
    q = "<image>What was the price? Options:\n(A) 20 yuan\n(B) 30 yuan\n(C) 24 yuan"
    e, _ = d.visual_example(visual(marked, question=q, answer=key))
    assert (e and e["target"][-1]) == answer
    if e:
        assert e["prompt"].endswith(b.A_LETTER)


@pytest.mark.parametrize("change, kept", [
    ({}, True), (dict(average_test_score="0.9"), False), (dict(output="no code"), False),
    (dict(output="```python\ndef f(:\n```"), False), (dict(output="```python\nx = 1\n```"), False),
    (dict(output="```python\ndef is_prime(n):\n    return True\n```"), False),
])
def test_code_example(change, kept):
    row = dict(dict(input="Add one.", average_test_score="1.0",
                    output="Sure:\n```python\ndef inc(x):\n    return x + 1\n```\nDone."), **change)
    e, why = d.code_example(row, {"is_prime"})
    assert (e is not None) is kept and (why is None) is kept
    if kept:
        assert e["target"] == "```python\ndef inc(x):\n    return x + 1\n```"


def test_collecting_leaves_out_what_it_should(monkeypatch, tmp_path):
    def rows(_):
        for i in range(30):
            yield d.example("s", f"Question number {i}", "fine", image=drawing(kind="clock")), None
        yield d.example("s", "Question number 3", "fine"), None
        yield d.example("s", f"Copied: {LONG}", "fine"), None
        yield d.example("s", "With a known picture", "fine", image=drawing()), None
        yield d.example("s", "Endless", "word " * 5000), None
        yield None, "incomplete"
    monkeypatch.setitem(d.READERS, "visual", (rows,))
    bench = FakeBench(LONG, pictures=[d.fingerprint(drawing())])
    kept, out = d.collect("visual", bench, lambda s: len(s.split()), 100, tmp_path)
    assert len(kept) == 30 and all((tmp_path / k["image"]).exists() for k in kept)
    assert set(out) == {"repeated", "shares wording with a benchmark", "picture matches a benchmark",
                        "too long", "incomplete"}
    assert len(d.collect("visual", bench, lambda s: 1, 7, tmp_path)[0]) == 7


# ---------------------------------------------------------------- training

@pytest.fixture
def setup(monkeypatch, tmp_path):
    """Three small data sets and a tiny model."""
    from tiny import tiny_model
    monkeypatch.setattr(b, "load_model", lambda name, adapter=None: tiny_model())
    monkeypatch.setattr(b, "model_revision", lambda name: "tiny")
    data = tmp_path / "data"
    (data / "pictures").mkdir(parents=True)
    drawing(64).save(data / "pictures" / "0.png")
    for skill, answer in (("law", "Answer: B"), ("visual", "Answer: 12"), ("code", "return 1")):
        rows = [dict(id=f"{skill}-{i}", source="s", prompt=f"{skill} {i}", target=answer, tokens=9)
                for i in range(40)]
        if skill == "visual":
            rows = [dict(r, image="pictures/0.png") for r in rows]
        (data / f"{skill}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(t, "SAVE_EVERY", 2)

    def run(skill, name, *more):
        out = tmp_path / name
        t.main([skill, "--data", str(data), "--out", str(out), "--lr", "0.01", "--rank", "4", "--group", "6", *more])
        return out
    return run


def weights(folder):
    from safetensors.torch import load_file
    return load_file(folder / "adapter_model.safetensors")


def test_it_learns_and_the_shared_rival_is_exactly_three_times_as_big(setup):
    size = {}
    for skill in ("law", "visual", "shared"):
        out = setup(skill, skill, "--epochs", "4")
        log = json.loads((out / "train.json").read_text())
        before, after = log["held_back"]["before"], log["held_back"]["after"]
        assert set(after) == set(t.SKILLS if skill == "shared" else [skill])
        assert all(after[k] < 0.85 * before[k] for k in after)      # random and mostly frozen, so not far
        w = weights(out)
        assert not any("visual" in n for n in w) and any("in_proj_qkv" in n for n in w)
        size[skill] = sum(q.numel() for q in w.values())
        assert not (out / "unfinished.pt").exists()
    assert size["shared"] == 3 * size["law"] == 3 * size["visual"]


def test_stopping_and_carrying_on_changes_nothing(setup, monkeypatch, capsys):
    import torch
    whole = weights(setup("law", "whole", "--epochs", "2"))
    real, calls = t.answer_loss, []

    def interrupted(*args):
        calls.append(1)
        if len(calls) in (20, 47):                  # in the middle of an update, after the first check
            os.kill(os.getpid(), signal.SIGINT)
        return real(*args)
    monkeypatch.setattr(t, "answer_loss", interrupted)
    for _ in range(3):
        out = setup("law", "parts", "--epochs", "2")
    assert capsys.readouterr().out.count("Stopped and saved") == 2
    assert len(json.loads((out / "train.json").read_text())["losses"]) == 12
    parts = weights(out)
    assert whole.keys() == parts.keys() and all(torch.equal(whole[k], parts[k]) for k in whole)
    with pytest.raises(SystemExit, match="different settings"):
        setup("law", "parts", "--epochs", "3")


def test_a_trial_saves_nothing(setup, capsys):
    assert not setup("code", "trial", "--trial").exists()
    assert "Nothing was saved" in capsys.readouterr().out


def test_the_loss_is_the_usual_one_and_counts_only_the_answer(tmp_path):
    import torch
    from tiny import tiny_model
    model, processor = tiny_model()
    model = t.add_adapter(model, 2)
    drawing(64).save(tmp_path / "p.png")
    inputs, start = t.encode(processor, dict(prompt="Hi", target="Answer: B", image="p.png"), tmp_path)
    labels = inputs["input_ids"].clone()
    labels[:, :start] = -100
    ours = t.answer_loss(model, inputs, start) / (labels != -100).sum()
    theirs = model(**inputs, labels=labels).loss
    assert torch.isclose(ours, theirs, atol=1e-4)
    assert processor.tokenizer.decode(inputs["input_ids"][0, start:]) == "Answer: B<|im_end|>"


def test_a_trained_adapter_can_be_scored(setup, monkeypatch, tmp_path):
    import torch
    from peft import PeftModel
    from tiny import tiny_model
    out = setup("law", "law")
    ids = torch.tensor([[5, 6, 7, 8]])
    plain, apart, merged = tiny_model()[0], tiny_model()[0], tiny_model()[0]
    apart = PeftModel.from_pretrained(apart, str(out)).eval()
    merged = PeftModel.from_pretrained(merged, str(out)).merge_and_unload().eval()
    with torch.no_grad():
        a, m, o = (x(input_ids=ids).logits for x in (apart, merged, plain))
    assert torch.allclose(a, m, atol=1e-3) and not torch.allclose(a, o, atol=1e-1)

    assert b.adapter_id(None) is None and b.adapter_id(out).startswith("law:")
    folder = tmp_path / "scores"
    folder.mkdir()
    (folder / "run.json").write_text(json.dumps(dict(split="test")))       # an older run, before adapters
    b.check_settings(folder, dict(split="test", adapter=None))
    with pytest.raises(SystemExit, match="adapter"):
        b.check_settings(folder, dict(split="test", adapter=b.adapter_id(out)))
