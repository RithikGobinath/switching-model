"""Checks for scripts/compare.py, with made-up answers."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare  # noqa: E402


def answers(folder, version, bench, marks):
    path = folder / version / f"{bench}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(dict(id=f"q{k}", correct=m == "1")) + "\n" for k, m in enumerate(marks)))


@pytest.mark.parametrize("better, worse, chance", [
    (0, 0, 1.0), (5, 5, 1.0), (1, 0, 1.0), (6, 0, 2 / 64), (0, 6, 2 / 64), (8, 2, 2 * 56 / 1024)])
def test_chance(better, worse, chance):
    assert compare.by_chance(better, worse) == pytest.approx(chance)


def test_switching_uses_the_right_specialist(tmp_path, capsys):
    for bench in compare.b.BENCHES:
        answers(tmp_path, "original", bench, "1000")
        answers(tmp_path, "shared", bench, "1100")
        for specialist in ("law", "visual", "code"):
            mine = compare.SPECIALIST[bench] == specialist
            answers(tmp_path, specialist, bench, "0111" if mine else "0000")
    result = compare.main(tmp_path)
    assert result["scores"]["switching"] == dict(law=75, visual=75, coding=75)
    assert result["scores"]["law"] == dict(law=75, visual=0, coding=0)
    assert result["gaps"]["original"]["law"] == dict(questions=4, better=3, worse=1, points=50, chance=0.625)
    assert result["gaps"]["shared"]["coding"]["questions"] == 8          # both coding benchmarks together
    assert result["gaps"]["shared"]["all"]["questions"] == 16
    assert json.loads((tmp_path / "comparison.json").read_text()) == result
    assert "75.0%" in capsys.readouterr().out


def test_unfinished_parts_are_left_out(tmp_path, capsys):
    answers(tmp_path, "original", "legal", "10")
    answers(tmp_path, "law", "legal", "11")
    result = compare.main(tmp_path)
    assert result["gaps"]["original"]["law"]["better"] == 1
    assert "visual" not in result["gaps"]["original"] and "shared" not in result["gaps"]
    assert "not finished yet" in capsys.readouterr().out


def test_needs_the_original(tmp_path):
    with pytest.raises(SystemExit):
        compare.main(tmp_path)
