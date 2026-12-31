#!/usr/bin/env python3
"""Grade saved law and visual answers again, after a change to the grader. Needs no GPU.

    python scripts/regrade.py results/original_test          # shows what would change
    python scripts/regrade.py results/original_test --save   # also updates the results

--save keeps the old grades next to the new ones, in <benchmark>.before_regrade.jsonl.
Coding answers aren't touched, because grading them means running them.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import baseline as b  # noqa: E402


def main(folder, save=False):
    settings = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    chosen = {}
    for bench in b.BENCHES:
        path = folder / f"{bench}.jsonl"
        rows = b.read_rows(path)
        if not rows:
            continue
        chosen[bench] = b.choose(bench, b.LOADERS[bench](), settings["split"], 0, settings["seed"])
        if bench in b.CODING:
            continue
        items = {i["id"]: i for i in chosen[bench]}
        before, gained, lost, moved = sum(r["correct"] for r in rows), 0, 0, 0
        for r in rows:
            read, correct, readable = b.grade_text(bench, items[r["id"]], r["output"])
            gained += correct and not r["correct"]
            lost += r["correct"] and not correct
            moved += read != r["read"]
            r.update(read=read, correct=correct, readable=readable)
        print(f"{bench}: {before} right before, {sum(r['correct'] for r in rows)} now "
              f"({gained} gained, {lost} lost). {moved} of {len(rows)} answers are read differently, "
              f"{sum(not r['readable'] for r in rows)} can't be read.")
        if save:
            backup = folder / f"{bench}.before_regrade.jsonl"
            if not backup.exists():
                shutil.copy2(path, backup)
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    if save:
        b.report(chosen, folder)


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--save" in sys.argv[2:])
