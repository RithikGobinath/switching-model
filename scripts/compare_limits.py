#!/usr/bin/env python3
"""What would each length limit have scored? Uses one long run on practice questions.

    python baseline.py --only legal visual --n 100 --max-new-tokens 4096 --out results/limits
    python scripts/compare_limits.py results/limits

For each shorter limit, answers that would have been cut off are trimmed to that length and the
model is asked to commit to a final answer, just as baseline.py does.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import baseline as b  # noqa: E402

LIMITS = (512, 1024, 1536, 2048, 3072, 4096)


def main(folder):
    settings = json.loads((folder / "run.json").read_text())
    if settings["split"] != "dev":
        sys.exit("Choose settings on practice (dev) questions only.")
    longest = settings["max_new_tokens"]
    model, processor = b.load_model(settings["model"])
    table = {}
    for bench in b.BENCHES:
        rows = b.read_rows(folder / f"{bench}.jsonl")
        if not rows or bench in b.CODING:
            continue
        items = {i["id"]: i for i in b.LOADERS[bench]()}
        print(f"\n{bench}, {len(rows)} practice questions")
        print(f"{'limit':>7}{'score':>8}{'cut off':>9}{'right if cut':>14}{'tokens written':>16}")
        for limit in [l for l in LIMITS if l < longest] + [longest]:
            right = sum(r["correct"] for r in rows if not r["cut_off"] and r["tokens"] <= limit)
            late = [r for r in rows if r["cut_off"] or r["tokens"] > limit]
            if limit == longest:
                late_right = sum(r["correct"] for r in late)
            else:
                answers = []
                for r in late:
                    text = r["output"].rsplit("\n\nAnswer:", 1)[0] if r["cut_off"] else r["output"]
                    a = b.Answer(processor, items[r["id"]])
                    ids = processor.tokenizer(text, add_special_tokens=False)["input_ids"][:limit]
                    a.text, a.tokens = processor.tokenizer.decode(ids).rstrip("\ufffd"), len(ids)
                    answers.append(a)
                b.commit(model, processor, answers, settings["batch"], b.BATCH_TOKENS)
                late_right = sum(b.grade_text(bench, a.item, a.text)[1] for a in answers)
            tokens = sum(min(r["tokens"], limit) for r in rows)
            table.setdefault(bench, {})[limit] = dict(correct=right + late_right, questions=len(rows),
                                                      cut_off=len(late), right_if_cut=late_right,
                                                      tokens=tokens)
            print(f"{limit:>7}{100 * (right + late_right) / len(rows):>7.0f}%{len(late):>9}"
                  f"{f'{late_right}/{len(late)}':>14}{tokens:>16,}", flush=True)
    (folder / "limits.json").write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
