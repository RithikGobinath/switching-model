#!/usr/bin/env python3
"""Asks the original model's bigger siblings our practice questions. No training.

    python training/teachers.py answer Qwen3.5-9B      writes the answers (GPU, vLLM)
    python training/teachers.py mark                   grades them and compares the models

Why: published work on models this small agrees on one thing. A bigger model is worth learning from
only if it is clearly better at the skill and finishes its answers within the limit. See docs/research.md.

The prompts, the limit and the grading are the benchmarks' own. But vLLM writes the answers, so these
numbers are only for comparing the siblings with each other, never with scores from baseline.py.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import baseline as b  # noqa: E402
from scripts.compare import SKILLS, gap  # noqa: E402

MODELS = ("Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B")     # the first is the one we train
TOKENS = 2048                                            # the benchmarks' own limit


def practice_questions(bench):
    return b.choose(bench, b.LOADERS[bench](), "dev", 0, 0)


def answer(args):
    """Answers every practice question once, always taking the likeliest word, as baseline.py does."""
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    name = f"Qwen/{args.model}"
    questions = {bench: practice_questions(bench) for bench in b.BENCHES}     # before the slow part
    processor = AutoProcessor.from_pretrained(name)
    model = LLM(model=name, max_model_len=8192, gpu_memory_utilization=0.92, limit_mm_per_prompt={"image": 1}, seed=0)
    letters = [processor.tokenizer.encode(f" {l}", add_special_tokens=False)[-1] for l in "ABCDE"]
    for bench in b.BENCHES:
        path = args.out / args.model / f"{bench}.jsonl"
        if path.exists():
            continue
        items = questions[bench]
        images = [b.shrink(i["image"]()) if i["image"] else None for i in items]
        prompts = [b.Answer(processor, i).prompt for i in items]

        def ask(which, texts, how):
            return [o.outputs[0] for o in model.generate(
                [dict(prompt=t, **({"multi_modal_data": {"image": images[k]}} if images[k] else {}))
                 for k, t in zip(which, texts)], how, use_tqdm=False)]

        got = ask(range(len(items)), prompts, SamplingParams(temperature=0, max_tokens=TOKENS))
        rows = [dict(id=i["id"], text=o.text, tokens=len(o.token_ids), finished=o.finish_reason == "stop")
                for i, o in zip(items, got)]
        if bench not in b.CODING:                        # out of room: ask for a final answer, as baseline.py does
            short = [k for k, r in enumerate(rows) if not r["finished"]]
            how = [SamplingParams(temperature=0, max_tokens=1, allowed_token_ids=letters[:len(items[k]["choices"])])
                   if items[k]["choices"] else SamplingParams(temperature=0, max_tokens=32) for k in short]
            texts = [f"{prompts[k]}{rows[k]['text']}\n\nAnswer:" for k in short]
            for k, o in zip(short, ask(short, texts, how) if short else []):
                rows[k]["text"] += f"\n\nAnswer: {(o.text.strip().splitlines() or [''])[0].strip()}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{args.model} {bench}: {len(rows)} answered, {sum(r['finished'] for r in rows)} finished", flush=True)


def is_right(bench, item, text):
    if bench in b.CODING:
        code = b.find_code(text, item["entry_point"])
        return code is not None and b.run_code(item, code) == "pass"
    return b.grade_text(bench, item, text)[1]


def mark(args):
    if not b.sandbox_ready():
        sys.exit("Marking coding answers runs code the model wrote. Install the sandbox first: see docs/running.md.")
    marks, done = {}, {}
    for model in MODELS:
        for bench in b.BENCHES:
            rows = b.read_rows(args.out / model / f"{bench}.jsonl")
            items = {i["id"]: i for i in practice_questions(bench)}
            if not rows:
                continue
            if {r["id"] for r in rows} != items.keys():
                sys.exit(f"{model} has answers to other {bench} questions than ours.")
            with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
                right = list(pool.map(lambda r: is_right(bench, items[r["id"]], r["text"]), rows))
            for r, ok in zip(rows, right):
                marks.setdefault(model, {})[bench, r["id"]] = ok
                done.setdefault(model, {})[bench, r["id"]] = r["finished"]
    summary = compare(marks, done)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def compare(marks, done):
    """Per skill and model: score, how many answers finished, how many were both, and the gap to our model."""
    summary = {}
    print(f"{'':<8}{'model':<12}{'right':>7}{'finished':>10}{'both':>7}   against {MODELS[0]}")
    for skill, benches in SKILLS.items():
        for model in marks:
            mine = {k: v for k, v in marks[model].items() if k[0] in benches}
            over = {k: done[model][k] for k in mine}
            if not mine:
                continue
            share = lambda flags: round(100 * sum(flags) / len(mine), 1)
            g = gap(mine, {k: v for k, v in marks.get(MODELS[0], {}).items() if k[0] in benches})
            row = dict(questions=len(mine), right=share(mine.values()), finished=share(over.values()),
                       right_and_finished=share(mine[k] and over[k] for k in mine), gap=g)
            summary.setdefault(skill, {})[model] = row
            against = "" if model == MODELS[0] or g is None else (
                f"{g['points']:+.1f} points ({g['better']} gained, {g['worse']} lost, chance {100 * g['chance']:.0f}%)")
            print(f"{skill:<8}{model:<12}{row['right']:>6.1f}%{row['finished']:>9.1f}%"
                  f"{row['right_and_finished']:>6.1f}%   {against}")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description="Ask the original model's bigger siblings our practice questions.")
    p.add_argument("step", choices=("answer", "mark"))
    p.add_argument("model", nargs="?", choices=MODELS)
    p.add_argument("--out", type=Path, default=Path("results/teachers"))
    args = p.parse_args(argv)
    if (args.step == "answer") != bool(args.model):
        p.error("answer needs a model, mark doesn't take one")
    dict(answer=answer, mark=mark)[args.step](args)


if __name__ == "__main__":
    main()
