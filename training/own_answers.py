#!/usr/bin/env python3
"""Builds training data from the original model's own right answers. scripts/modal_run.py runs all three:

    python training/own_answers.py questions          collects training questions that can be graded
    python training/own_answers.py tries law          the model answers each one several times (GPU, vLLM)
    python training/own_answers.py pick               grades them and keeps right, finished answers

Why: the first adapters copied the short style of answers written by others, and got worse. Here the
model learns only from working it did itself, in the exact format the benchmarks ask for.
See experiments/1-first-training.

The third training learns from a bigger model instead: --model names who answers. Its answers are picked
more strictly, with --per-question 1 --agree 1. See docs/research.md.

Questions come from the sources below and never from our benchmarks: see Benchmarks in prepare_data.py.

    law     bar exam questions in English, and MMLU's law questions in professional German translation
    visual  the maths picture questions from MMFineReason, using only its answer keys
    code    OpenCodeInstruct problems, using only their tests
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import baseline as b  # noqa: E402
from training import prepare_data as d  # noqa: E402

SKILLS = d.SKILLS
SOURCES = dict(law=("openai/MMMLU", "cais/mmlu", "reglab/barexam_qa"), visual=d.SOURCES["visual"],
               code=d.SOURCES["code"])
MMLU_LAW = ("professional_law", "international_law", "jurisprudence")
QUESTIONS = dict(law=0, visual=4000, code=3500)     # 0 means all there are
TRIES = dict(law=8, visual=8, code=4)               # more where the model is right less often
TOKENS = 2048               # the benchmarks' own limit: an answer has to fit in it to be kept
PER_QUESTION = 2            # most answers kept for one question
AGREE = 0.5                 # share of tries that must be right for multiple choice to count
EXAMPLES = 3000             # most examples per skill, as in the first training
CHUNK = 256                 # questions answered between saves


# ---------------------------------------------------------------- 1. questions

def multiple_choice(source, question, choices, gold):
    """A law question, worded exactly as baseline.load_legal words the benchmark's."""
    choices = [str(c).strip() for c in choices]
    listing = "\n".join(f"{l}) {c}" for l, c in zip("ABCD", choices))
    return dict(source=source, choices=choices, gold=gold,
                prompt=("Answer this law exam question. Exactly one option is correct.\n\n"
                        f"{question.strip()}\n\n{listing}\n\n{b.FINISH}{b.A_LETTER}"))


def law_questions(bench):
    from datasets import load_dataset
    for r in load_dataset("openai/MMMLU", "DE_DE", split="test"):
        if r["Subject"] in MMLU_LAW:
            yield multiple_choice("mmmlu_de", r["Question"], [r[l] for l in "ABCD"], r["Answer"]), None
    # the bar exam set shares some questions with MMLU, which are already in as German ones
    german = set()
    for subject in MMLU_LAW:
        for r in load_dataset("cais/mmlu", subject, split="test"):
            german |= d.runs(r["question"])
    for r in load_dataset("csv", data_files="hf://datasets/reglab/barexam_qa/data/qa/qa.csv", split="train"):
        story = "" if str(r["prompt"] or "nan").strip().lower() in ("", "nan", "none") else f"{r['prompt'].strip()} "
        question = story + str(r["question"]).strip()
        choices = [r[f"choice_{l}"] for l in "abcd"]
        if r["answer"] not in tuple("ABCD") or any(c is None or not str(c).strip() for c in choices):
            yield None, "an option or the answer is missing"
        elif not german.isdisjoint(d.runs(question)):
            yield None, "already in as a German question"
        else:
            yield multiple_choice("barexam", question, choices, r["answer"]), None


def visual_questions(bench):
    from datasets import load_dataset
    for r in load_dataset(SOURCES["visual"][0], split="rl", streaming=True):
        yield visual_question(r)


def visual_question(r):
    found, why = d.visual_example(r)                # also checks that its answer key can be trusted
    if found is None:
        return None, why
    gold = found["target"].rsplit("Answer: ", 1)[1].strip()
    choices = None
    if re.fullmatch(r"[A-E]", gold):
        question = found["prompt"].rsplit(f"\n\n{b.FINISH}", 1)[0]
        options = dict(d.OPTION.findall(question))
        if list(options) != list("ABCDE"[:len(options)]) or gold not in options:
            return None, "options out of order"
        choices = list(options.values())
    return dict(source=found["source"], prompt=found["prompt"], choices=choices, gold=gold, image=found["image"]), None


def code_questions(bench):
    from datasets import load_dataset
    for r in load_dataset(SOURCES["code"][0], split="train", streaming=True):
        yield code_question(r, bench.names)


def code_question(r, taken=frozenset()):
    found, why = d.code_example(r, taken)
    if found is None:
        return None, why
    try:
        tests = [t.strip() for t in json.loads(r["unit_tests"])]
    except (ValueError, TypeError, AttributeError):
        return None, "tests can't be read"
    if len(tests) < 4 or not all(t.startswith("assert") and len(t) < 600 for t in tests):
        return None, "too few plain tests"
    code = re.search(r"```python\n(.*)\n```", found["target"], flags=re.S).group(1)
    defined = re.findall(r"^def (\w+)", code, flags=re.M)
    named = next((n for n in re.findall(r"(\w+)\s*\(", tests[0]) if n in defined), None)
    if named is None:
        return None, "can't tell which function is tested"
    # worded as baseline.load_mbpp words the benchmark's. Only the first test is shown
    prompt = ("Write this Python function. Reply with the whole function, including any imports, in one "
              f"```python code block.\n\n{r['input'].strip()}\n\nIt must pass this test:\n\n```python\n{tests[0]}\n```")
    return dict(source="opencodeinstruct", prompt=prompt, choices=None, gold=None, entry_point=named,
                test="\n".join(tests), reference=code), None


READERS = dict(law=law_questions, visual=visual_questions, code=code_questions)


def collect(skill, bench, count_tokens, want, folder):
    """Up to `want` questions that share nothing with a benchmark, and why others were left out."""
    kept, left_out, seen = [], Counter(), set()
    found = READERS[skill](bench)
    if skill == "law":                              # small, and sorted by subject. The others are already mixed
        found = sorted(found, key=lambda f: b.sha(f[0]["prompt"] if f[0] else ""))
    for q, why in found:
        if q is not None:
            key = " ".join(d.words_of(q["prompt"]))
            if key in seen:
                why = "repeated"
            elif bench.has_text(q["prompt"], q.pop("reference", "")):
                why = "shares wording with a benchmark"
            elif q.get("image") is not None and bench.has_picture(q["image"]):
                why = "picture matches a benchmark"
            elif count_tokens(q["prompt"]) > d.MAX_PROMPT:
                why = "too long"
        if why:
            left_out[why] += 1
            continue
        seen.add(key)
        if q.get("image") is not None:
            path = folder / "pictures" / f"{len(kept)}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            b.shrink(q["image"]).save(path)
            q["image"] = f"pictures/{path.name}"
        kept.append(dict(id=f"{skill}-{len(kept)}", **q))
        if want and len(kept) >= want:
            break
    return kept, left_out


def questions(args):
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(b.MODEL)
    (args.out / "questions").mkdir(parents=True, exist_ok=True)
    print("Reading the benchmarks, so nothing from them gets in...", flush=True)
    bench = d.Benchmarks(args.only)
    for skill in args.only:
        kept, left_out = collect(skill, bench, lambda t: len(tokenizer(t)["input_ids"]),
                                 args.n or QUESTIONS[skill], args.out)
        write_rows(args.out / "questions" / f"{skill}.jsonl", kept)
        note(args.out, skill, questions=len(kept), left_out=dict(left_out.most_common()),
             question_sources=dict(Counter(k["source"].split("/")[0] for k in kept).most_common()),
             datasets={n: HfApi().dataset_info(n).sha for n in SOURCES[skill]})
        print(f"\n{skill}: {len(kept)} questions", flush=True)
        for name, n in left_out.most_common():
            print(f"    left out {n:>7,}: {name}", flush=True)


# ---------------------------------------------------------------- 2. tries

def tries(args):
    """Answers every question several times. Safe to stop and rerun."""
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    skill, = args.only
    times = args.tries or TRIES[skill]
    todo = b.read_rows(args.out / "questions" / f"{skill}.jsonl")
    todo = todo[:args.n] if args.n else todo
    path = args.out / "tries" / f"{skill}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = b.read_rows(path)
    write_rows(path, rows)                          # drops a line cut short when it was stopped
    done = {r["id"] for r in rows}
    todo = [q for q in todo if q["id"] not in done]
    print(f"{skill}: {len(todo)} questions to answer {times} times each, {len(done)} already done", flush=True)
    if not todo:
        return
    processor = AutoProcessor.from_pretrained(args.model)
    model = LLM(model=args.model, max_model_len=d.MAX_PROMPT + b.MAX_PIXELS // 1024 + TOKENS + 200,
                gpu_memory_utilization=0.9, limit_mm_per_prompt={"image": 1}, seed=args.seed)
    how = SamplingParams(n=times, temperature=args.temperature, top_p=0.95, max_tokens=TOKENS, seed=args.seed)
    start, written = time.time(), 0
    with path.open("a", encoding="utf-8") as f:
        for at in range(0, len(todo), CHUNK):
            part, asked = todo[at:at + CHUNK], []
            for q in part:
                image = b.shrink(Image.open(args.out / q["image"])) if q.get("image") else None
                # the very same prompt the benchmarks use
                text = b.Answer(processor, dict(prompt=q["prompt"], image=(lambda i=image: i) if image else None)).prompt
                asked.append(dict(prompt=text, **({"multi_modal_data": {"image": image}} if image else {})))
            for q, got in zip(part, model.generate(asked, how, use_tqdm=False)):
                answers = [dict(text=o.text, tokens=len(o.token_ids), finished=o.finish_reason == "stop")
                           for o in got.outputs]
                written += sum(a["tokens"] for a in answers)
                f.write(json.dumps(dict(id=q["id"], answers=answers), ensure_ascii=False) + "\n")
            f.flush()
            spent = time.time() - start
            print(f"  {skill}: {at + len(part)}/{len(todo)}   {written / spent:,.0f} tokens/s   "
                  f"about {spent / (at + len(part)) * (len(todo) - at - len(part)) / 60:.0f} min left", flush=True)


# ---------------------------------------------------------------- 3. pick

def is_right(q, answer):
    """Right, finished, and ending the way the benchmarks ask for."""
    text = answer["text"].strip()
    if not answer["finished"] or not text or "\ufffd" in text:
        return False
    if q.get("test"):
        code = b.find_code(text, q["entry_point"])
        return code is not None and b.run_code(dict(stub="", test=q["test"], entry_point=q["entry_point"]), code) == "pass"
    if not re.match(r"\W*(?:final\s+)?(?:answer|antwort)\W{0,4}:", text.splitlines()[-1], flags=re.I):
        return False
    return b.grade_text("", q, text)[1]


def choose(q, answers, right, most=PER_QUESTION, agree=AGREE):
    """Which answers to learn from: up to `most` different ones, but only one if every try was right,
    because an easy question has little to teach.

    With four options a wrong line of thought still ends on the right letter one time in four. So
    multiple choice only counts if enough of the tries were right: `agree` is the smallest share."""
    good = [a for a, ok in zip(answers, right) if ok]
    if q.get("choices") and len(good) < agree * len(answers):
        return []
    good = list({a["text"].strip(): a for a in good}.values())
    most = 1 if all(right) else most
    return sorted(good, key=lambda a: b.sha(q["id"] + a["text"]))[:most]


def pick(args):
    if set(args.only) & {"code"} and not b.sandbox_ready():
        sys.exit("Picking coding answers runs code the model wrote. Install the sandbox first: see docs/running.md.")
    for skill in args.only:
        asked = {q["id"]: q for q in b.read_rows(args.out / "questions" / f"{skill}.jsonl")}
        rows = b.read_rows(args.out / "tries" / f"{skill}.jsonl")
        pairs = [(asked[r["id"]], a) for r in rows for a in r["answers"]]
        with ThreadPoolExecutor(args.workers) as pool:
            marks = iter(list(pool.map(lambda p: is_right(*p), pairs)))
        kept, right_of, finished = [], Counter(), 0
        for r in rows:
            q, right = asked[r["id"]], [next(marks) for _ in r["answers"]]
            right_of[sum(right)] += 1
            finished += sum(a["finished"] for a in r["answers"])
            for rank, a in enumerate(choose(q, r["answers"], right, args.per_question, args.agree)):
                kept.append((all(right), rank, b.sha(q["id"]), dict(
                    id=f"{q['id']}-{rank}", question=q["id"], source=q["source"], prompt=q["prompt"],
                    target=a["text"].strip(), tokens=a["tokens"], **({"image": q["image"]} if q.get("image") else {}))))
        found = len(kept)
        # questions it only sometimes gets right come first, then easy ones, until there are enough
        easy = {e["question"] for always, _, _, e in kept if always}
        kept = [e for *_, e in sorted(kept, key=lambda k: k[:3])][:EXAMPLES]
        write_rows(args.out / f"{skill}.jsonl", kept)
        lengths = sorted(e["tokens"] for e in kept) or [0]
        note(args.out, skill, answered=len(rows), tries=len(pairs), finished=finished,
             right_and_finished=sum(k * n for k, n in right_of.items()),
             questions_by_right_tries={str(k): right_of[k] for k in sorted(right_of)},
             usable_answers=found, examples=len(kept), example_questions=len({e["question"] for e in kept}),
             from_easy_questions=sum(e["question"] in easy for e in kept),
             example_sources=dict(Counter(e["source"].split("/")[0] for e in kept).most_common()),
             answer_tokens=sum(lengths), median_tokens=lengths[len(lengths) // 2],
             rules=dict(model=args.model, tries=max((len(r["answers"]) for r in rows), default=0),
                        temperature=args.temperature, tokens=TOKENS, per_question=args.per_question, agree=args.agree))
        print(f"{skill}: {len(rows)} questions, {finished}/{len(pairs)} answers finished, "
              f"{sum(k * n for k, n in right_of.items())} right. Kept {len(kept)} from "
              f"{len({e['question'] for e in kept})} questions, {sum(e['question'] in easy for e in kept)} of them easy, median {lengths[len(lengths) // 2]} tokens", flush=True)


# ---------------------------------------------------------------- shared

def write_rows(path, rows):
    half = path.with_suffix(".tmp")
    with half.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    half.replace(path)


def note(folder, skill, **facts):
    """Adds to the record of how the data was made. One file per skill, so jobs can run side by side."""
    path = folder / "notes" / f"{skill}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    path.write_text(json.dumps(known | facts, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description="Build training data from the model's own right answers.")
    p.add_argument("step", choices=("questions", "tries", "pick"))
    p.add_argument("only", nargs="*", metavar="skill", help="law, visual, code (default: all)")
    p.add_argument("--n", type=int, default=0, help="at most this many questions per skill")
    p.add_argument("--tries", type=int, help="default: " + ", ".join(f"{k} {v}" for k, v in TRIES.items()))
    p.add_argument("--model", default=b.MODEL, help="who answers (default: the original model)")
    p.add_argument("--per-question", type=int, default=PER_QUESTION, help="most answers kept for one question")
    p.add_argument("--agree", type=float, default=AGREE,
                   help="share of tries that must be right for a multiple choice question to count")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("own"))
    args = p.parse_args(argv)
    args.only = args.only or list(SKILLS)
    if not set(args.only) <= set(SKILLS):
        p.error(f"choose from {', '.join(SKILLS)}")
    if args.step == "tries" and len(args.only) != 1:
        p.error("tries needs exactly one skill")
    dict(questions=questions, tries=tries, pick=pick)[args.step](args)


if __name__ == "__main__":
    main()
    # stopping a large download early leaves its helpers waiting forever, so don't wait for them
    sys.stdout.flush()
    os._exit(0)
