#!/usr/bin/env python3
"""Builds the training data for the specialists. Needs no GPU.

    python training/prepare_data.py                  all three skills, up to 3,000 examples each
    python training/prepare_data.py --only law       just one

Writes data/<skill>.jsonl and data/manifest.json, which records where everything came from and
why anything was left out. Nothing that overlaps a benchmark question is kept: see Benchmarks.

    law     LEXam's open exam questions, from exams that share no multiple-choice question
            with the benchmark, plus US bar exam questions (reglab/barexam_qa)
    visual  short worked solutions from MMFineReason
    code    OpenCodeInstruct answers that passed all of their own tests
"""
import argparse
import ast
import csv
import io
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import baseline as b  # noqa: E402

SKILLS = ("law", "visual", "code")
WORDS = 10                  # sharing this many words in a row with a benchmark question means out
NEAR = 12                   # pictures differing in this many of 256 bits or fewer count as the same
MAX_ANSWER = 1500           # tokens: well inside the benchmark's 2,048, so answers get finished
MAX_PROMPT = 1200
SOURCES = dict(
    law=("LEXam-Benchmark/LEXam", "reglab/barexam_qa"),
    visual=("OpenDataArena/MMFineReason-1.8M-Qwen3-VL-235B-Thinking",),
    code=("nvidia/OpenCodeInstruct",))
# the maths sources in MMFineReason; the rest is games, captions and general web questions
MATHS = re.compile(r"mmr1|virl|mmk12|geo|euclid|openr1|open-r1|walton|we-?math", re.I)
LETTERS = "ABCDE"


# ---------------------------------------------------------------- overlap with the benchmarks

def words_of(text):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", str(text)).lower())


def runs(text, size=WORDS):
    """Every run of `size` words. A shorter text counts as one run."""
    w = words_of(text)
    if len(w) <= size:
        return {" ".join(w)} if len(w) >= 4 else set()
    return {" ".join(w[i:i + size]) for i in range(len(w) - size + 1)}


def fingerprint(image):
    """256 bits describing a picture, ignoring its margins, size and colours. None if it's blank."""
    from PIL import Image, ImageOps
    if image.mode in ("RGBA", "LA", "P"):
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    grey = image.convert("L")
    box = ImageOps.invert(grey).point(lambda v: 255 if v > 24 else 0).getbbox()
    if box is None:
        return None
    small = grey.crop(box).resize((17, 16), Image.Resampling.BILINEAR)
    p = small.tobytes()
    bits = 0
    for y in range(16):
        for x in range(16):
            bits = bits << 1 | (p[y * 17 + x] > p[y * 17 + x + 1])
    return bits


class Benchmarks:
    """Everything the training data must not overlap: all questions, practice ones included, and
    the MathVision questions left out of the sample."""

    def __init__(self, only=SKILLS):
        from datasets import load_dataset
        self.runs, self.pictures, self.names, self.exams = set(), set(), set(), set()
        for r in load_dataset("LEXam-Benchmark/LEXam", "mcq_4_choices", split="test"):
            self.runs |= runs(r["question"])
            self.exams.add(exam_of(r))
        for r in load_dataset("evalplus/humanevalplus", split="test"):
            self.runs |= runs(r["prompt"]) | runs(r["canonical_solution"])
            self.names.add(r["entry_point"].lower())
        # not used yet, but planned for the final comparison
        for r in load_dataset("evalplus/mbppplus", split="test"):
            self.runs |= runs(r["prompt"]) | runs(r["code"])
            self.names |= {n.lower() for n in re.findall(r"^def (\w+)", r["code"], flags=re.M)}
        rows = load_dataset("MathLLMs/MathVision", split="test")
        for text in rows["question"]:
            self.runs |= runs(re.sub(r"<image\d+>", " ", text))
        if "visual" in only:
            for r in rows.select_columns(["decoded_image"]):
                self.pictures.add(fingerprint(r["decoded_image"]))
            self.pictures.discard(None)

    def has_text(self, *texts):
        return any(not self.runs.isdisjoint(runs(t)) for t in texts)

    def has_picture(self, image):
        mark = fingerprint(image)
        return mark is None or any((mark ^ p).bit_count() <= NEAR for p in self.pictures)


def exam_of(row):
    """Which exam a LEXam question came from, as far as the data says."""
    return " ".join(words_of(row["course"])), str(row["year"])[:4]


# ---------------------------------------------------------------- where examples come from

# Each source yields (example, None), or (None, why it was left out).

def example(source, prompt, target, **more):
    return dict(source=source, prompt=prompt.strip(), target=target.strip(), **more)


def lexam_open(bench):
    from datasets import load_dataset
    for r in load_dataset("LEXam-Benchmark/LEXam", "open_question", split="test"):
        if exam_of(r) in bench.exams:
            yield None, "same exam as a benchmark question"
        elif len(r["answer"].strip()) < 40:
            yield None, "answer too short to learn from"
        else:
            yield example("lexam_open", f"Answer this law exam question.\n\n{r['question']}", r["answer"]), None


def bar_exam(bench):
    from huggingface_hub import HfApi, hf_hub_download
    name = "reglab/barexam_qa"
    files = [f for f in HfApi().list_repo_files(name, repo_type="dataset")
             if f.startswith("data/qa/") and f.endswith((".csv", ".tsv"))]
    if not files:
        raise ValueError(f"{name}: no question files found")
    csv.field_size_limit(10 ** 9)
    for f in files:
        text = Path(hf_hub_download(name, f, repo_type="dataset")).read_text(encoding="utf-8")
        for r in csv.DictReader(io.StringIO(text), delimiter="\t" if f.endswith(".tsv") else ","):
            yield bar_example(r)


def bar_example(r):
    why = r.get("gold_passage") or r.get("gold_passge") or ""       # the data card spells it both ways
    options = [r[f"choice_{x}"].strip() for x in "abcd"]
    if r["answer"].strip().upper() not in tuple("ABCD") or not all(options) or len(why.strip()) < 40:
        return None, "incomplete"
    setup = r.get("prompt") or ""
    setup = "" if setup.strip().lower() == "nan" else setup.strip() + "\n\n"
    listing = "\n".join(f"{l}) {o}" for l, o in zip("ABCD", options))
    prompt = ("Answer this law exam question. Exactly one option is correct.\n\n"
              f"{setup}{r['question'].strip()}\n\n{listing}\n\n{b.FINISH}{b.A_LETTER}")
    return example("barexam_qa", prompt, f"{why.strip()}\n\nAnswer: {r['answer'].strip().upper()}"), None


def fine_reason(bench):
    from datasets import load_dataset
    # "rl" is a random sample of the whole set, small enough to download
    for r in load_dataset(SOURCES["visual"][0], split="rl", streaming=True):
        yield visual_example(r)


def visual_example(r):
    if not MATHS.search(str(r["source"])):
        return None, "not maths"
    if r.get("image") is None or not r.get("is_consistent", True):
        return None, "no picture, or an unsure answer"
    answer = str(r.get("answer") or r.get("original_answer") or "").strip()
    answer = (b.unbox(answer) or answer).strip().strip("$").strip()
    work = r["qwen3vl_235b_thinking_response"]
    work = re.sub(r"</?(?:think|answer)>", "\n", work).strip()
    if not answer or len(answer) > 40 or "\n" in answer:
        return None, "no short final answer"
    question = re.sub(r"\s*<image\d*>\s*", " ", r["question"]).strip()
    kind = b.A_LETTER if re.fullmatch(r"[A-E]", answer) else b.A_VALUE
    # cut a last line that already gives the answer, so it isn't said twice
    work = re.sub(r"\n+\W*(?:final )?answer\W*[:：][^\n]*\s*$", "", work, flags=re.I).strip()
    return example(f"mmfinereason/{r['source']}", f"{question}\n\n{b.FINISH}{kind}",
                   f"{work}\n\nAnswer: {answer}", image=r["image"]), None


def open_code(bench):
    from datasets import load_dataset
    for r in load_dataset("nvidia/OpenCodeInstruct", split="train", streaming=True):
        yield code_example(r, bench.names)


def code_example(r, taken=frozenset()):
    if float(r["average_test_score"] or 0) < 1:
        return None, "failed one of its own tests"
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", r["output"], flags=re.S | re.I)
    if len(blocks) != 1:
        return None, "not exactly one code block"
    code = blocks[0].strip()
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return None, "not valid Python"
    names = {n.name.lower() for n in tree.body if isinstance(n, ast.FunctionDef)}
    if not names or "input(" in code:
        return None, "not a function"
    if names & taken:
        return None, "function named like a benchmark one"
    prompt = (f"{r['input'].strip()}\n\nReply with the whole function, including any imports, "
              "in one ```python code block.")
    return example("opencodeinstruct", prompt, f"```python\n{code}\n```"), None


READERS = dict(law=(lexam_open, bar_exam), visual=(fine_reason,), code=(open_code,))


# ---------------------------------------------------------------- putting it together

def collect(skill, bench, count_tokens, want, folder):
    """Picks up to `want` examples. Returns them, and why the others were left out."""
    kept, left_out, seen = [], Counter(), set()
    # the law sets are small, so read them whole and pick at random. The others are huge and
    # already in no special order, so stop as soon as there are enough.
    whole = skill == "law"
    for reader in READERS[skill]:
        for item, why in reader(bench):
            if item is not None:
                key = " ".join(words_of(item["prompt"]))
                if key in seen:
                    why = "repeated"
                elif bench.has_text(item["prompt"], item["target"]):
                    why = "shares wording with a benchmark"
                elif item.get("image") is not None and bench.has_picture(item["image"]):
                    why = "picture matches a benchmark"
                elif count_tokens(item["prompt"]) > MAX_PROMPT or count_tokens(item["target"]) > MAX_ANSWER:
                    why = "too long"
            if why:
                left_out[why] += 1
                continue
            seen.add(key)
            if item.get("image") is not None:
                path = folder / "pictures" / f"{len(kept)}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                b.shrink(item["image"]).save(path)
                item["image"] = f"pictures/{path.name}"
            kept.append(dict(item, tokens=count_tokens(item["target"])))
            if len(kept) >= want and not whole:
                break
    if len(kept) > want:
        left_out["more than needed"] += len(kept) - want
        kept = sorted(kept, key=lambda k: b.sha(k["prompt"]))[:want]
    return [dict(id=f"{skill}-{i}", **k) for i, k in enumerate(kept)], left_out


def main():
    p = argparse.ArgumentParser(description="Build the training data for the specialists.")
    p.add_argument("--only", nargs="+", choices=SKILLS, default=list(SKILLS))
    p.add_argument("--n", type=int, default=3000, help="most examples per skill (default 3000)")
    p.add_argument("--out", type=Path, default=Path("data"))
    args = p.parse_args()

    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(b.MODEL)
    args.out.mkdir(parents=True, exist_ok=True)
    print("Reading the benchmarks, so nothing from them gets in...", flush=True)
    bench = Benchmarks(args.only)

    path = args.out / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for skill in args.only:
        kept, left_out = collect(skill, bench, lambda t: len(tokenizer(t)["input_ids"]), args.n, args.out)
        with open(args.out / f"{skill}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(k, ensure_ascii=False) + "\n" for k in kept)
        manifest[skill] = dict(
            examples=len(kept), answer_tokens=sum(k["tokens"] for k in kept),
            sources=dict(Counter(k["source"] for k in kept).most_common()),
            left_out=dict(left_out.most_common()),
            datasets={n: HfApi().dataset_info(n).sha for n in SOURCES[skill]},
            rules=dict(words=WORDS, near=NEAR, max_answer=MAX_ANSWER, max_prompt=MAX_PROMPT))
        path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n{skill}: {len(kept)} examples, {manifest[skill]['answer_tokens']:,} answer tokens")
        for name, n in left_out.most_common():
            print(f"    left out {n:>7,}: {name}")
        if len(kept) < 500:
            print("    ! fewer than 500: too few to train a specialist on")


if __name__ == "__main__":
    main()
