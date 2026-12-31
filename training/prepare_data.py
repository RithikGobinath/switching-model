#!/usr/bin/env python3
"""Builds the training data for the specialists. Needs no GPU.

    python training/prepare_data.py                  all three skills, up to 3,000 examples each
    python training/prepare_data.py --only law       just one

Writes data/<skill>.jsonl and data/manifest.json, which records where everything came from and
why anything was left out. Nothing that overlaps a benchmark question is kept: see Benchmarks.

    law     LEXam's open exam questions, except those from the same exam as a benchmark question
    visual  short worked solutions from MMFineReason
    code    OpenCodeInstruct answers that passed all of their own tests
"""
import argparse
import ast
import json
import os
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
# tokens: well inside the benchmark's 2,048. Shortest for visual, where the model rarely finishes
MAX_ANSWER = dict(law=1500, visual=1000, code=1500)
MAX_PROMPT = 1200
SOURCES = dict(
    law=("LEXam-Benchmark/LEXam",),
    visual=("OpenDataArena/MMFineReason-1.8M-Qwen3-VL-235B-Thinking",),
    code=("nvidia/OpenCodeInstruct",))
# the maths sources in MMFineReason; the rest is games, captions and general web questions
MATHS = re.compile(r"mmr1|virl|mmk12|geo|euclid|openr1|open-r1|walton|we-?math", re.I)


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
    for split in ("test", "dev"):                   # neither is used by our benchmark
        for r in load_dataset("LEXam-Benchmark/LEXam", "open_question", split=split):
            answer = tidy(r["answer"])
            if exam_of(r) in bench.exams:
                yield None, "same exam as a benchmark question"
            elif len(answer) < 40:
                yield None, "answer too short to learn from"
            else:
                yield example("lexam_open", f"Answer this law exam question.\n\n{r['question']}", answer), None


def tidy(text):
    """Removes what's left of the exam papers' layout: split words, wrapped lines, points awarded."""
    text = re.sub(r"(\w)-[ \t]*\n[ \t]*(?!(?:und|oder|bzw|and|or)\b)([a-z\u00e4\u00f6\u00fc\u00df])", r"\1\2", text.replace("\r", ""))
    # a number in brackets that ends a line is a score, unless it follows a number, as in 'Art. 5 (1)'
    text = re.sub(r"(?<=[^\d\s])[ \t]*\((?:\d{1,2}(?:[.,]\d)?|\u00bd)[ \t]*(?:Punkte?|P\.?|points?|pts?\.?)?\)[ \t]*(?=\n|$)",
                  "", text, flags=re.I)
    # the same inside a line, just before a full stop: 'Bewilligung (1). Das Gesuch'
    text = re.sub(r"(?<=[^\W\d]|\))[ \t]*\((?:\d{1,2}(?:[.,]\d)?|\u00bd)[ \t]*(?:Punkte?|P)?\)(?=[.;,](?:\s|$))", "", text)
    # join a line to the next, unless it ends a sentence or the next one starts a new point
    text = re.sub(r"(?<![\n.:;!?])[ \t]*\n(?![ \t]*(?:\n|[-\u2013\u2022*\u25aa\uf0b7]|\(?(?:\d{1,2}|[a-z]|[ivx]+)[.)]))", " ", text)
    return re.sub(r"[ \t]{2,}", " ", re.sub(r"\n{3,}", "\n\n", text)).strip()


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
    # long, rambling thoughts come first, then a clean write-up. Only the write-up is worth copying
    work = r["qwen3vl_235b_thinking_response"].split("</think>")[-1]
    marked = re.findall(r"<answer>(.*?)</answer>", work, flags=re.S)
    if len(marked) != 1:
        return None, "no single marked answer"
    question = re.sub(r"\s*<image\d*>\s*", " ", r["question"]).strip().removeprefix("/n").strip()
    answer = agreed_answer(question, marked[0], str(r.get("answer") or ""))
    if answer is None:
        return None, "the solution and the answer key disagree"
    work = re.sub(r"[^\n]*<answer>.*?</answer>[^\n]*", "", work, flags=re.S)
    work = re.sub(r"(?:\s|---)+$", "", work).strip()
    if len(work) < 80:
        return None, "no working shown"
    kind = b.A_LETTER if re.fullmatch(r"[A-E]", answer) else b.A_VALUE
    return example(f"mmfinereason/{r['source']}", f"{question}\n\n{b.FINISH}{kind}",
                   f"{work}\n\nAnswer: {answer}", image=r["image"]), None


OPTION = re.compile(r"(?:^|[\s(])([A-E])[).:]\s*(.+?)(?=\s*\(?[A-E][).:]\s|\n|$)")


def agreed_answer(question, given, key):
    """The solution's answer in the form the benchmark asks for, or None if the key disagrees."""
    given, key = (re.sub(r"^\$+|\$+$", "", (b.unbox(x) or x).strip()).strip() for x in (given, key))
    options = dict(OPTION.findall(question))
    letter, right = (re.fullmatch(r"\(?([A-E])\)?\.?", x) for x in (given, key))
    if len(options) >= 2:
        if not letter or letter.group(1) not in options:
            return None
        same = right.group(1) == letter.group(1) if right else b.same_answer(options[letter.group(1)], key)[0]
        return letter.group(1) if same else None
    if letter or right or not given or len(given) > 40 or "\n" in given:
        return None
    return given if b.same_answer(given, key)[0] else None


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


READERS = dict(law=(lexam_open,), visual=(fine_reason,), code=(open_code,))


# ---------------------------------------------------------------- putting it together

def collect(skill, bench, count_tokens, want, folder):
    """Picks up to `want` examples. Returns them, and why the others were left out."""
    kept, left_out, seen = [], Counter(), set()
    # the law set is small, so read it whole and pick at random. The others are huge and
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
                elif count_tokens(item["prompt"]) > MAX_PROMPT or count_tokens(item["target"]) > MAX_ANSWER[skill]:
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
            rules=dict(words=WORDS, near=NEAR, max_answer=MAX_ANSWER[skill], max_prompt=MAX_PROMPT))
        path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n{skill}: {len(kept)} examples, {manifest[skill]['answer_tokens']:,} answer tokens")
        for name, n in left_out.most_common():
            print(f"    left out {n:>7,}: {name}")
        if len(kept) < 500:
            print("    ! fewer than 500: too few to train a specialist on")


if __name__ == "__main__":
    main()
    # stopping a large download early leaves its helpers waiting forever, so don't wait for them
    sys.stdout.flush()
    os._exit(0)
