#!/usr/bin/env python3
"""Phase 1, step 1: score the ORIGINAL model on three public benchmarks.

    python baseline.py --selftest          check datasets and grading (no GPU needed)
    python baseline.py                     quick look: up to 50 practice questions each
    python baseline.py --split test --n 0  the full baseline, on every test question

Benchmarks: legal  = LEXam, 4-option multiple choice
            visual = MathVision, a fixed sample of 1,250 questions
            code   = HumanEval+

Every answer is saved as soon as it is graded, so you can stop and rerun the same
command to carry on where you left off.
"""
import argparse
import ast
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Transformers can download faster GPU code on its own, but it needs a C compiler and can change
# answers slightly. Every run uses the built-in version, so scores stay comparable.
os.environ["USE_HUB_KERNELS"] = "0"

MODEL = "Qwen/Qwen3.5-2B"
BENCHES = ("legal", "visual", "code")
PROMPT_VERSION = 3            # raise this if you edit any prompt below
VISUAL_QUESTIONS = 1250       # of MathVision's 3,040: enough for about +/-3 points, in reasonable time
MAX_PIXELS = 1_000_000        # larger images are shrunk so they fit in 8 GB
BATCH_CHARS = 42_000          # most prompt text answered at once; more overflows 8 GB
CODE_SECONDS = 30             # time limit for one coding answer
# HumanEval/32 can't be graded: its published test passes arguments in the wrong order, and even
# with that corrected, the official solution fails on 7 of its 886 inputs.
UNGRADABLE = {"HumanEval/32"}
FINISH = "Think it through briefly, then finish with one line in this form:\nAnswer: "


# ---------------------------------------------------------------- questions

def sha(text):
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest(), 16)


def split_of(bench, key):
    """One question in five is 'dev' (for trying things out). The rest are 'test'."""
    return "dev" if sha(f"{bench}:{key}") % 5 == 0 else "test"


def parse_choices(raw, n):
    """LEXam's choices may arrive as a list or as text that looks like a list."""
    found = None
    if isinstance(raw, (list, tuple)):
        found = [str(c) for c in raw]
    else:
        try:
            value = ast.literal_eval(raw)
            if isinstance(value, (list, tuple)):
                found = [str(c) for c in value]
        except (ValueError, SyntaxError):
            pass
        if found is None or len(found) != n:      # e.g. "['i' 'i and ii']" without commas
            pairs = re.findall(r"'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\"", raw)
            found = [a or b for a, b in pairs]
    if len(found) != n:
        raise ValueError(f"expected {n} choices, got {len(found)} from: {raw!r}")
    return found


def load_legal():
    from datasets import load_dataset
    rows = load_dataset("LEXam-Benchmark/LEXam", "mcq_4_choices", split="test")
    items, seen = [], {}
    for r in rows:
        choices = parse_choices(r["choices"], 4)
        gold = int(r["gold"])
        if not 0 <= gold < 4:
            raise ValueError(f"gold answer out of range: {gold}")
        seen[r["id"]] = seen.get(r["id"], 0) + 1
        uid = r["id"] if seen[r["id"]] == 1 else f"{r['id']}#{seen[r['id']]}"
        listing = "\n".join(f"{l}) {c}" for l, c in zip("ABCD", choices))
        prompt = ("Answer this law exam question. Exactly one option is correct.\n\n"
                  f"{r['question']}\n\n{listing}\n\n{FINISH}<letter>")
        items.append(dict(id=uid, key=r["question"], prompt=prompt, image=None,
                          group=r["language"], gold="ABCD"[gold], choices=choices))
    return items


def load_visual():
    from datasets import load_dataset
    rows = load_dataset("MathLLMs/MathVision", split="test")
    items = []
    for at, r in enumerate(rows.remove_columns("decoded_image")):
        def tidy(text, several="<image2>" in r["question"]):
            # every picture for a question is merged into one image
            return re.sub(r"\s*<image(\d+)>", r" (picture \1)" if several else "", text).strip()
        options = [tidy(o) for o in r["options"]]
        letters = "ABCDE"[:len(options)]
        prompt = tidy(r["question"])
        if options == list(letters) and options:
            prompt += f"\n\nThe options {letters[0]} to {letters[-1]} are shown in the image."
        elif options:
            prompt += "\n\n" + "\n".join(f"{l}) {o}" for l, o in zip(letters, options))
        prompt += f"\n\n{FINISH}" + ("<letter>" if options else "<your answer>")
        # images are opened only when needed: all of them at once would fill the laptop's memory
        items.append(dict(id=r["id"], key=r["id"], prompt=prompt, choices=options or None,
                          image=lambda at=at: rows[at]["decoded_image"], gold=r["answer"],
                          group="multiple choice" if options else "open answer"))
    items.sort(key=lambda i: sha(f"visual sample:{i['id']}"))
    return items[:VISUAL_QUESTIONS]


def load_code():
    from datasets import load_dataset
    rows = load_dataset("evalplus/humanevalplus", split="test")
    items = []
    for r in rows:
        if r["task_id"] in UNGRADABLE:
            continue
        if "def check(" not in r["test"]:
            raise ValueError(f"{r['task_id']}: unexpected test format")
        prompt = ("Complete this Python function. Reply with the whole function, including any "
                  "imports, in one ```python code block.\n\n"
                  f"```python\n{r['prompt'].rstrip()}\n```")
        items.append(dict(id=r["task_id"], key=r["task_id"], prompt=prompt, image=None,
                          group="all", gold=None, stub=r["prompt"], test=r["test"],
                          entry_point=r["entry_point"], solution=r["canonical_solution"]))
    return items


LOADERS = dict(legal=load_legal, visual=load_visual, code=load_code)


def choose(bench, items, split, n, seed):
    """Always picks the same questions; a larger n only adds to a smaller one."""
    picked = [i for i in items if split_of(bench, i["key"]) == split]
    picked.sort(key=lambda i: sha(f"{seed}:{bench}:{i['id']}"))
    return picked[:n] if n else picked


# ---------------------------------------------------------------- grading

def unbox(text):
    """What is inside the last \\boxed{...}, however deeply its braces nest, or None."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth, begin = 0, start + len("\\boxed{")
    for at in range(begin - 1, len(text)):
        depth += {"{": 1, "}": -1}.get(text[at], 0)
        if depth == 0:
            return text[begin:at]
    return None


def final_answer(text):
    """The text after the last 'Answer:', without markdown or LaTeX wrapping."""
    text = text.split("</think>")[-1]
    hits = re.findall(r"(?:answer|antwort)\W{0,4}[:：]\s*([^\n]+)", text, flags=re.I)
    if hits:
        out = hits[-1]
    elif unbox(text) is not None:
        out = unbox(text)
    elif len(text.strip()) <= 40 and "\n" not in text.strip():
        out = text.strip()                              # the whole reply is just the answer
    else:
        return None
    if unbox(out) is not None:
        out = unbox(out)
    out = re.sub(r"\\(?:text|mathrm|mathbf)\{([^{}]*)\}", r"\1", out)
    out = out.replace("**", "").replace("$", "").replace("`", "")
    out = out.replace("\\(", "").replace("\\)", "").strip().strip("<>").strip()
    return out or None


def plain(text):
    return re.sub(r"\s+", " ", str(text)).strip().strip(".").strip().lower()


def pick_choice(answer, choices):
    """Index of the chosen option, or None if it can't be read."""
    if answer is None:
        return None
    texts = [plain(c) for c in choices]
    if texts.count(plain(answer)) == 1:
        # an option's own text wins, unless the options are themselves single letters
        if len(plain(answer)) > 1 or not re.fullmatch(r"[a-z]", plain(answer)):
            return texts.index(plain(answer))
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(choices)]
    m = re.match(r"^(?:option\s+)?[\(\[]?([A-Za-z])[\)\]]?\s*(.*)$", answer, flags=re.I | re.S)
    if m and m.group(1).upper() in letters:
        index, rest = letters.index(m.group(1).upper()), m.group(2)
        after = answer[m.end(1):m.end(1) + 1]
        if rest.strip() in ("", ".") or after in ")]" or rest[:1] in ".:,-–" \
                or plain(rest) == texts[index]:
            return index
    return None


def value_of(text):
    """The value of an answer such as '7/3', '4\\sqrt{2}', '\\frac{16}{7}' or '25\\pi', else None."""
    t = re.split(r"\\approx|≈", str(text))[0].split("=")[-1]
    t = re.sub(r"\\boxed\{(.*)\}", r"\1", t.replace("$", "")).replace("−", "-").replace("\\%", "%")
    t = re.sub(r"\\(?:left|right|displaystyle|[,;!: ])|~", " ", t)
    t = re.sub(r"\^\s*\{?\s*\\circ\s*\}?|°|\\circ|\\degree|%", " ", t)
    t = re.sub(r"\\(?:mathrm|text|mathbf|operatorname)\s*\{[^{}]*\}(?:\s*\^\s*\{?\d\}?)?", " ", t)
    t = re.sub(r"\{\s*[a-z ]{3,}\s*\}", " ", t)                    # units such as {degrees}
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)
    t = t.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    t = re.sub(r"\\cdot|\\times|×|·", "*", t).replace("\\pi", " pi ").replace("π", " pi ")
    t = re.sub(r"√\s*(\d+)", r" sqrt(\1) ", t).replace("√", "sqrt")
    t = re.sub(r"\\sqrt\s*(\d)", r"\\sqrt{\1}", re.sub(r"(\\frac\s*\{[^{}]*\})\s*(\d)", r"\1{\2}", t))
    for _ in range(12):                                          # innermost braces first
        new = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r" ((\1)/(\2)) ", t)
        new = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r" sqrt(\1) ", new)
        new = re.sub(r"\^\s*\{([^{}]*)\}", r"**(\1)", new)
        if new == t:
            break
        t = new
    t = t.replace("^", "**").strip().rstrip(".")
    t = re.sub(r"(?:\s+|(?<=[\d)]))(?:sq(?:uare)?\.?\s*)?[a-zA-Z]+\.?(?:\s*(?:\*\*\s*\(?\d\)?|[²³]))?$",
               lambda m: m.group(0) if m.group(0).strip() == "pi" else "", t)     # a unit at the end
    t = re.sub(r"(?<=[\d)])\s*(?=sqrt|pi|\()|(?<=pi)\s*(?=[\d(]|sqrt)", "*", t)
    try:
        value = evaluate(ast.parse(t.strip(), mode="eval").body)
        return float(value) if math.isfinite(value) else None
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError, RecursionError):
        return None


def evaluate(node):
    """Works out plain arithmetic only: anything else is refused."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name) and node.id == "pi":
        return math.pi
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return -evaluate(node.operand) if isinstance(node.op, ast.USub) else evaluate(node.operand)
    if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "sqrt" and len(node.args) == 1:
        return math.sqrt(evaluate(node.args[0]))
    if isinstance(node, ast.BinOp):
        a, b = evaluate(node.left), evaluate(node.right)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            return a / b
        if isinstance(node.op, ast.Pow) and abs(b) <= 64:
            return float(a) ** b
    raise ValueError("not plain arithmetic")


def first_number(text):
    m = re.search(r"-?\d*\.?\d+", re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text))
    return float(m.group()) if m else None


def same_answer(answer, gold):
    """Is an open answer right? Returns (correct?, readable?)."""
    def squash(t):
        return re.sub(r"\\left|\\right|\\boxed|[\s${}]", "", str(t)).lower().rstrip(".")
    if squash(answer) == squash(gold):
        return True, True
    want = value_of(gold)
    if want is None:                                  # e.g. '3 and 6' or '(3,-4)': must match as text
        return False, True
    got = value_of(answer)
    if got is None:                                   # e.g. '60 bricks in total'
        numbers = re.findall(r"\d*\.?\d+", answer)
        got = first_number(answer) if len(numbers) == 1 else None
    if got is None:
        return False, False
    exact = re.fullmatch(r"\$?-?[\d.]+\$?", gold.strip())
    # decimals such as 5.657 are accepted for 4*sqrt(2), but whole numbers must match exactly
    return abs(got - want) <= (1e-6 if exact else 1e-3) * max(1.0 if exact else 0.0, abs(want)), True


def grade_text(bench, item, text):
    """Returns (what was read, correct?, readable?)."""
    answer = final_answer(text)
    if item["choices"]:
        i = pick_choice(answer, item["choices"])
        return (None, False, False) if i is None else ("ABCDE"[i], "ABCDE"[i] == item["gold"], True)
    if answer is None:
        return None, False, False
    correct, readable = same_answer(answer, item["gold"])
    return answer if readable else None, correct, readable


def find_code(text, entry_point):
    text = text.split("</think>")[-1]
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)(?:\n```|\Z)", text, flags=re.S | re.I)
    named = [b for b in blocks if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", b, flags=re.M)]
    if named:
        return named[-1]
    if re.search(rf"^def\s+{re.escape(entry_point)}\b", text, flags=re.M) and not blocks:
        return text
    return None


def sandbox_ready():
    """True if bubblewrap can run code with no network and a read-only disk."""
    if not shutil.which("bwrap"):
        return False
    try:
        return subprocess.run(BWRAP + ["true"], capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


BWRAP = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
         "--unshare-all", "--die-with-parent", "--new-session", "--chdir", "/tmp"]
LIMITS = """import resource as _r
_r.setrlimit(_r.RLIMIT_AS, (4 << 30, 4 << 30))
_r.setrlimit(_r.RLIMIT_CPU, ({cpu}, {cpu}))
_r.setrlimit(_r.RLIMIT_FSIZE, (1 << 20, 1 << 20))
"""


def run_code(item, code, sandboxed=True):
    """Runs one answer against the benchmark's tests. Returns 'pass', 'fail' or 'timeout'."""
    done = "finished-" + hashlib.sha1(os.urandom(16)).hexdigest()
    program = "\n".join([
        LIMITS.format(cpu=CODE_SECONDS),
        item["stub"].rstrip() + "\n    pass\n",       # keeps the helpers and imports it came with
        code, "",
        item["test"], "",
        f"check({item['entry_point']})",
        f"print({done!r})"])
    command = (BWRAP if sandboxed else []) + [sys.executable, "-I", "-"]
    env = dict(PATH=os.environ.get("PATH", ""), HOME="/tmp", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1")
    try:
        out = subprocess.run(command, input=program.encode("utf-8", "replace"), env=env, cwd="/tmp",
                             capture_output=True, timeout=CODE_SECONDS + 5)
    except subprocess.TimeoutExpired:
        return "timeout"
    if done.encode() in out.stdout:
        return "pass"
    return "timeout" if out.returncode in (-9, -24, 137, 152) else "fail"


# ---------------------------------------------------------------- the model

def load_model(name):
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    if not torch.cuda.is_available():
        sys.exit("PyTorch can't see your GPU. In WSL2, check that `nvidia-smi` works, then see README.md.")
    processor = AutoProcessor.from_pretrained(name)
    model = AutoModelForMultimodalLM.from_pretrained(name, dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    print(f"Loaded {name} on {torch.cuda.get_device_name(0)}: "
          f"{torch.cuda.memory_allocated() / 1e9:.1f} GB used")
    return model, processor


def shrink(image):
    image = image.convert("RGB")
    w, h = image.size
    if w * h > MAX_PIXELS:
        f = math.sqrt(MAX_PIXELS / (w * h))
        image = image.resize((max(28, int(w * f)), max(28, int(h * f))))
    return image


def write(model, processor, texts, images, max_new_tokens):
    """Continues each text. Returns [(what was written, tokens, hit the limit?)]."""
    import torch
    processor.tokenizer.padding_side = "left"
    inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to(model.device)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None,
                             pad_token_id=processor.tokenizer.pad_token_id)
    results = []
    for row in out[:, inputs["input_ids"].shape[1]:].tolist():
        stop = next((k for k, t in enumerate(row) if t in eos), None)
        kept = row if stop is None else row[:stop]
        results.append((processor.tokenizer.decode(kept, skip_special_tokens=True), len(kept),
                        stop is None))
    return results


def generate(model, processor, items, max_new_tokens):
    """Answers a group of questions. Returns [(text, tokens, hit the limit?)] in the order given.

    If a law or visual answer runs out of room, the model is asked to commit to a final answer
    from what it has written so far, so long reasoning isn't simply marked wrong.
    """
    extra = {"enable_thinking": False} if "enable_thinking" in str(processor.chat_template) else {}
    texts, images = [], []
    for i in items:
        content = [{"type": "text", "text": i["prompt"]}]
        if i["image"] is not None:
            images.append([shrink(i["image"]())])
            content.insert(0, {"type": "image"})
        texts.append(processor.apply_chat_template([{"role": "user", "content": content}],
                                                   add_generation_prompt=True, tokenize=False, **extra))
    results = write(model, processor, texts, images or None, max_new_tokens)
    unfinished = [k for k, r in enumerate(results) if r[2] and "entry_point" not in items[k]]
    for at in range(0, len(unfinished), 4):
        some = unfinished[at:at + 4]
        finals = write(model, processor, [texts[k] + results[k][0] + "\n\nAnswer:" for k in some],
                       [images[k] for k in some] if images else None, 24)
        for k, (final, extra_tokens, _) in zip(some, finals):
            text, tokens, _ = results[k]
            results[k] = (f"{text}\n\nAnswer: {(final.strip().splitlines() or [''])[0]}",
                          tokens + extra_tokens, True)
    return results


def out_of_memory(error):
    """WSL sometimes reports a full GPU as a plain RuntimeError."""
    return "out of memory" in str(error).lower()


# ---------------------------------------------------------------- running and reporting

def wilson(k, n, z=1.96):
    """95% range for a score of k out of n."""
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def batches(items, size):
    """Groups questions of similar length, with fewer per group when they are long."""
    group = []
    for item in sorted(items, key=lambda i: len(i["prompt"])):
        if group and (len(group) == size or len(item["prompt"]) * (len(group) + 1) > BATCH_CHARS):
            yield group
            group = []
        group.append(item)
    if group:
        yield group


def read_rows(path):
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass                                # a line cut short when the run was stopped
    return rows


def run_bench(bench, items, model, processor, args, out_dir, sandboxed):
    import torch
    path = out_dir / f"{bench}.jsonl"
    rows = read_rows(path)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    done = {r["id"] for r in rows}
    todo = [i for i in items if i["id"] not in done]
    size = max(1, args.batch // 2) if bench == "visual" else args.batch
    if done:
        print(f"{bench}: {len(done & {i['id'] for i in items})} already done")
    right = seen = skipped = tried = 0
    start = time.time()
    with path.open("a", encoding="utf-8") as f:
        for group in batches(todo, size):
            t0 = time.time()
            answers = []
            try:
                answers = list(zip(group, generate(model, processor, group, args.max_new_tokens)))
            except RuntimeError as error:
                if not out_of_memory(error):
                    raise
                torch.cuda.empty_cache()
                for one in group:
                    try:
                        answers += zip([one], generate(model, processor, [one], args.max_new_tokens))
                    except RuntimeError as error:
                        if not out_of_memory(error):
                            raise
                        torch.cuda.empty_cache()
                        skipped += 1
                        print(f"  out of memory on {one['id']}: skipped")
            seconds = (time.time() - t0) / max(1, len(group))
            for item, (text, tokens, cut) in answers:
                if bench == "code":
                    code = find_code(text, item["entry_point"])
                    read = None if code is None else run_code(item, code, sandboxed)
                    correct, readable = read == "pass", code is not None
                else:
                    read, correct, readable = grade_text(bench, item, text)
                f.write(json.dumps(dict(id=item["id"], group=item["group"], gold=item["gold"], read=read,
                                        correct=correct, readable=readable, cut_off=cut, tokens=tokens,
                                        seconds=round(seconds, 2), output=text), ensure_ascii=False) + "\n")
                seen += 1
                right += correct
            f.flush()
            tried += len(group)
            left = (time.time() - start) / tried * (len(todo) - tried)
            print(f"  {bench}: {tried}/{len(todo)}   score so far {100 * right / max(1, seen):.0f}%"
                  f"   about {left / 60:.0f} min left", flush=True)
    if skipped:
        print(f"{bench}: {skipped} question(s) didn't fit in memory. Rerun with a smaller --batch and a new --out.")


def report(chosen, out_dir):
    print(f"\n{'benchmark':<10}{'score':>8}{'95% range':>16}{'questions':>11}{'unreadable':>12}{'cut off':>9}")
    summary = {}
    for bench, items in chosen.items():
        want = {i["id"] for i in items}
        rows = [r for r in read_rows(out_dir / f"{bench}.jsonl") if r["id"] in want]
        if not rows:
            continue
        n, k = len(rows), sum(r["correct"] for r in rows)
        lo, hi = wilson(k, n)
        bad, cut = sum(not r["readable"] for r in rows), sum(r["cut_off"] for r in rows)
        groups = {}
        for r in rows:
            g = groups.setdefault(r["group"], [0, 0])
            g[0] += r["correct"]
            g[1] += 1
        summary[bench] = dict(correct=k, answered=n, expected=len(want), score=k / n, low=lo, high=hi,
                              unreadable=bad, cut_off=cut, groups=groups)
        span = f"{100 * lo:.1f}-{100 * hi:.1f}%"
        print(f"{bench:<10}{100 * k / n:>7.1f}%{span:>16}{f'{n}/{len(want)}':>11}{bad:>12}{cut:>9}")
        if len(groups) > 1:
            print("          " + ", ".join(f"{g}: {a}/{b}" for g, (a, b) in sorted(groups.items())))
        if n >= 20 and bad / n > 0.10:
            print("          ! more than 10% unreadable: the score partly measures formatting, not skill")
    if "legal" in summary:
        print("\nGuessing on legal would score about 25%.")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved in {out_dir}/")


def check_settings(out_dir, settings):
    """Refuses to mix answers made with different settings in one folder."""
    path = out_dir / "run.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        changed = [k for k in settings if old.get(k) != settings[k]]
        if changed:
            sys.exit(f"{out_dir} holds a run with different settings ({', '.join(changed)}). "
                     "Use a new folder with --out.")
    else:
        path.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def selftest(only, sandboxed):
    """Checks the real datasets and the grader. Needs the internet, not a GPU."""
    ok = True
    for bench in only:
        items = LOADERS[bench]()
        dev = sum(split_of(bench, i["key"]) == "dev" for i in items)
        print(f"{bench}: {len(items)} questions ({dev} dev, {len(items) - dev} test)")
        if len({i["id"] for i in items}) != len(items):
            print("  PROBLEM: repeated question ids")
            ok = False
        if bench == "code":
            with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
                got = list(pool.map(lambda i: run_code(i, i["stub"] + i["solution"], sandboxed), items))
                empty = list(pool.map(lambda i: run_code(i, "", sandboxed), items[:20]))
            wrong = [f"{i['id']} ({g})" for i, g in zip(items, got) if g != "pass"]
            print(f"  official solutions that pass: {len(items) - len(wrong)}/{len(items)}")
            if wrong:
                print("  PROBLEM:", ", ".join(wrong))
                ok = False
            if "pass" in empty:
                print("  PROBLEM: an empty answer passed")
                ok = False
        else:
            missed = [i["id"] for i in items
                      if not grade_text(bench, i, f"Some reasoning.\nAnswer: {i['gold']}")[1]]
            print(f"  correct answers graded as correct: {len(items) - len(missed)}/{len(items)}")
            if missed:
                print("  PROBLEM ids:", ", ".join(missed[:20]))
                ok = False
    print("\nAll checks passed." if ok else "\nSomething is off. Send me the lines marked PROBLEM.")
    return ok


def main():
    p = argparse.ArgumentParser(description="Score the original model on three public benchmarks.")
    p.add_argument("--selftest", action="store_true", help="check datasets and grading, then stop")
    p.add_argument("--split", choices=("dev", "test"), default="dev",
                   help="dev = practice questions (default); test = the ones that count")
    p.add_argument("--n", type=int, default=50, help="questions per benchmark, 0 = all (default 50)")
    p.add_argument("--only", nargs="+", choices=BENCHES, default=list(BENCHES))
    p.add_argument("--batch", type=int, default=16,
                   help="text questions answered at once (default 16); images use half as many")
    p.add_argument("--max-new-tokens", type=int, default=1024, help="longest answer allowed")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--seed", type=int, default=0, help="which questions a small --n picks")
    p.add_argument("--out", type=Path, help="results folder (default results/original_<split>)")
    p.add_argument("--allow-unsandboxed-code", action="store_true",
                   help="run the model's code without bubblewrap (not recommended)")
    args = p.parse_args()

    sandboxed = sandbox_ready()
    if "code" in args.only and not sandboxed:
        if not args.allow_unsandboxed_code:
            sys.exit("The coding benchmark runs code the model wrote. Install the sandbox first:\n"
                     "    sudo apt install bubblewrap\n"
                     "or leave coding out with: --only legal visual")
        print("Warning: running the model's code without a sandbox.")
    if args.selftest:
        sys.exit(0 if selftest(args.only, sandboxed) else 1)

    out_dir = args.out or Path("results") / f"original_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    chosen = {b: choose(b, LOADERS[b](), args.split, args.n, args.seed) for b in args.only}
    model, processor = load_model(args.model)
    import torch
    import transformers
    check_settings(out_dir, dict(
        model=args.model, revision=getattr(model.config, "_commit_hash", None), split=args.split,
        seed=args.seed, batch=args.batch, max_new_tokens=args.max_new_tokens, thinking=False,
        prompt_version=PROMPT_VERSION, max_pixels=MAX_PIXELS,
        transformers=transformers.__version__, torch=torch.__version__))
    try:
        for bench, items in chosen.items():
            run_bench(bench, items, model, processor, args, out_dir, sandboxed)
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to carry on.")
    report(chosen, out_dir)


if __name__ == "__main__":
    main()
