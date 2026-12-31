#!/usr/bin/env python3
"""Trains one LoRA adapter: a specialist, or the shared rival.

    python training/train.py law --trial      a few minutes: speed, memory and time needed. Saves nothing
    python training/train.py law              trains adapters/law
    python training/train.py shared           one adapter on all three skills

The shared adapter has three times the rank of a specialist, so it is exactly as big as the three
specialists together, and it sees all of their examples. Any difference then comes from switching.

You can stop with Ctrl+C and run the same command to carry on. The original weights never change.
"""
import argparse
import hashlib
import json
import math
import random
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import baseline as b  # noqa: E402

SKILLS = ("law", "visual", "code")
RANK = 16
# every linear layer of the language part. The part that reads pictures stays as it is.
LAYERS = (r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|out_proj"
          r"|gate_proj|up_proj|down_proj)")
HELD_BACK = 48              # examples per skill kept out of training, to see if it's learning
SAVE_EVERY = 25             # steps
LOSS_CHUNK = 256            # tokens scored at once: all of them together would overflow 8 GB


# ---------------------------------------------------------------- data

def read_data(folder, skills):
    """Returns (training examples, held-back examples), the same split every time."""
    train, held = [], []
    for skill in skills:
        path = folder / f"{skill}.jsonl"
        if not path.exists():
            sys.exit(f"{path} is missing. Run: python training/prepare_data.py")
        rows = [dict(json.loads(l), skill=skill) for l in path.read_text(encoding="utf-8").splitlines()]
        # two answers to the same question stay on the same side
        about = lambda r: r.get("question", r["id"])                                 # noqa: E731
        rows.sort(key=lambda r: (b.sha(f"held back:{about(r)}"), r["id"]))
        cut = min(HELD_BACK, len(rows) // 10)
        while 0 < cut < len(rows) and about(rows[cut]) == about(rows[cut - 1]):
            cut += 1
        held += rows[:cut]
        train += rows[cut:]
    return train, held


def order(examples, epoch, seed):
    picked = list(examples)
    random.Random(f"{seed}:{epoch}").shuffle(picked)
    return picked


def encode(processor, example, folder):
    """Model inputs for one example, and where its answer starts."""
    import torch
    from PIL import Image
    picture = example.get("image")
    image = b.shrink(Image.open(folder / picture)) if picture else None
    # the very same prompt format the benchmarks use
    text = b.Answer(processor, dict(prompt=example["prompt"],
                                    image=(lambda: image) if image is not None else None)).prompt
    inputs = dict(processor(text=[text], images=[image] if image is not None else None, return_tensors="pt"))
    ids = inputs["input_ids"]
    answer = processor.tokenizer(example["target"], add_special_tokens=False)["input_ids"]
    answer = torch.tensor([answer + [processor.tokenizer.eos_token_id]])
    for name, value in list(inputs.items()):
        if value.shape == ids.shape and name != "input_ids":        # masks have to grow with the text
            fill = torch.ones_like if name == "attention_mask" else torch.zeros_like
            inputs[name] = torch.cat([value, fill(answer).to(value.dtype)], dim=1)
    inputs["input_ids"] = torch.cat([ids, answer], dim=1)
    return inputs, ids.shape[1]


# ---------------------------------------------------------------- model

def add_adapter(model, rank):
    from peft import LoraConfig, get_peft_model
    config = LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.0, target_modules=LAYERS, bias="none")
    model = get_peft_model(model, config)
    base = model.get_base_model()
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})   # saves memory
    model.train()
    return model


def answer_loss(model, inputs, start):
    """Total loss over the answer's tokens. The prompt isn't trained on."""
    import torch
    from torch.utils.checkpoint import checkpoint
    base = model.get_base_model()
    inputs = {k: v.to(base.device) for k, v in inputs.items()}
    hidden = base.model(**inputs, use_cache=False).last_hidden_state[:, start - 1:-1]
    wanted = inputs["input_ids"][:, start:]

    def score(h, w):
        return torch.nn.functional.cross_entropy(base.lm_head(h).float().flatten(0, 1), w.flatten(),
                                                 reduction="sum")
    return sum(checkpoint(score, h, w, use_reentrant=False)
               for h, w in zip(hidden.split(LOSS_CHUNK, 1), wanted.split(LOSS_CHUNK, 1)))


def held_back_loss(model, processor, held, folder):
    """Average loss per token on examples it never trains on, for each skill."""
    import torch
    totals = {}
    model.eval()
    with torch.no_grad():
        for e in held:
            inputs, start = encode(processor, e, folder)
            t = totals.setdefault(e["skill"], [0.0, 0])
            t[0] += float(answer_loss(model, inputs, start))
            t[1] += inputs["input_ids"].shape[1] - start
    model.train()
    return {k: round(total / n, 4) for k, (total, n) in totals.items()}


def rate(step, steps, top):
    """Learning rate: a short warm-up, then a smooth fall to a tenth."""
    warm = max(1, steps // 20)
    if step < warm:
        return top * (step + 1) / warm
    return top * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm))))


# ---------------------------------------------------------------- training

def fingerprint(folder, skills):
    return {s: hashlib.sha256((folder / f"{s}.jsonl").read_bytes()).hexdigest()[:16] for s in skills}


def one_step(model, processor, optimizer, group, folder, lr, stopped=lambda: False):
    """One update from a group of examples. Returns the average loss, or None if told to stop."""
    import torch
    optimizer.zero_grad(set_to_none=True)
    ready = [encode(processor, e, folder) for e in group]
    tokens = sum(i["input_ids"].shape[1] - start for i, start in ready)
    total = 0.0
    for inputs, start in ready:
        if stopped():
            optimizer.zero_grad(set_to_none=True)
            return None
        loss = answer_loss(model, inputs, start) / tokens
        loss.backward()
        total += float(loss.detach())
    trained = [p for p in model.parameters() if p.requires_grad]
    torch.nn.utils.clip_grad_norm_(trained, 1.0)
    for g in optimizer.param_groups:
        g["lr"] = lr
    optimizer.step()
    return total


def trial(model, processor, optimizer, train, args, steps):
    """Trains on a few examples to measure speed and memory. Nothing is saved."""
    import torch
    size = lambda e: len(processor.tokenizer(e["prompt"])["input_ids"]) + e["tokens"]    # noqa: E731
    longest = sorted(train, key=size)[-args.group:]
    usual = order(train, 0, args.seed)[:args.group * 3]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print("  the longest examples first, in case they don't fit...", flush=True)
    one_step(model, processor, optimizer, longest, args.data, args.lr)
    start = time.time()
    for at in range(0, len(usual), args.group):
        loss = one_step(model, processor, optimizer, usual[at:at + args.group], args.data, args.lr)
        print(f"  loss {loss:.3f}", flush=True)
    each = (time.time() - start) / len(usual)
    if torch.cuda.is_available():
        print(f"Most memory used: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    print(f"{each:.1f} s per example, so {steps * args.group * each / 3600:.1f} hours for all "
          f"{steps * args.group:,}. Nothing was saved.")


def main(argv=None):
    p = argparse.ArgumentParser(description="Train a specialist adapter, or the shared one.")
    p.add_argument("skill", choices=(*SKILLS, "shared"))
    p.add_argument("--trial", action="store_true", help="measure speed and memory, save nothing")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, help="default adapters/<skill>")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--group", type=int, default=8, help="examples per update (default 8)")
    p.add_argument("--rank", type=int, default=RANK, help=f"rank of one specialist (default {RANK})")
    p.add_argument("--model", default=b.MODEL)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    import peft
    import torch
    skills = SKILLS if args.skill == "shared" else (args.skill,)
    rank = args.rank * len(skills)
    train, held = read_data(args.data, skills)
    steps = len(train) // args.group * args.epochs
    if not steps:
        sys.exit(f"Only {len(train)} examples: too few to train on.")
    out = args.out or Path("adapters") / args.skill
    settings = dict(skill=args.skill, model=args.model, revision=b.model_revision(args.model), rank=rank,
                    epochs=args.epochs, lr=args.lr, group=args.group, seed=args.seed, examples=len(train),
                    steps=steps, data=fingerprint(args.data, skills), layers=LAYERS,
                    max_pixels=b.MAX_PIXELS, peft=peft.__version__, torch=torch.__version__)
    record, saved = out / "train.json", out / "unfinished.pt"
    log = dict(settings=settings, losses=[], held_back={}, seconds=0.0)
    if not args.trial and record.exists():
        log = json.loads(record.read_text(encoding="utf-8"))
        changed = [k for k in settings if log["settings"].get(k) != settings[k]]
        if changed:
            sys.exit(f"{out} was trained with different settings ({', '.join(changed)}). Use --out.")
        if not saved.exists() and "after" in log["held_back"]:
            print(f"{out} is already trained.")
            return

    torch.manual_seed(args.seed)
    model, processor = b.load_model(args.model)
    model = add_adapter(model, rank)
    trained = {n: q for n, q in model.named_parameters() if q.requires_grad}
    print(f"{args.skill}: rank {rank}, {sum(q.numel() for q in trained.values()):,} weights to train, "
          f"{len(train):,} examples, {steps} updates", flush=True)
    optimizer = torch.optim.AdamW(trained.values(), lr=args.lr, weight_decay=0.0)
    if args.trial:
        return trial(model, processor, optimizer, train, args, steps)

    out.mkdir(parents=True, exist_ok=True)
    step = 0
    if saved.exists():
        state = torch.load(saved, map_location=model.device, weights_only=True)
        with torch.no_grad():
            for n, q in trained.items():
                q.copy_(state["weights"][n])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        log["losses"] = log["losses"][:step]
        print(f"  carrying on from update {step}", flush=True)
    else:
        log["held_back"]["before"] = held_back_loss(model, processor, held, args.data)
        print(f"  held-back loss before: {log['held_back']['before']}", flush=True)

    def write_record():
        record.write_text(json.dumps(log, indent=1), encoding="utf-8")

    def save():
        write_record()
        half = saved.with_suffix(".tmp")            # so a crash while saving can't ruin the last save
        torch.save(dict(weights={n: q.detach().cpu() for n, q in trained.items()},
                        optimizer=optimizer.state_dict(), step=step), half)
        half.replace(saved)

    stop = []
    before = signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    try:
        epoch, plan = None, []
        while step < steps:
            per = len(train) // args.group
            if epoch != step // per:
                epoch = step // per
                plan = order(train, epoch, args.seed)
            at = step % per * args.group
            start = time.time()
            loss = one_step(model, processor, optimizer, plan[at:at + args.group], args.data,
                            rate(step, steps, args.lr), stopped=lambda: bool(stop))
            if loss is None:
                break
            step += 1
            log["seconds"] += time.time() - start
            log["losses"].append(round(loss, 4))
            if step % 10 == 0 or step == steps:
                recent = log["losses"][-10:]
                left = (steps - step) * log["seconds"] / step / 60
                print(f"  update {step}/{steps}   loss {sum(recent) / len(recent):.3f}   "
                      f"about {left:.0f} min left", flush=True)
            if step % SAVE_EVERY == 0 and step < steps:
                save()
    finally:
        signal.signal(signal.SIGINT, before)
    if step < steps:
        save()
        print("\nStopped and saved. Run the same command again to carry on.")
        return
    model.save_pretrained(str(out))
    log["held_back"]["after"] = held_back_loss(model, processor, held, args.data)
    write_record()
    saved.unlink(missing_ok=True)
    print(f"  held-back loss after: {log['held_back']['after']}\nSaved in {out}/")


if __name__ == "__main__":
    main()
