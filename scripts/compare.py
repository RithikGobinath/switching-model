#!/usr/bin/env python3
"""Compares every version of the model on the same questions. Needs no GPU.

    python scripts/compare.py results/practice

Expects one folder per version, as scripts/modal_run.py and scripts/train_and_score.sh make them:
original, law, visual, code, shared. "Switching" here means always picking the right specialist, which
is the best that switching could do.

Two versions answer the same questions, so what counts is the questions where one is right and the
other is wrong. "chance" is how often a gap at least this big would appear if both were equally good.
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import baseline as b  # noqa: E402

VERSIONS = ("original", "law", "visual", "code", "shared")
# which specialist belongs to which benchmark
SPECIALIST = dict(legal="law", visual="visual", code="code", mbpp="code")
SKILLS = dict(law=("legal",), visual=("visual",), coding=b.CODING)


def by_chance(better, worse):
    """Exact two-sided sign test on the questions where the two versions disagree."""
    n = better + worse
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(better, worse) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load(folder):
    """{version: {benchmark: {question: right?}}}"""
    found = {}
    for version in VERSIONS:
        for bench in b.BENCHES:
            rows = b.read_rows(folder / version / f"{bench}.jsonl")
            if rows:
                found.setdefault(version, {})[bench] = {r["id"]: bool(r["correct"]) for r in rows}
    if "original" not in found:
        sys.exit(f"{folder}/original has no answers yet.")
    return found


def right(found, version, benches):
    """All answers of one version to some benchmarks, or None if any are missing."""
    out = {}
    for bench in benches:
        name = SPECIALIST[bench] if version == "switching" else version
        answers = found.get(name, {}).get(bench)
        if answers is None:
            return None
        out.update({(bench, k): v for k, v in answers.items()})
    return out


def gap(one, other):
    """Compares two versions on the questions both have answered."""
    both = one.keys() & other.keys()
    if not both:
        return None
    better = sum(one[k] and not other[k] for k in both)
    worse = sum(other[k] and not one[k] for k in both)
    return dict(questions=len(both), better=better, worse=worse, points=100 * (better - worse) / len(both),
                chance=by_chance(better, worse))


def main(folder):
    found = load(folder)
    versions = [v for v in VERSIONS if v in found] + ["switching"]
    print(f"{'score':<11}" + "".join(f"{s:>9}" for s in SKILLS))
    result = dict(scores={}, gaps={})
    for version in versions:
        line = f"{version:<11}"
        for skill, benches in SKILLS.items():
            answers = right(found, version, benches)
            score = 100 * sum(answers.values()) / len(answers) if answers else None
            line += f"{'-' if score is None else f'{score:.1f}%':>9}"
            result["scores"].setdefault(version, {})[skill] = score
        print(line)
    everything = tuple(b.BENCHES)
    for rival in ("original", "shared"):
        print(f"\nSwitching against {rival}")
        for name, benches in (*SKILLS.items(), ("all", everything)):
            one, other = right(found, "switching", benches), right(found, rival, benches)
            g = gap(one, other) if one and other else None
            if g is None:
                print(f"  {name:<8}not finished yet")
                continue
            result["gaps"].setdefault(rival, {})[name] = g
            print(f"  {name:<8}{g['points']:+6.1f} points   {g['better']} gained, {g['worse']} lost of "
                  f"{g['questions']}   chance {g['chance']:.3f}")
    (folder / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
