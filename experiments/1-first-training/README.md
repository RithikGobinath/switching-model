# Experiment 1: the first training

**It failed.** The law and visual specialists got worse at their own skill. Coding may have improved, but the gap is small enough to be luck.

Run on December 31, 2026 on Modal (A10 GPUs), at commit `7ce6600`, on **practice questions only**. No test question was used.

## Scores

| Version | Law (317) | Visual (262) | Coding (110) |
|---|---|---|---|
| Original | **36.0%** | **36.3%** | 36.4% |
| Law specialist | 27.4% | 21.0% | 35.5% |
| Visual specialist | 36.6% | 27.1% | 37.3% |
| Coding specialist | 30.0% | 29.4% | **40.9%** |
| Shared adapter | 21.5% | 30.9% | **40.9%** |

Coding is HumanEval+ and MBPP+ together. Each specialist against the original, on its own skill:

| Skill | Gap | Answers gained / lost | Chance of a gap this big by luck |
|---|---|---|---|
| Law | -8.5 points | 49 / 76 | 2% |
| Visual | -9.2 points | 28 / 52 | 1% |
| Coding | +4.5 points | 14 / 9 | 40% |

Always picking the right specialist and the shared adapter came out about even: +1.3 points over all 689 questions, which is well within luck (54%). Since both lost to the original overall, this says little about switching.

## Why

**The adapters learned to answer the way the training answers were written, which was short.** Median length of an answer, in tokens:

| | Original | Specialist | Its training answers |
|---|---|---|---|
| Law | 722 | 132 | 219 |
| Visual | 2,049 (the limit) | 884 | 689 |
| Coding | 210 on HumanEval+, 162 on MBPP+ | 171, 141 | 171 |

- **Law:** the original works through each statement and then picks. The specialist often just repeats the statements and names a letter.
- **Visual:** the specialist finishes far more often (87% of answers against 31%), but it's wrong more often. On the 81 questions the original finished, the original got 54 right and the specialist 36.
- **Held-back loss fell for every adapter** (law 2.29 to 2.05, visual 0.59 to 0.31, code 0.29 to 0.16). So it shows that an adapter copies its training answers better, not that it answers better.

This explanation fits everything above, but only a new training run can confirm it.

**A smaller problem:** some answers ended in a form the grader doesn't read, such as `A) i` or `Die richtige Antwort ist B.` That hit the shared adapter most: 102 of its law answers, against 33 for the law specialist and 1 for the original. Counting every letter that could be an answer gives law 29.3%, shared 26.8% and original 36.0%, so the conclusion stays the same.

## What to change

Train on worked-out answers in the model's own style: let the original model try each training question several times, and keep only the answers that are right. The law data needs new questions for this, because LEXam's open questions have no answer key to check against.

[`comparison.json`](comparison.json) has the exact numbers. Settings are in [`docs/training.md`](../../docs/training.md): rank 16 (48 for shared), learning rate 1e-4, one pass over the data.
