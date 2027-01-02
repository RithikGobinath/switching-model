# Experiment 2: learning from its own right answers

**The damage from the [first training](../1-first-training/README.md) is gone, but nothing clearly improved.** Every gap to the original is small enough to be luck.

Run on January 1, 2027 on Modal (A10 GPUs), at commit `04ed9e5`, on **practice questions only**. No test question was used. The settings are the same as in experiment 1, and only the [training data](../../docs/training.md) changed.

## Scores

| Version | Law (317) | Visual (262) | Coding (110) |
|---|---|---|---|
| Original | 36.0% | 36.3% | 36.4% |
| Law specialist | **38.5%** | 30.9% | 39.1% |
| Visual specialist | 34.4% | 35.5% | 38.2% |
| Coding specialist | 38.2% | 32.1% | 40.0% |
| Shared adapter | 36.9% | 33.6% | **41.8%** |

Switching, if it always picked the right specialist:

| | Against the original | Chance | Against the shared adapter | Chance |
|---|---|---|---|---|
| Law | +2.5 points (60 gained, 52 lost) | 51% | +1.6 points (50, 45) | 68% |
| Visual | -0.8 points (35, 37) | 91% | +1.9 points (35, 30) | 62% |
| Coding | +3.6 points (5, 1) | 22% | -1.8 points (2, 4) | 69% |
| All 689 | +1.5 points (100, 90) | 51% | +1.2 points (87, 79) | 59% |

"Chance" is how often a gap at least this big would appear if both were equally good.

## What we learned

- **The specialists aren't specialized yet.** The coding specialist scored 38.2% on law, almost the same as the law specialist's 38.5%. So law training did nothing for law that coding training didn't do too.
- **Training hardly changed how the model answers.** The median law answer went from 722 tokens to 758, and coding stayed about the same. The training answers were the model's own, so there was little in them it didn't already do. Held-back loss fell only slightly (law 0.73 to 0.65, visual 0.20 to 0.17, code 0.18 to 0.16).
- **Picture questions still run out of room.** The visual specialist hit the 2,048-token limit on 171 of 262 questions, against 181 for the original. It keeps second-guessing itself ("Wait, let me read the problem again") until the space is gone. Questions it finishes are 70% right, and questions it doesn't are 17% right.

## What to change

The model only ever saw good answers. It was never shown what to avoid. The same tries also gave us its wrong and unfinished answers to the same questions, which went unused. Training on pairs (prefer this right, finished answer over that wrong or endless one) shows the difference directly.

**Update, the same evening:** published results don't support that idea well, so the third try learns from a bigger model instead. See [what published work says](../../docs/research.md).

This was the second of at most three tries per adapter.

[`comparison.json`](comparison.json) has the exact numbers.
