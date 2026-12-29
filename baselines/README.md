# Baseline scores

Scores of the original Qwen3.5 2B, before any training. The model's full answers stay on the laptop.

## v1 (29 December 2026): superseded, don't compare against it

| Skill | Score | 95% range | Hit the length limit | Unreadable |
|---|---|---|---|---|
| Law (LEXam) | 33.3% (445/1338) | 30.8-35.8% | 460 (34%) | 88 (7%) |
| Visual (MathVision) | 27.9% (276/988) | 25.2-30.8% | 714 (72%) | 143 (14%) |
| Coding (HumanEval+) | 53.1% (69/130) | 44.5-61.4% | 2 (2%) | 0 |

Guessing would score about 25% on law.

### Known problems

1. **The 1,024-token limit was too short.** Most visual answers and a third of law answers ran out of room. Accuracy was far lower on those:

   | | Finished | Cut off |
   |---|---|---|
   | Law | 39.0% (342/878) | 22.4% (103/460) |
   | Visual | 55.5% (152/274) | 17.4% (124/714) |

   Harder questions also run longer, so a higher limit won't close the whole gap.

2. **The prompt used a placeholder that the model copied.** It said to finish with `Answer: <letter>`, and many answers contained the placeholder itself. That explains 72 of the 88 unreadable law answers and 63 of the 143 unreadable visual ones. All were marked wrong.

3. **Coding is measured on only 130 questions,** so its range is wide (about 8 points either way).

### Why it can't be the bar

A specialist could beat the law and visual scores just by learning to answer briefly and in the right format, without getting better at either skill. The coding score isn't affected by problems 1 and 2.

Settings are in [`v1/run.json`](v1/run.json) and exact counts in [`v1/summary.json`](v1/summary.json).
