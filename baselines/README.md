# Baseline scores

Scores of the original Qwen3.5 2B, before any training. The model's full answers stay on the laptop.

## v2 (29 December 2026): the corrected baseline

**This is the bar the specialists have to beat.** Same model and questions as v1, with a 2,048-token limit, no placeholder in the prompt, and a forced final answer for law and visual when the limit is reached.

| Skill | Score | 95% range | Hit the length limit | Unreadable |
|---|---|---|---|---|
| Law (LEXam) | 35.8% (479/1338) | 33.3-38.4% | 304 (23%) | 6 (0.4%) |
| Visual (MathVision) | 36.3% (359/988) | 33.4-39.4% | 669 (68%) | 36 (4%) |
| Coding (HumanEval+) | 53.1% (69/130) | 44.5-61.4% | 0 | 0 |

### Law compared with v1

- **Up 2.5 points, from 33.3%.** 211 questions went from wrong to right and 177 from right to wrong. A gap that size could still be chance (p = 0.09), so it isn't evidence that the model does better this way.
- **The change is where it should be.** On the 460 questions cut off in v1, the score rose from 22.4% to 30.0%. On the other 878 it barely moved: 39.0% before, 38.8% now.
- **Unreadable answers fell from 88 to 6,** and no answer copied the placeholder. The 6 count as wrong, though at least 3 end in a clear choice that the grader doesn't accept.
- **Cut-off answers still score lower:** 28.6% (87/304) against 37.9% (392/1034) for finished ones.

Several things changed at once, so this doesn't show which one helped.

### Visual compared with v1

- **Up 8.2 points, from 28.1%** with both runs graded the same way. 166 questions went from wrong to right and 85 from right to wrong, which is far more than chance would give (p < 0.001).
- **Again, the change is where it should be.** On the 714 questions cut off in v1, the score rose from 17.4% to 28.4%. On the other 274 it barely moved: 56.2% before, 56.9% now.
- **Two thirds of answers still never finish,** even with double the room. Those score 21.8% (146/669), against 66.8% (213/319) for finished ones. A specialist that learns to reach an answer could gain a lot here without reasoning any better, so report finished and cut-off answers separately when comparing.

### A grading mistake, found and fixed

Some right visual answers were first marked unreadable. The model wrote `Final Answer:` as a heading with `Answer: E` below it, and the grader took "Answer: E" as the answer itself.

Fixing it turned 14 visual answers from wrong to right and none the other way, so the score went from 34.9% to 36.3%. Law and the first run's law score don't change. v1's visual score would be 28.1% instead of the 27.9% recorded below. The length-limit table further down was made with the old grader and wasn't redone. At 4,096 tokens, visual would be 40% instead of 39%.

The fix was made after seeing these test answers, so it was kept to that one mistake. [`scripts/regrade.py`](../scripts/regrade.py) grades saved answers again without a GPU.

### Coding compared with v1

The same total, as expected, since only 2 answers had hit the old limit. 4 questions changed, 2 each way.

### How it was run

All three ran on the same laptop on the same day with the same settings. Law was paused after 727 questions and finished later. The shortest questions go first, so its two halves aren't comparable with each other.

Settings are in [`v2/run.json`](v2/run.json) and exact counts in [`v2/summary.json`](v2/summary.json).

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

## Choosing the length limit

One long run on 100 practice questions per skill (29 December 2026), then a check of what each shorter limit would have scored. Answers that ran out of room had to commit to a final answer.

| Limit (tokens) | Law | Law cut off | Visual | Visual cut off |
|---|---|---|---|---|
| 512 | 37% | 69 | 29% | 84 |
| 1,024 | 31% | 35 | 36% | 71 |
| 1,536 | 35% | 26 | 41% | 64 |
| **2,048** | **38%** | **22** | **38%** | **60** |
| 3,072 | 38% | 17 | 41% | 56 |
| 4,096 | 37% | 14 | 39% | 54 |

**2,048 was chosen.** Scores have levelled off by then for both skills. With 100 questions, each score is only good to about 9 points either way, so the 3-point wiggles above it aren't evidence of anything.

The plan was to take the shortest limit where going longer added 2 points or less on both skills. Read strictly, that gives 3,072, because visual goes 38, 41, 39. But visual already reached 41% at 1,536, so that dip looks like noise, and 3,072 would add over 2 hours to every run.

**A third of these answers never finish.** At 4,096 tokens, 54 of 100 visual answers were still going, so more room isn't the fix. That's the original model's own weakness, not a fault in the test.

Law barely moves with more reasoning: 37% at 512 tokens and 37% at 4,096.

To repeat this, see [`scripts/compare_limits.py`](../scripts/compare_limits.py).
