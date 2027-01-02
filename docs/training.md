# Training the adapters

Four adapters get trained: one specialist each for law, visual reasoning and coding, and one **shared** adapter, the fair rival. The original model's weights never change.

**Status: two of at most three tries done. The [first](../experiments/1-first-training/README.md) made law and visual worse. The [second](../experiments/2-own-answers/README.md) fixed that, but didn't clearly improve anything. The third is [ready to train](#the-third-set-of-training-data-a-bigger-models-right-answers), planned from [published work](research.md).**

| Adapter | Examples | Time to train | Most memory |
|---|---|---|---|
| Law | 2,319 | 0.6 h | 5.7 GB |
| Visual | 2,952 | 1.0 h | 5.6 GB |
| Coding | 2,952 | 0.5 h | 5.5 GB |
| Shared | 8,223 | 2.1 h | 6.1 GB |

These are for the first training, estimated from a trial on an RTX 5060 Laptop. 48 more examples per skill are held back to check that it's learning.

## Keeping the comparison fair

- **Same size.** Each specialist has rank 16 and the shared adapter has rank 48, so it's exactly as big as the three together.
- **Same examples.** The shared adapter sees everything the three specialists see, once each.
- **Same test.** All of them are scored with `baseline.py`, with the same prompts and settings as the [baseline](../baselines/README.md).
- **Settings are chosen on practice questions,** never on test questions, with the same number of tries for each adapter.

## The third set of training data: a bigger model's right answers

Learning from its own answers taught the model little it didn't already do. Published work and a check on our practice questions both pointed to [learning from a bigger model](research.md#our-plan) instead. So Qwen3.5-4B answered the same questions as in the second set, using the same script:

1. It answers each question twice, or four times for law, where fewer of its answers are right.
2. An answer is kept only if it's right, finished within 2,048 tokens, and ends the way the benchmark asks for. Coding answers have to pass all of the problem's tests.
3. At most one answer is kept per question, or two for law.
4. Multiple choice counts only if both tries were right, or three of four for law. By luck alone, either happens about one time in twenty.

What it produced on January 1, 2027, with the details in [`teacher_manifest.json`](../training/teacher_manifest.json):

| Skill | Questions tried | Answers right and finished | Examples kept | Median answer |
|---|---|---|---|---|
| Law | 2,888 | 52% | 1,724, from 1,273 questions | 497 tokens |
| Visual | 4,000 | 64% | 2,699, one per question | 344 tokens |
| Coding | 3,500 | 75% | 3,000, one per question | 128 tokens |

Against the second set:

- **More different questions:** 1,273 instead of 1,074 for law, 2,699 instead of 1,663 for visual, and 3,000 instead of 1,788 for coding.
- **Shorter picture answers,** with a median of 344 tokens instead of 648. Words like "wait" and "actually" show up in 34% of them instead of 54%. That matters, because our model often second-guesses itself until it runs out of room.
- **Some questions have little left to teach.** Our 2B model already got 39% of the visual questions right in all 8 of its own tries, and 11% of the law ones. It got about half of the visual ones and 80% of the law ones right only some of the time, and 9% of each never. We didn't count this for coding.

**The law examples are still the weakest.** Only the final letter is checked, and some of the working is wrong. One example we read explains a US evidence question with German procedure law, and still picks the right letter.

It took an hour and cost $5.06, including a trial.

## The second set of training data: the model's own right answers

In the first training, the adapters copied the short style of answers written by others, and got worse. So [`own_answers.py`](../training/own_answers.py) collects answers the original model wrote itself:

1. It answers each training question several times: 8 for law and visual, 4 for coding.
2. An answer is kept only if it's right, finished within the benchmark's 2,048 tokens, and ends the way the benchmark asks for. Coding answers have to pass all of the problem's tests.
3. Questions it gets right only some of the time come first. Ones it always gets right count once at most, because they teach little.
4. Multiple choice counts only if at least half of the tries were right, so lucky guesses stay out.

| Skill | Questions | License |
|---|---|---|
| Law | [MMMLU](https://huggingface.co/datasets/openai/MMMLU)'s law subjects in German, and [Bar Exam QA](https://huggingface.co/datasets/reglab/barexam_qa) in English | MIT, CC BY-SA 4.0 |
| Visual | The same math sources from MMFineReason, using only the answer keys | Apache 2.0; its sources may have their own |
| Coding | OpenCodeInstruct, using only the tests | CC BY 4.0 |

The law questions are mostly about US law, while the benchmark is mostly Swiss. They can teach the model to work through an exam question, but not Swiss law. LEXam's own open questions have no answer key, so they can't be used this way.

What it produced on December 31, 2026, with the details in [`own_manifest.json`](../training/own_manifest.json):

| Skill | Questions tried | Answers right and finished | Examples kept | Median answer |
|---|---|---|---|---|
| Law | 2,888 | 37% | 1,998, from 1,074 questions | 431 tokens |
| Visual | 4,000 | 49% | 3,000, from 1,663 questions | 648 tokens |
| Coding | 3,500 | 63% | 3,000, from 1,788 questions | 173 tokens |

**The law examples are the weakest.** Only the final letter can be checked, and the working behind a right letter is sometimes wrong: some answers misread the law or cite cases that look made up. Picture answers have the same limit, but a right number is harder to reach by luck. Coding answers are checked by running them.

The same checks [keep test questions out](#keeping-test-questions-out).

## The first set of training data

| Skill | Source | License | Why |
|---|---|---|---|
| Law | [LEXam](https://huggingface.co/datasets/LEXam-Benchmark/LEXam)'s open questions | CC BY 4.0 | Same kind of law as the benchmark, mostly Swiss, in German and English |
| Visual | [MMFineReason](https://huggingface.co/datasets/OpenDataArena/MMFineReason-1.8M-Qwen3-VL-235B-Thinking), math sources only | Apache 2.0; its sources may have their own | Worked solutions to picture questions |
| Coding | [OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) | CC BY 4.0 | Python answers that passed all of their own tests |

Up to 3,000 examples per skill. Answers are at most 1,500 tokens (1,000 for visual), well inside the benchmark's 2,048 limit.

**Visual** uses only the clean write-up at the end of each solution, not the long thoughts before it, and only where the write-up agrees with the answer key.

**Tried and dropped:** [Bar Exam QA](https://huggingface.co/datasets/reglab/barexam_qa), 1,195 US multiple-choice questions. Its supporting passages are quotes from court cases that don't explain the answer, so it would mostly have taught the model to quote cases and guess.

### Keeping test questions out

None of the pages for these sets says they were checked against our benchmarks, so [`prepare_data.py`](../training/prepare_data.py) does it. An example is left out if:

- it shares **10 words in a row** with any question in LEXam's multiple choice, MathVision (all 3,040, not just our sample), HumanEval+ or MBPP+
- its **picture** nearly matches a MathVision one, whatever its size, margins or colors
- it comes from the **same law exam** (course and year) as a multiple-choice question
- it defines a **function with the same name** as a HumanEval+ or MBPP+ one

This can't catch a question that was reworded or translated. The law data is the closest to its benchmark, since both come from LEXam, so a law gain needs the most caution.

## Steps

These rebuild the first training. For the second and third sets of data, see [running it on rented GPUs](running.md#running-it-on-rented-gpus).

```bash
source venv/bin/activate
pip install -r requirements.txt

python training/prepare_data.py          # 1. builds data/, no GPU
python training/train.py law --trial     # 2. a few minutes: speed, memory, time needed
python training/train.py law             # 3. trains adapters/law
python baseline.py --adapter adapters/law --only legal     # 4. scores it on practice questions
```

Repeat for `visual`, `code` and `shared`, or do everything in one night with [`scripts/train_and_score.sh`](../scripts/train_and_score.sh), or faster on [rented GPUs](running.md#running-it-on-rented-gpus). You can stop any of them with Ctrl+C and run the same command to carry on.

`data/manifest.json` records how many examples were kept, where they came from, and why the rest were left out. The one for our data is in [`training/data_manifest.json`](../training/data_manifest.json).

## Reading the results

- **Held-back loss** is printed before and after training, on examples the adapter never saw. If it doesn't fall, the adapter learned nothing useful. If it does fall, the adapter copies its training answers better, which doesn't mean it scores better.
- **A higher score isn't enough on its own.** The original model leaves two thirds of visual answers unfinished, so an adapter can gain just by being brief. Compare finished and cut-off answers separately.
- **HumanEval+ has only 163 usable questions,** so it can only show large differences on its own. MBPP+ adds 377 more, and [`scripts/compare.py`](../scripts/compare.py) counts the two together.
- **Compare question by question.** `scripts/compare.py` counts how many answers each version gained and lost, and how often chance alone would give a gap that big.
