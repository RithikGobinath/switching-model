# Training the adapters

Four adapters get trained: one specialist each for law, visual reasoning and coding, and one **shared** adapter, the fair rival. The original model's weights never change.

**Status: the first training made law and visual worse. [What happened, and what changes next.](../experiments/1-first-training/README.md)**

| Adapter | Examples | Time to train | Most memory |
|---|---|---|---|
| Law | 2,319 | 0.6 h | 5.7 GB |
| Visual | 2,952 | 1.0 h | 5.6 GB |
| Coding | 2,952 | 0.5 h | 5.5 GB |
| Shared | 8,223 | 2.1 h | 6.1 GB |

Times are estimates from a trial on an RTX 5060 Laptop. 48 more examples per skill are held back to check that it's learning.

## Keeping the comparison fair

- **Same size.** Each specialist has rank 16 and the shared adapter has rank 48, so it's exactly as big as the three together.
- **Same examples.** The shared adapter sees everything the three specialists see, once each.
- **Same test.** All of them are scored with `baseline.py`, with the same prompts and settings as the [baseline](../baselines/README.md).
- **Settings are chosen on practice questions,** never on test questions, with the same number of tries for each adapter.

## The training data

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
