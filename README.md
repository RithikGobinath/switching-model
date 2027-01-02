<h1 align="center">Switching Model</h1>

<p align="center"><b>Can one small model do better by changing its own weights to suit the task in front of it?</b></p>

<p align="center">
  <a href="https://github.com/RithikGobinath/switching-model/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/RithikGobinath/switching-model/actions/workflows/tests.yml/badge.svg?branch=main"></a>
  <img alt="Python 3.12 or newer" src="https://img.shields.io/badge/python-3.12%2B-3776AB">
  <img alt="Status: in progress" src="https://img.shields.io/badge/status-in%20progress-9a6700">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-1a7f37"></a>
</p>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/how-it-works-dark.svg">
  <img alt="A task goes to the base model, whose weights stay frozen. The model picks one of three adapters, for law, visual reasoning or coding, loads it and answers. When a new task arrives, it picks again." src="docs/images/how-it-works-light.svg">
</picture>
</p>

> [!NOTE]
> **This is an experiment in progress.** The first adapters made the model **worse** at law and visual questions. The second ones fixed that, but [didn't clearly improve anything](experiments/2-own-answers/README.md). Nothing here shows that switching helps yet. The third try follows [published work](docs/research.md).

## The idea

A language model usually has one fixed set of weights for everything. Here, the original model stays frozen, and each skill gets its own small set of add-on weights, called a **LoRA adapter**. The model picks the adapter that suits the task, and picks again when the task changes.

Switching only counts as a success if it beats two rivals on public benchmarks:

1. **The original model,** with no adapters.
2. **One shared adapter** of the same total size, trained on all three skills. This is the harder test: it shows whether *switching* helps, or whether any extra training would have done the same.

## Progress

| Step | Status |
|---|---|
| **1. Baseline:** score the original model | 🟢 Done |
| **2. Specialists:** train one adapter per skill | 🟡 No clear gain after two of three tries: [first](experiments/1-first-training/README.md), [second](experiments/2-own-answers/README.md) |
| **3. Shared adapter:** train the fair rival | 🟡 Trained alongside the specialists, and about as good |
| **4. Switching:** let the model choose, then compare all versions | ⚪ Planned |
| **Later:** a bigger model, real GitHub bug fixing (SWE-bench), and small updates while it works | ⚪ Planned |

## How it's measured

The model is [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), scored on 3,445 questions from four public benchmarks:

| Skill | Benchmark | Questions | Graded by |
|---|---|---|---|
| Law | [LEXam](https://arxiv.org/abs/2505.12864), multiple choice | 1,655 | Matching the letter |
| Visual reasoning | [MathVision](https://arxiv.org/abs/2402.14804), a fixed sample | 1,250 | Matching the letter or the value |
| Coding | [HumanEval+ and MBPP+](https://arxiv.org/abs/2305.01210) | 163 + 377 | Running the code against tests |

To keep comparisons honest:

- **Practice and test questions are separate.** One question in five is for trying settings. The rest are only for final scores.
- **Every score comes with a 95% range,** so small differences aren't mistaken for real ones.
- **Runs with different settings can't be mixed.** The exact model version and settings are saved with every run.
- **Code written by the model runs in a sandbox** with no network and a read-only disk.

## Baseline results

The original model, with no adapters, on the test questions:

| Skill | Score | 95% range |
|---|---|---|
| Law | 35.8% (479/1,338) | 33.3-38.4% |
| Visual reasoning | 36.3% (359/988) | 33.4-39.4% |
| Coding (HumanEval+ only) | 53.1% (69/130) | 44.5-61.4% |

Guessing would score about 25% on law. MBPP+ was added later, because 130 questions can only show large differences, so the original model still needs a score on it.

**These are the scores to beat.** They come from a second, fairer run. The first one's answer-length limit cut off 34% of law answers and 72% of visual ones, so a specialist could have "won" just by being brief. The second doubled the limit and made unfinished answers commit to a final choice.

**The model's biggest weakness on visual is finishing.** Two thirds of its answers still run out of room, and those score 22%, against 67% for the ones it finishes. The full story is in [`baselines/`](baselines/README.md).

## What went wrong, and what changed

- **The model copied the prompt.** Told to finish with `Answer: <letter>`, it often wrote exactly that. The placeholder is gone.
- **The grader missed some right answers.** A `Final Answer:` heading with the answer on the line below was marked unreadable. Fixing it added 14 right visual answers and changed nothing on law.
- **One HumanEval+ problem can't be graded.** The published test for `HumanEval/32` passes its arguments in the wrong order. Even with that corrected, the official solution fails 7 of its 886 inputs, so it's left out.
- **One MBPP+ problem can't be graded either.** `Mbpp/596` asks for the size of a tuple in memory, which depends on the version of Python.
- **MathVista was too easy.** The original model scored 80% on 50 practice questions, which left little room to improve. MathVision replaced it.
- **Answering one group at a time was slow.** Now finished answers leave every 512 tokens and new ones take their place.

## Try it

You need an NVIDIA GPU with at least 8 GB of memory, and Linux or WSL2 for the coding benchmark.

```bash
git clone https://github.com/RithikGobinath/switching-model.git
cd switching-model
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python baseline.py --selftest           # checks the datasets and grading, no GPU
python baseline.py                      # quick look: up to 50 practice questions each
python baseline.py --split test --n 0   # the full baseline: every test question
```

You can stop with Ctrl+C and run the same command to carry on. Setup from scratch, plain Windows, bigger GPUs and troubleshooting are in [`docs/running.md`](docs/running.md).

## What's in the repo

| Path | What it is |
|---|---|
| [`baseline.py`](baseline.py) | Loads the benchmarks, runs the model, grades the answers and reports scores |
| [`baselines/`](baselines/README.md) | Past scores, their known problems, and how settings were chosen |
| [`experiments/`](experiments) | What was tried, and what happened |
| [`scripts/`](scripts) | Runners for overnight and for rented GPUs, and tools for comparing versions and re-grading saved answers |
| [`tests/`](tests/test_baseline.py) | Tests for grading, the sandbox, batching, training data and training |
| [`training/`](docs/training.md) | Builds the training data and trains the adapters |
| [`docs/`](docs/running.md) | Guides for [running](docs/running.md) and [training](docs/training.md), and [what published work says](docs/research.md) |

## Related work

Models that adapt themselves are an active research area. This project's angle is a small model on ordinary hardware, judged against a shared adapter of the same size.

- [WeAct](https://arxiv.org/abs/2610.26847) lets an agent load adapters as tool calls. It averaged 45.5% across eight benchmarks, against 38.7% for a single adapter of the same total size.
- [Transformer²](https://arxiv.org/abs/2501.06252) mixes learned "expert" vectors into the weights for each prompt.
- [SEAL](https://arxiv.org/abs/2506.10943) has a model write its own training data and instructions, then update itself.
- [Agentic test-time training](https://arxiv.org/abs/2607.03441) updates a LoRA adapter while an agent is working.
- [Language Models Can Rewrite Their Own Weights](https://arxiv.org/abs/2611.21885) has a model edit its own weights without training.

## Credits and license

A project by [Rithik Gobinath](https://github.com/RithikGobinath), built with [Claude Code](https://claude.com/claude-code), which wrote most of the code.

The code is under the [MIT license](LICENSE). The benchmarks and the model aren't included here, and keep their own licenses.
