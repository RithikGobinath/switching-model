# Switching model

Can one small model do better by changing its own weights to suit the task in front of it?

The original model stays frozen. Small add-on weights (LoRA adapters) are trained for law, visual reasoning and coding, and the model picks which one to load. It has to beat two rivals on public benchmarks: the original model, and a single shared adapter of the same total size.

**Phase 1, on a laptop GPU (RTX 5060, 8 GB):**

- [ ] Baseline: score the original Qwen3.5 2B (`baseline.py`, this step)
- [ ] Specialists: train one adapter per skill
- [ ] Shared adapter: same total size, trained on all three
- [ ] Switching: the model picks its own adapter, then compare all versions

Later: a bigger model, real GitHub bug fixing (SWE-bench), and small updates while it works.

## Baseline benchmarks

| Name | Benchmark | Questions | Graded by |
|---|---|---|---|
| `legal` | LEXam, 4 options | about 1,655 | letter match |
| `visual` | MathVision, a fixed sample | 1,250 of 3,040 | option letter, or value for open answers |
| `code` | HumanEval+ | 163 (one broken problem left out) | running the answer against tests |

## Setup (once)

Free up about 20 GB of disk space and update your NVIDIA driver in Windows. Don't install a separate NVIDIA driver inside WSL.

1. In PowerShell as administrator, then restart if asked:

   ```powershell
   wsl --install -d Ubuntu-24.04
   ```

2. Open Ubuntu and check that it sees the GPU:

   ```bash
   nvidia-smi
   ```

3. Get the code and install. The repo is private, so `gh auth login` signs you in first:

   ```bash
   sudo apt update && sudo apt install -y git gh python3-venv bubblewrap
   gh auth login
   gh repo clone RithikGobinath/switching-model ~/switching-model
   cd ~/switching-model
   python3 -m venv venv && source venv/bin/activate
   pip install -r requirements.txt
   ```

`bubblewrap` is the sandbox for the coding benchmark. It runs the model's code with no network and a read-only disk.

## Run

```bash
cd ~/switching-model && source venv/bin/activate

python baseline.py --selftest           # 1. checks the datasets and grading, no GPU
python baseline.py                      # 2. quick look: up to 50 practice questions each
python baseline.py --split test --n 0   # 3. the real baseline: every test question
```

Run them in order. Step 2 prints the time left, so use its pace to plan step 3. You can stop with Ctrl+C and rerun the same command to carry on.

**Leaving step 3 to run overnight:** this version runs only while the laptop is plugged in, pauses if you unplug it, and keeps Windows awake until it finishes. Run it from Ubuntu and leave the window open:

```bash
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(wslpath -w scripts/run_when_plugged_in.ps1)"
```

The policy setting applies to this one command only. Progress is in `results/logs/full.log`.

One question in five is a practice (`dev`) question. Use those for trying settings. Leave the `test` questions for final comparisons.

Past scores, and what was wrong with them, are in [`baselines/`](baselines/README.md).

## Reading the results

- **score** with its **95% range**: a wide range means too few questions.
- **unreadable**: no final answer could be found. Counts as wrong. Above 10%, the score partly measures formatting.
- **cut off**: hit the 2,048-token limit. Law and visual answers must then commit to a final answer, so they still count. Expect this to be common on visual: the original model often never finishes.

Every answer is in `results/original_dev/*.jsonl`. Read a few wrong ones by hand.

These scores won't match published ones, because the prompts and grading differ. Compare only runs made with this script and the same settings.

## If something goes wrong

- **Using a bigger GPU:** `--batch` and `--batch-tokens` default to values tuned for 8 GB. On a 20 GB card, `--batch 48 --batch-tokens 33000` was about 40% faster (peak about 14 GB). Answers shift slightly with batch settings, so only compare scores from runs that used the same ones.
- **Out of memory, or suddenly very slow:** close games and browsers, then add `--batch 8 --out results/batch8`.
- **"PyTorch can't see your GPU":** run `nvidia-smi` in Ubuntu. If that fails, update the Windows driver and run `wsl --shutdown` in PowerShell.
- **Messages about `causal_conv1d` or `flash-linear-attention`:** these are normal. The script uses the built-in version on purpose, so every run is comparable.

## Tests

```bash
pip install pytest && pytest
```

## Before training the specialists

- Don't train on any of these questions. That includes the MathVision questions left out of the sample.
- MathVision's questions come from maths contests, so check visual training data for copies of them.
- HumanEval+ has only 163 usable questions, so it can only show large differences. Add MBPP+ before the final comparison.
