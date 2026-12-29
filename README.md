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
| `visual` | MathVista testmini | 1,000 | option or number match |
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

One question in five is a practice (`dev`) question. Use those for trying settings. Leave the `test` questions for final comparisons.

## Reading the results

- **score** with its **95% range**: a wide range means too few questions.
- **unreadable**: no final answer could be found. Counts as wrong. Above 10%, the score partly measures formatting.
- **cut off**: hit the length limit. If this is common, try `--max-new-tokens 2048 --out results/longer`.

Every answer is in `results/original_dev/*.jsonl`. Read a few wrong ones by hand.

These scores won't match published ones, because the prompts and grading differ. Compare only runs made with this script and the same settings.

## If something goes wrong

- **Out of memory:** close games and browsers, then add `--batch 1 --out results/batch1`.
- **"PyTorch can't see your GPU":** run `nvidia-smi` in Ubuntu. If that fails, update the Windows driver and run `wsl --shutdown` in PowerShell.
- **Very slow, with a message about `flash-linear-attention`:** that message is normal, and results are still correct. `pip install flash-linear-attention` may speed it up, but that hasn't been tested here. Decide before step 3 and keep the same choice for every later run.

## Tests

```bash
pip install pytest && pytest
```

## Before training the specialists

- Don't train on any of these questions. MathVista's licence also forbids it.
- MathVista was built from 31 older datasets, so visual training data must be checked for overlap.
- HumanEval+ has only 163 usable questions, so it can only show large differences. Add MBPP+ before the final comparison.
