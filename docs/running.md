# Setup and running

- [Setup on Windows with WSL2, or Linux](#setup-on-windows-with-wsl2-or-linux)
- [Setup on plain Windows, without admin rights](#setup-on-plain-windows-without-admin-rights)
- [Run](#run)
- [Bigger GPUs](#bigger-gpus)
- [Leaving it to run overnight](#leaving-it-to-run-overnight)
- [Reading the results](#reading-the-results)
- [If something goes wrong](#if-something-goes-wrong)

## Setup on Windows with WSL2, or Linux

You need about 20 GB of free disk space and an up-to-date NVIDIA driver. With WSL2, install the driver in Windows only, not inside Ubuntu.

1. On Windows, run this in PowerShell as administrator, then restart if asked:

   ```powershell
   wsl --install -d Ubuntu-24.04
   ```

2. Open Ubuntu and check that it sees the GPU:

   ```bash
   nvidia-smi
   ```

3. Get the code and install:

   ```bash
   sudo apt update && sudo apt install -y git python3-venv bubblewrap
   git clone https://github.com/RithikGobinath/switching-model.git ~/switching-model
   cd ~/switching-model
   python3 -m venv venv && source venv/bin/activate
   pip install -r requirements.txt
   ```

`bubblewrap` is the sandbox for the coding benchmark. It runs the model's code with no network and a read-only disk.

## Setup on plain Windows, without admin rights

Law and visual run on plain Windows. Coding doesn't, because the sandbox needs Linux.

With Git and Python 3.12 or newer installed for your user, run this in PowerShell:

```powershell
git clone https://github.com/RithikGobinath/switching-model.git
cd switching-model
py -m venv venv
venv\Scripts\python -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python baseline.py --only legal visual
```

PyTorch comes from its own site here because the usual Windows download doesn't include GPU support.

## Run

```bash
cd ~/switching-model && source venv/bin/activate

python baseline.py --selftest           # 1. checks the datasets and grading, no GPU
python baseline.py                      # 2. quick look: up to 50 practice questions each
python baseline.py --split test --n 0   # 3. the full baseline: every test question
```

Run them in order. Step 2 prints the time left, so use its pace to plan step 3. You can stop with Ctrl+C and run the same command to carry on.

One question in five is a practice (`dev`) question. Use those for trying settings, and leave the `test` questions for final comparisons.

## Bigger GPUs

`--batch` and `--batch-tokens` control how much is answered at once. The defaults suit 8 GB. On a 20 GB RTX 4000 Ada, 96 practice questions gave:

| Options | Time | Peak memory |
|---|---|---|
| `--batch 16 --batch-tokens 11000` (default) | about 600 s | 8.2 GB |
| `--batch 32 --batch-tokens 22000` | 442 s | 12.5 GB |
| **`--batch 48 --batch-tokens 33000`** | **371 s** | **14.0 GB** |
| `--batch 64 --batch-tokens 44000` | 351 s | 17.6 GB |

The third is the best choice for 20 GB. The last is barely faster and leaves no room for long questions.

Answers shift slightly with these settings, so only compare scores from runs that used the same ones.

## Leaving it to run overnight

On a laptop, this version runs only while it's plugged in, pauses if you unplug it, and keeps Windows awake until it finishes. Run it from Ubuntu and leave the window open:

```bash
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(wslpath -w scripts/run_when_plugged_in.ps1)"
```

The policy setting applies to this one command only. Progress is in `results/logs/full.log`. To stop early:

```bash
touch results/logs/STOP
```

## Running it on rented GPUs

[`scripts/modal_run.py`](../scripts/modal_run.py) trains and scores on [Modal](https://modal.com), with several GPUs working side by side. In December 2026, Modal's Starter plan included $30 of computing a month, but needed a card on file.

1. Create an account. Under **Usage & Billing**, set a workspace budget of $30.
2. Install Modal's tool and sign in. This opens your browser:

   ```bash
   pip install modal
   modal token new --expires-in 30d
   ```

3. Send the training data, then try everything on a small scale:

   ```bash
   modal volume create switching-model --version 2
   modal volume put switching-model data data
   modal run scripts/modal_run.py::check
   ```

4. Train all four adapters, and score them and the original model on practice questions. You can close the laptop once it has started:

   ```bash
   modal run --detach scripts/modal_run.py::practice
   ```

5. Get the answers and compare the versions:

   ```bash
   modal volume get switching-model results/practice results
   python scripts/compare.py results/practice
   ```

The check took 10 minutes and cost $0.24 on December 31, 2026. From its speeds, step 4 should take about 2.5 hours and cost about $8 on A10 GPUs.

To build training data from the model's own right answers and train on it, keeping the first results:

```bash
modal run scripts/modal_run.py::own_answers --n 40            # a trial, in its own folder
modal run --detach scripts/modal_run.py::own_answers          # the real thing
modal run --detach scripts/modal_run.py::practice --name own --data own
```

To build it from a bigger model's answers to the same questions instead (this needs the `own` folder from above):

```bash
modal run --detach scripts/modal_run.py::teachers             # are the bigger models better, and do they finish?
modal run --detach scripts/modal_run.py::teacher_data --n 256 # a trial. The real thing carries on from it
modal run --detach scripts/modal_run.py::teacher_data
modal run --detach scripts/modal_run.py::practice --name teacher --data teacher
```

If something stops, run the same command again: finished parts are skipped. `modal billing summary` shows what it has cost.

## Reading the results

- **score** comes with its **95% range**. A wide range means too few questions.
- **unreadable** means no final answer could be found. It counts as wrong. Above 10%, the score partly measures formatting.
- **cut off** means the answer hit the 2,048-token limit. Law and visual answers must then commit to a final answer, so they still count. Expect this to be common on visual, where the original model often never finishes.

Every answer is saved in `results/`, in one `.jsonl` file per benchmark. Read a few wrong ones by hand.

These scores won't match published ones, because the prompts and grading differ. Compare only runs made with this script and the same settings.

## If something goes wrong

- **Out of memory, or suddenly very slow:** close games and browsers, then add `--batch 8 --out results/batch8`.
- **"PyTorch can't see your GPU":** run `nvidia-smi`. If that fails in Ubuntu on Windows, update the Windows driver and run `wsl --shutdown` in PowerShell. On plain Windows, check that PyTorch came from the address above.
- **"Install the sandbox first":** install `bubblewrap`, or leave coding out with `--only legal visual`. Some Linux systems block it even when it's installed. Avoid `--allow-unsandboxed-code`, which runs the model's code with no protection.
- **Messages about `causal_conv1d` or `flash-linear-attention`:** these are normal. The script uses the built-in version on purpose, so every run is comparable.

## Tests

```bash
pip install pytest && pytest
```

They need no GPU or downloads. The sandbox tests are skipped where `bubblewrap` isn't available.

To train the specialists, see [training.md](training.md).
