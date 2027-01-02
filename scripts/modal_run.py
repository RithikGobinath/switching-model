"""Trains and scores on rented GPUs at modal.com, several at once. Setup is in docs/running.md.

    modal run scripts/modal_run.py::check                 a few cents: sandbox, speed and memory
    modal run --detach scripts/modal_run.py::practice     trains all four adapters, then scores the
                                                          original and every adapter on practice questions
    modal run scripts/modal_run.py::own_answers --n 40    a small trial of the next one
    modal run --detach scripts/modal_run.py::own_answers  builds training data from the model's own right
                                                          answers, see training/own_answers.py
    modal run --detach scripts/modal_run.py::teachers     asks two bigger models our practice questions
    modal run --detach scripts/modal_run.py::teacher_data builds training data from a bigger model's answers

With --detach it carries on after you close the laptop. Everything is kept in a Modal volume called
switching-model, and finished parts are skipped, so after a problem you can run the same command again.

Every job has a time limit. Even if all of them ran to the limit, `practice` would cost under $30 at
Modal's December 2026 prices. Set a workspace budget in Modal as well, under Usage & Billing.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import modal

GPU = os.environ.get("SWITCHING_GPU", "A10")        # A10: 24 GB, the cheapest per question so far
BATCH = ("--batch", "48", "--batch-tokens", "33000")    # suits 20 GB or more, see docs/running.md
SKILLS = ("law", "visual", "code", "shared")
BENCHES = ("legal", "visual", "code", "mbpp")
HOUR = 3600
STORE, REPO = Path("/store"), Path("/repo")
HERE = Path(__file__).resolve().parents[1]

app = modal.App("switching-model")
volume = modal.Volume.from_name("switching-model", create_if_missing=True, version=2)
image = modal.Image.debian_slim(python_version="3.12").apt_install("bubblewrap")
# vLLM writes many answers at once, far faster. Only for making training data: scores always come from
# baseline.py, because answers differ slightly between the two
engine = modal.Image.debian_slim(python_version="3.12").pip_install("vllm==0.36.0")
engine_with_datasets = engine.pip_install("datasets==5.2.0")      # the same version as requirements.txt


def with_our_files(i):
    return (i.env({"HF_HOME": f"{STORE}/hf", "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
            .add_local_file(HERE / "baseline.py", f"{REPO}/baseline.py")
            .add_local_file(HERE / "baselines/v2/run.json", f"{REPO}/baselines/v2/run.json")
            .add_local_file(HERE / "scripts/compare.py", f"{REPO}/scripts/compare.py")
            .add_local_dir(HERE / "training", f"{REPO}/training", ignore=["__pycache__"]))


if modal.is_local():                                 # the files are already there on Modal's side
    image = with_our_files(image.pip_install_from_requirements(str(HERE / "requirements.txt")))
    engine, engine_with_datasets = with_our_files(engine), with_our_files(engine_with_datasets)

# The GPU jobs run code the model wrote. bubblewrap shuts it in, and the whole job is offline as well.
gpu_job = dict(image=image, gpu=GPU, cpu=2.0, memory=16384, volumes={str(STORE): volume}, block_network=True)


def run(name, *command, online=False):
    """Runs one of our scripts, showing its output and keeping a copy in the volume."""
    volume.reload()
    log = STORE / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, **({} if online else {"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}))
    with log.open("a", encoding="utf-8") as f:
        f.write(f"== {' '.join(command)}\n")
        with subprocess.Popen(["python", *command], cwd=STORE, env=env, text=True, errors="replace",
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as p:
            for line in p.stdout:
                print(f"[{name}] {line}", end="", flush=True)
                f.write(line)
    volume.commit()
    if p.returncode:
        raise RuntimeError(f"{name} stopped with an error. See logs/{name}.log in the volume.")


@app.function(image=image, cpu=2.0, memory=8192, timeout=HOUR, volumes={str(STORE): volume})
def prepare(data="data"):
    """Downloads the model and the benchmarks once, so that the GPU jobs can run offline."""
    import sys
    sys.path.insert(0, str(REPO))
    import baseline
    from huggingface_hub import snapshot_download
    volume.reload()
    missing = [f"{data}/{s}.jsonl" for s in ("law", "visual", "code") if not (STORE / data / f"{s}.jsonl").exists()]
    if missing:
        raise SystemExit(f"Missing: {', '.join(missing)}. Run: modal volume put switching-model {data} {data}")
    known = json.loads((REPO / "baselines/v2/run.json").read_text())["revision"]
    snapshot_download(baseline.MODEL)
    found = baseline.model_revision(baseline.MODEL)
    if found != known:
        raise SystemExit(f"The model has changed since the baseline: {found} instead of {known}")
    for bench in BENCHES:
        print(f"{bench}: {len(baseline.LOADERS[bench]())} questions", flush=True)
    volume.commit()


@app.function(timeout=3 * HOUR, max_containers=4, **gpu_job)
def train(skill, data, adapters):
    run(f"{adapters}-train-{skill}", f"{REPO}/training/train.py", skill, "--data", data,
        "--out", f"{adapters}/{skill}")
    record = json.loads((STORE / adapters / skill / "train.json").read_text())
    if "after" not in record["held_back"]:
        raise RuntimeError(f"{skill} was stopped before it finished. Run the same command to carry on.")
    return skill, record["seconds"], record["held_back"]


@app.function(timeout=2 * HOUR, max_containers=5, **gpu_job)
def score(version, adapters, results):
    volume.reload()
    first = STORE / "results/practice/original"
    if version == "original" and first.exists() and not (STORE / results / version).exists():
        shutil.copytree(first, STORE / results / version)      # the same model and settings: no need to repeat
    adapter = () if version == "original" else ("--adapter", f"{adapters}/{version}")
    run(f"{adapters}-score-{version}", f"{REPO}/baseline.py", "--split", "dev", "--n", "0", "--only", *BENCHES,
        *BATCH, *adapter, "--out", f"{results}/{version}")
    return version, json.loads((STORE / results / version / "summary.json").read_text())


@app.function(image=image, timeout=8 * HOUR, volumes={str(STORE): volume})
def practice(name: str = "", data: str = "data"):
    """Trains everything side by side, then scores every version on the practice questions.

    Each experiment after the first gets a name, so that nothing from an earlier one is replaced:
    --name own --data own trains adapters-own/ on own/ and scores into results/practice-own/."""
    adapters, results = (f"{x}-{name}" if name else x for x in ("adapters", "results/practice"))
    prepare.remote(data)
    ready, failed = ["original"], []
    for result in train.starmap([(s, data, adapters) for s in SKILLS], return_exceptions=True):
        if isinstance(result, BaseException):
            failed.append(str(result))
            continue
        skill, seconds, held = result
        ready.append(skill)
        print(f"{skill}: trained in {seconds / 60:.0f} min. Held-back loss {held['before']} -> {held['after']}")
    for result in score.starmap([(v, adapters, results) for v in ready], return_exceptions=True):
        if isinstance(result, BaseException):
            failed.append(str(result))
            continue
        version, summary = result
        print(f"{version}: " + ", ".join(f"{k} {v['correct']}/{v['answered']}" for k, v in summary.items()))
    if failed:
        raise RuntimeError("Not everything finished:\n" + "\n".join(failed))
    print("All done. To get the results:\n"
          f"    modal volume get switching-model {results} results\n"
          f"    python scripts/compare.py {results}")


OWN = f"{REPO}/training/own_answers.py"


@app.function(image=image, cpu=4.0, memory=16384, timeout=2 * HOUR, volumes={str(STORE): volume})
def own_questions(skill, n, folder):
    if n or not (STORE / folder / "questions" / f"{skill}.jsonl").exists():
        run(f"{folder}-questions-{skill}", OWN, "questions", skill, "--n", str(n), "--out", folder, online=True)


@app.function(timeout=3 * HOUR, max_containers=3, **{**gpu_job, "image": engine})
def own_tries(skill, folder, *more):
    run(f"{folder}-tries-{skill}", OWN, "tries", skill, "--out", folder, *more)


@app.function(image=image, cpu=8.0, memory=16384, timeout=HOUR, volumes={str(STORE): volume}, block_network=True)
def own_pick(skill, folder, *more):
    run(f"{folder}-pick-{skill}", OWN, "pick", skill, "--out", folder, *more)


@app.function(image=image, timeout=8 * HOUR, volumes={str(STORE): volume})
def own_answers(n: int = 0):
    """Questions, tries and picking for all three skills side by side. A trial goes to its own folder."""
    folder = f"own-trial-{n}" if n else "own"
    failed = []
    for step in (own_questions, own_tries, own_pick):
        jobs = [(s, n, folder) if step is own_questions else (s, folder) for s in ("law", "visual", "code")]
        failed += [str(r) for r in step.starmap(jobs, return_exceptions=True) if isinstance(r, BaseException)]
        if failed:
            raise RuntimeError("Not everything finished:\n" + "\n".join(failed))
    print(f"All done. To get it:  modal volume get switching-model {folder} .")


TEACHERS = f"{REPO}/training/teachers.py"


@app.function(image=image, cpu=2.0, memory=8192, timeout=HOUR, volumes={str(STORE): volume})
def teacher_download(model):
    from huggingface_hub import snapshot_download
    volume.reload()
    snapshot_download(f"Qwen/{model}")
    volume.commit()


@app.function(timeout=HOUR, max_containers=3, **{**gpu_job, "image": engine_with_datasets})
def teacher_answers(model):
    run(f"teachers-{model}", TEACHERS, "answer", model)


@app.function(image=image, cpu=8.0, memory=16384, timeout=HOUR, volumes={str(STORE): volume}, block_network=True)
def teacher_marks():
    run("teachers-mark", TEACHERS, "mark")


@app.function(image=image, timeout=2 * HOUR, volumes={str(STORE): volume})
def teachers():
    """Is a bigger model of the same family worth learning from? No training."""
    models = {"Qwen3.5-2B": GPU, "Qwen3.5-4B": GPU, "Qwen3.5-9B": "L40S"}     # 9B doesn't fit on an A10 with room to work
    list(teacher_download.map(models))
    jobs = [teacher_answers.with_options(gpu=gpu).spawn(model) for model, gpu in models.items()]
    for job in jobs:
        job.get()
    teacher_marks.remote()
    print("All done. To get it:  modal volume get switching-model results/teachers results")


@app.function(image=image, cpu=2.0, memory=8192, timeout=HOUR, volumes={str(STORE): volume})
def same_questions(old, new):
    """The same questions and pictures in a new folder, already checked against every benchmark."""
    volume.reload()
    for part in ("questions", "pictures", "notes"):
        if not (STORE / new / part).exists():
            shutil.copytree(STORE / old / part, STORE / new / part)
    volume.commit()


@app.function(image=image, timeout=8 * HOUR, volumes={str(STORE): volume})
def teacher_data(n: int = 0, gpu: str = "L40S"):
    """Qwen3.5-4B answers the questions in own/. Right, finished answers go to teacher/.

    With --n only the first n questions per skill. Running it again without --n carries on from there."""
    who = ("--model", "Qwen/Qwen3.5-4B")
    same_questions.remote("own", "teacher")
    ask = own_tries.with_options(gpu=gpu, timeout=6 * HOUR)
    # It gets fewer law questions right, so they get more tries. Chance alone would get 3 of 4 right about
    # as often as 2 of 2, so this is no easier on lucky guesses
    tries = dict(law=4, visual=2, code=2)
    picks = dict(law=("--per-question", "2", "--agree", "0.75"), visual=("--per-question", "1", "--agree", "1"),
                 code=("--per-question", "1", "--agree", "1"))
    failed = []
    for step in (ask, own_pick):
        jobs = [(s, "teacher", *who, *(("--tries", str(tries[s]), "--n", str(n)) if step is ask else picks[s]))
                for s in tries]
        failed += [str(r) for r in step.starmap(jobs, return_exceptions=True) if isinstance(r, BaseException)]
        if failed:
            raise RuntimeError("Not everything finished:\n" + "\n".join(failed))
    print("All done. To get it:  modal volume get switching-model teacher .")


@app.function(timeout=HOUR // 2, **gpu_job)
def check_gpu():
    run("check", f"{REPO}/baseline.py", "--selftest", "--only", "code", "mbpp")
    run("check", f"{REPO}/training/train.py", "law", "--trial")
    run("check", f"{REPO}/training/train.py", "shared", "--trial")
    run("check", f"{REPO}/baseline.py", "--split", "dev", "--n", "48", "--only", *BENCHES, *BATCH,
        "--out", f"results/check-{GPU}")


@app.function(timeout=HOUR // 2, **gpu_job)
def time_training(data: str = "own"):
    """How long training would take on some data. Saves nothing."""
    for skill in SKILLS:
        run(f"{data}-time-{skill}", f"{REPO}/training/train.py", skill, "--trial", "--data", data)


@app.local_entrypoint()
def check():
    """Tries everything once on a small scale. The training trial saves nothing."""
    prepare.remote()
    check_gpu.remote()
