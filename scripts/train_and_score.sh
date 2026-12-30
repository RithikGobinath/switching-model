#!/bin/bash
# Trains the three specialists and the shared rival, then scores them and the original model on the
# PRACTICE questions. Safe to rerun: finished parts are skipped and a stopped one carries on.
# To run it only while plugged in:
#   run_when_plugged_in.ps1 -Script scripts/train_and_score.sh
cd "$(dirname "$0")/.." || exit 1
. venv/bin/activate || exit 1
mkdir -p results/logs
echo $$ > results/logs/run.pid
log=results/logs/train.log
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1
trap 'exit 130' INT                     # don't start the next part after being stopped

step() {
    echo "== $1 $(date '+%F %T')" >> "$log"
    shift
    "$@" >> "$log" 2>&1 || exit 1
}
score() {                               # name, then the benchmarks to run
    local name=$1; shift
    local with=(); [ "$name" = original ] || with=(--adapter "adapters/$name")
    step "score $name" python baseline.py --split dev --n 0 --only "$@" "${with[@]}" --out "results/practice/$name"
}

for skill in law visual code shared; do
    step "train $skill" python training/train.py "$skill"
done
score original legal visual code
score law legal
score visual visual
score code code
score shared legal visual code
echo done > results/logs/DONE
