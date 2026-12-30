#!/bin/bash
# Trains the three specialists, then the shared rival, one after another. Safe to rerun: finished
# ones are skipped and a stopped one carries on. To run it only while plugged in:
#   run_when_plugged_in.ps1 -Script scripts/train_all.sh
cd "$(dirname "$0")/.." || exit 1
. venv/bin/activate || exit 1
mkdir -p results/logs
echo $$ > results/logs/run.pid
log=results/logs/train.log
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1
trap 'exit 130' INT                     # don't start the next one after being stopped

for skill in law visual code shared; do
    echo "== $skill $(date '+%F %T')" >> "$log"
    python training/train.py "$skill" >> "$log" 2>&1 || exit 1
done
echo done > results/logs/DONE
