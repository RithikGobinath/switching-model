#!/bin/bash
# Runs the full baseline on every test question and logs it. Safe to rerun: it carries on
# where it stopped, and writes results/logs/DONE once every question is answered.
cd "$(dirname "$0")/.." || exit 1
. venv/bin/activate || exit 1
mkdir -p results/logs
echo $$ > results/logs/run.pid          # lets run_when_plugged_in.ps1 pause exactly this run
log=results/logs/full.log
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1

echo "== start $(date '+%F %T')" >> "$log"
python baseline.py --split test --n 0 >> "$log" 2>&1
python - >> "$log" 2>&1 <<'PY'
import json
import pathlib

path = pathlib.Path("results/original_test/summary.json")
summary = json.loads(path.read_text()) if path.exists() else {}
if len(summary) == 3 and all(v["answered"] == v["expected"] for v in summary.values()):
    pathlib.Path("results/logs/DONE").write_text("done\n")
    print("ALL DONE")
PY
echo "== end $(date '+%F %T')" >> "$log"
