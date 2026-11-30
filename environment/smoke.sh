#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
p=.venv/bin/python
"$p" test_checkpoint.py
# Use separate fresh directories, same config and seed. Never overwrite runs.
"$p" run.py names --preset smoke --tag continuous-det --threads 1 --deterministic
"$p" run.py names --preset smoke --tag interrupted-det --threads 1 --deterministic --stop-after-stage 2
"$p" run.py names --preset smoke --tag interrupted-det --threads 1 --deterministic --resume
"$p" compare_resume.py runs/names-smoke-lag1-w1-s1234-continuous-det/resume.pt runs/names-smoke-lag1-w1-s1234-interrupted-det/resume.pt
