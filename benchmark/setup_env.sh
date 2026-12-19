#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -f benchmark/.venv/pyvenv.cfg ]]; then
  uv venv benchmark/.venv --python 3.11
fi
py=benchmark/.venv/bin/python
if [[ -f benchmark/.venv/Scripts/python.exe ]]; then py=benchmark/.venv/Scripts/python.exe; fi
uv pip sync --python "$py" benchmark/requirements.txt
"$py" benchmark/setup_toolbox.py
