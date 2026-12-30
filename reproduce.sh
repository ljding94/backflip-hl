#!/bin/sh
set -eu
cd "$(dirname "$0")"
uv venv --allow-existing --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
cmp policy.py rounds/r09/policy.py
.venv/bin/python eval_policy.py --report
.venv/bin/python render_demo.py
