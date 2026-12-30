#!/bin/sh
set -eu
cd "$(dirname "$0")"
uv venv --allow-existing --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
cmp policy.py rounds/r02/policy.py
.venv/bin/python - <<'PY'
import ast
from pathlib import Path

source = Path("policy_golf.py").read_bytes()
assert len(source) < 400
assert not any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(ast.parse(source)))
assert b'__import__' not in source
PY
.venv/bin/python eval_backflip.py --report
.venv/bin/python render_demo.py
