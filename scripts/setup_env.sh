#!/usr/bin/env bash
# One-time environment setup (run on EVERY machine that takes part in a run).
#   * creates .venv with Python 3.12 (PySpark 4.x does not support 3.14+ yet)
#   * installs this package (editable) + dev tools
#   * makes the pyspark shipped with $SPARK_HOME importable inside the venv
# Requirements: Java 17+, Apache Spark 4.x unpacked at $SPARK_HOME, `uv` (or python3.12 + pip).
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SPARK_HOME:?set SPARK_HOME to your Spark 4.x install}"
if command -v uv >/dev/null; then
  [[ -x .venv/bin/python ]] || uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -e ".[dev]"
else
  [[ -x .venv/bin/python ]] || python3.12 -m venv .venv
  .venv/bin/pip install -e ".[dev]"
fi
SITE=$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')
PY4J=$(ls "$SPARK_HOME"/python/lib/py4j-*-src.zip | head -1)
printf '%s\n%s\n' "$SPARK_HOME/python" "$PY4J" > "$SITE/spark_home.pth"
.venv/bin/python -c "import pyspark, numba, graphframes; print('pyspark', pyspark.__version__, '| numba', numba.__version__)"
echo "OK. Activate with: source .venv/bin/activate"
