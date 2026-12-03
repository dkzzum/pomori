#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/panel"
if [[ ! -x .venv/bin/streamlit ]]; then
    printf '%s\n' 'Окружение панели не установлено. Из папки panel выполните:' \
        '  uv venv --python 3.12 .venv' \
        '  uv pip install --python .venv/bin/python -r requirements.txt' >&2
    exit 1
fi

exec .venv/bin/streamlit run streamlit_app.py --server.address=127.0.0.1 "$@"
