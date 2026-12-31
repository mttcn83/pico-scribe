#!/bin/sh
# Preserve the caller's directory so relative recording paths keep their meaning.
set -eu
root=$(CDPATH= cd -P -- "$(dirname -- "$0")" && pwd)
venv="$root/.venv"
if [ ! -f "$venv/.desktop-ready" ]; then
    echo "Setting up Pico Scribe's private Python environment. First launch needs internet access." >&2
    if [ -n "${PYTHON:-}" ] || command -v python3.12 >/dev/null 2>&1; then
        "${PYTHON:-python3.12}" -m venv "$venv" >&2
        "$venv/bin/python" -m pip install --disable-pip-version-check --only-binary=:all: -r "$root/runtime/requirements.txt" >&2
    elif command -v uv >/dev/null 2>&1; then
        if [ ! -x "$venv/bin/python" ]; then
            uv venv --python 3.12 "$venv" >&2
        fi
        uv pip install --python "$venv/bin/python" --only-binary=:all: -r "$root/runtime/requirements.txt" >&2
    else
        echo "Install Python 3.12 with venv or uv, then rerun this command." >&2
        exit 1
    fi
    touch "$venv/.desktop-ready"
fi
# Never import Python modules from a directory containing a recording.
export PYTHONPATH="$root"
exec "$venv/bin/python" -P -B -m pico_scribe "$@"
