#!/usr/bin/env bash
set -eo pipefail
if [[ -r /opt/t3-edgeai-env ]]; then source /opt/t3-edgeai-env; fi
set -u
here="$(cd "$(dirname "$0")" && pwd)"
exec "${PYTHON_BIN:-python3}" "$here/compare.py" "$@"
