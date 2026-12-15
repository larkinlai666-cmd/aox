#!/bin/sh
set -eu
export PYTHONUTF8=1
entry=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)/engine/cli.py
for command in python3 python py; do
    command -v "$command" >/dev/null 2>&1 || continue
    if [ "$command" = py ]; then
        if py -3 -B -X utf8 -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
            exec py -3 -B -X utf8 "$entry" "$@"
        fi
    elif "$command" -B -X utf8 -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
        exec "$command" -B -X utf8 "$entry" "$@"
    fi
done
echo 'AOX requires Python 3.10 or later.' >&2
exit 2
