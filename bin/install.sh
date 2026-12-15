#!/bin/sh
set -eu
entry=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)/aox.sh
preset=''
if [ "$#" -ne 0 ]; then
    if [ "$#" -ne 2 ] || [ "$1" != "--preset" ] || [ -z "$2" ]; then
        echo 'Usage: install.sh [--preset name_or_path]' >&2
        exit 2
    fi
    preset=$2
fi
sh "$entry" self-check
sh "$entry" sync --apply
if [ -n "$preset" ]; then
    sh "$entry" preset apply "$preset"
fi
sh "$entry" setup
sh "$entry" doctor
