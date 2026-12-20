#!/bin/sh
set -eu
entry=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)/aox.sh
preset=''
auto_update=''
while [ "$#" -gt 0 ]; do
    case "$1" in
        --preset)
            if [ "$#" -lt 2 ] || [ -z "$2" ]; then
                echo 'Usage: install.sh [--preset name_or_path] [--auto-update notify|stable|main|off]' >&2
                exit 2
            fi
            preset=$2
            shift 2
            ;;
        --auto-update)
            if [ "$#" -lt 2 ] || [ -z "$2" ]; then
                echo 'Usage: install.sh [--preset name_or_path] [--auto-update notify|stable|main|off]' >&2
                exit 2
            fi
            case "$2" in
                notify|stable|main|off) auto_update=$2 ;;
                *)
                    echo "Invalid --auto-update mode: $2 (expected notify|stable|main|off)" >&2
                    exit 2
                    ;;
            esac
            shift 2
            ;;
        *)
            echo 'Usage: install.sh [--preset name_or_path] [--auto-update notify|stable|main|off]' >&2
            exit 2
            ;;
    esac
done
sh "$entry" self-check
sh "$entry" sync --apply
if [ -n "$preset" ]; then
    sh "$entry" preset apply "$preset"
fi
sh "$entry" setup
sh "$entry" doctor
if [ -n "$auto_update" ]; then
    sh "$entry" config auto-update "$auto_update"
    if [ "$auto_update" = "stable" ] || [ "$auto_update" = "main" ]; then
        sh "$entry" update --install-schedule
    fi
fi
