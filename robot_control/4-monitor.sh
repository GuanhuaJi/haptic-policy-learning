#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

# Fall back to the active X display if DISPLAY isn't inherited
# (e.g. when launched from a TTY or a shell where it wasn't exported).
if [ -z "${DISPLAY:-}" ]; then
    for sock in /tmp/.X11-unix/X*; do
        [ -e "$sock" ] || continue
        export DISPLAY=":${sock##*/X}"
        break
    done
fi
if [ -z "${XAUTHORITY:-}" ] && [ -f "$HOME/.Xauthority" ]; then
    export XAUTHORITY="$HOME/.Xauthority"
fi

exec ./.venv/bin/python ./4-monitor/camera_view.py "$@"
