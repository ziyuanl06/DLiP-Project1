#!/usr/bin/env bash
# Copy the run folders from the GPU pod back to the shared runs folder on the Mac Studio.
#
# Run ON THE STUDIO (the pod cannot reach the Studio, so the Studio fetches):
#     bash scripts/sync_runs.sh             # every 30 minutes, until stopped with Ctrl-C
#     bash scripts/sync_runs.sh --once      # one copy, e.g. the final one before deleting the pod
#
# For the full runs, start it in tmux, so it keeps going when VS Code disconnects:
#     tmux new -s sync 'bash scripts/sync_runs.sh'
#
# rsync copies only new or changed files, and never deletes anything on the Studio.
# The pod has no persistent storage: everything not copied back is lost when it is deleted.
#
# Pod address: change POD_HOST / POD_PORT if the pod is recreated, or set them when calling:
#     POD_PORT=12345 bash scripts/sync_runs.sh
set -uo pipefail

POD_HOST="${POD_HOST:-ubuntu@117.55.199.86}"
POD_PORT="${POD_PORT:-31172}"
POD_RUNS="${POD_RUNS:-runs/}"                       # ~/runs/ on the pod
LOCAL_RUNS="${LOCAL_RUNS:-/Users/Shared/DLiP/runs/}"
INTERVAL="${INTERVAL:-1800}"                        # seconds between copies

sync_once() {
    echo "== $(date '+%Y-%m-%d %H:%M:%S') copying $POD_HOST:$POD_RUNS -> $LOCAL_RUNS"
    if rsync -a --partial -e "ssh -p $POD_PORT -o ConnectTimeout=20 -o BatchMode=yes" \
            "$POD_HOST:$POD_RUNS" "$LOCAL_RUNS"; then
        # Short status: last line (latest epoch) of every history.csv changed in the last 2 hours
        find "$LOCAL_RUNS" -maxdepth 2 -name history.csv -mmin -120 | while read -r h; do
            echo "   $(basename "$(dirname "$h")"): $(tail -1 "$h")"
        done
    else
        echo "   rsync FAILED (pod unreachable?), trying again next time"
    fi
}

if [ "${1:-}" = "--once" ]; then
    sync_once
    exit 0
fi

while true; do
    sync_once
    sleep "$INTERVAL"
done
