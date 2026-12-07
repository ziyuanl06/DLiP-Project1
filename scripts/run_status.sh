#!/usr/bin/env bash
# Short status of the training runs on the GPU pod. Run ON THE STUDIO:
#     bash scripts/run_status.sh
# (in Claude Code: ! bash scripts/run_status.sh)
#
# Shows per run: the current progress line (epoch, step, ms/step, training MAE) and the finished
# epochs from history.csv (val_mae_elo, learning rate), plus GPU use. Changes nothing.
POD_HOST="${POD_HOST:-ubuntu@117.18.102.45}"
POD_PORT="${POD_PORT:-31045}"

ssh -p "$POD_PORT" -o ConnectTimeout=20 -o BatchMode=yes "$POD_HOST" 'bash -s' <<'EOF'
echo "pod time: $(date -u '+%Y-%m-%d %H:%M') UTC | training processes running: $(pgrep -fc 'python -u src/train_rep.py')"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/GPU: /'
for log in ~/logs/clock.log ~/logs/noclock.log; do
    name=$(basename "$log" .log)
    run=$(grep -a -m1 "Run folder" "$log" | awk '{print $3}')
    echo
    echo "== $name  ($(basename "$run"))"
    # last epoch header and progress line, without colour codes
    clean=$(tr '\r' '\n' < "$log" | sed 's/\x1b\[[0-9;]*m//g')
    echo "   $(echo "$clean" | grep -a '^Epoch' | tail -1)  $(echo "$clean" | grep -a '/27000' | tail -1 | sed 's/━//g' | tr -s ' ')"
    echo "$clean" | grep -a -i -E 'error|traceback|early stopping|restoring' | tail -2 | sed 's/^/   ! /'
    if [ -f "$run/history.csv" ]; then
        echo "   finished epochs (epoch, minutes, learning rate, train MAE, val MAE):"
        tail -n +2 "$run/history.csv" | awk -F, '{printf "     %3d  %5.1f  %.1e  %6.1f  %6.1f\n", $1+1, $2/60, $3, $5, $7}' | tail -5
    fi
done
EOF
