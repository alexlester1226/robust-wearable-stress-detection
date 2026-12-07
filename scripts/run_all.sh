#!/bin/sh
# Full pipeline from scratch: Stage 1 + Stage 2 for all 9 models (3 literature
# methods, and A and B variants of our 3 models). About 6 h on an Apple M1 Pro.
# Writes to results/rerun/ (set RUN to use another folder); the paper's results
# are in results/final/.      sh scripts/run_all.sh
#
# Two tracks run at the same time:
#   CPU track: feature models (Stage 1 + 2), then the custom deep models' Stage 1
#   GPU track: the Behinaein transformer's Stage 1 on the Apple GPU (MPS)
# When both finish, Stage 2 runs for all deep models.
#
# Every step resumes where it left off, so if the run stops, start it again.
#
# Logs (results/<run>/logs/):
#   run_all.log          one line per step start/finish, with duration
#   <step>.log           everything that step printed: per-epoch losses, per-fold
#                        and per-condition metrics, warnings, full error tracebacks
#   check_env.log        code version, hardware, data and resume state at start
# Summary report: results/<run>/run_summary.md

cd "$(dirname "$0")/.." || exit 1
RUN=${RUN:-rerun}
export RUN
PY=.venv/bin/python
R=results/$RUN
mkdir -p $R/logs
LOG=$R/logs/run_all.log

step() {
    name=$1; shift
    start=$(date +%s)
    echo "=== $(date '+%a %H:%M') START  $name" | tee -a "$LOG"
    echo "=== $(date '+%a %H:%M:%S') START $name: $*" >> "$R/logs/$name.log"
    if "$@" >> "$R/logs/$name.log" 2>&1; then
        status="DONE  "
    else
        status="FAILED"
    fi
    mins=$(( ($(date +%s) - start) / 60 ))
    echo "=== $(date '+%a %H:%M') $status $name (${mins} min, log: $R/logs/$name.log)" | tee -a "$LOG"
}

echo "=== $(date '+%a %H:%M') RUN STARTED" | tee -a "$LOG"
RUN_START=$(date +%s)

# Pre-flight: stop early if data or disk space is missing.
if ! $PY -u -m scripts.check_env > $R/logs/check_env.log 2>&1; then
    echo "=== $(date '+%a %H:%M') FAILED pre-flight check, nothing was run (see $R/logs/check_env.log)" | tee -a "$LOG"
    cat $R/logs/check_env.log
    exit 1
fi
grep -E "code version|GPU|free disk|checkpoints|rows" $R/logs/check_env.log | sed 's/^/    /' | tee -a "$LOG"

# GPU track (~3 h): Behinaein transformer, ECG (chest) and BVP (wrist).
step stage1_behinaein   $PY -u -m scripts.run_stage1_deep --models behinaein --sensors chest wrist &
GPU_TRACK=$!

# CPU track (~6 h): feature models, then our networks (A and B variants).
step stage1_features    $PY -u -m scripts.run_stage1_features
step stage2_features    $PY -u -m scripts.run_stage2 --part features
step stage1_custom_deep $PY -u -m scripts.run_stage1_deep --models dual_cnn_gru se_cnn dual_cnn_gru_lossaware se_cnn_lossaware --sensors chest wrist both

wait $GPU_TRACK

# Stage 2, all deep models (~1.5 h); conditions already done are skipped.
step stage2_deep        $PY -u -m scripts.run_stage2 --part deep

hours=$(( ($(date +%s) - RUN_START) / 3600 ))
mins=$(( (($(date +%s) - RUN_START) % 3600) / 60 ))
echo "=== $(date '+%a %H:%M') ALL STEPS FINISHED (${hours}h${mins}m)" | tee -a "$LOG"

# Summary report.
$PY -m scripts.summarize_run > $R/logs/summarize_run.log 2>&1
echo "=== Summary written to $R/run_summary.md" | tee -a "$LOG"
