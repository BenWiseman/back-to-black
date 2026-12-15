#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

PYTHON="${PYTHON:-python3}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$HERE/.mplcache"
mkdir -p "$MPLCONFIGDIR"
cleanup() {
    rm -rf "$MPLCONFIGDIR"
}
trap cleanup EXIT

run_log() {
    local script="$1"
    local log="${script%.py}.log"
    echo "Running $script -> $log"
    "$PYTHON" -W ignore "$script" > "$log"
}

run_log swiss_bounce.py
run_log pitch_numbers.py
run_log ideation_routes.py
run_log letter_numbers.py
run_log letter_numbers_extra.py
run_log letter_numbers_fold1.py
run_log closing_numbers.py
run_log adjudicate_pass1.py
run_log adjudicate_letter_m31f.py
run_log adjudicate_letter_mimo.py
run_log adjudicate_letter_referees.py
run_log adjudicate_cqg_referees.py
run_log adjudicate_round2.py

echo "Building figures"
"$PYTHON" letter_figure.py
"$PYTHON" letter_penrose.py

echo "Running number and plant gate"
"$PYTHON" -u letter_number_gate.py > letter_number_gate.log

tail -n 3 adjudicate_round2.log
tail -n 3 letter_number_gate.log
echo "All checks passed."
