#!/usr/bin/env bash
# The whole run on the experiment server (DESIGN.md, Section 7): the tests, the validation against the paper,
# the crypto costs of this machine, every experiment, the summaries, and one archive of the results to copy back.
#
#   nohup bash run_server.sh > /dev/null 2>&1 &
#   tail -f results/server.log
#
# Run it again after an interruption: the runs already written are kept and crypto.csv is reused, since
# measuring the costs again would void those runs. Environment: VBSIM_WORKERS (default: the logical CPUs, at
# most one per 1.2 GB of available memory), VBSIM_PROFILE (full), VBSIM_OUT (results), VBSIM_PYTHON (python3).
set -euo pipefail
cd "$(dirname "$0")"

PY=${VBSIM_PYTHON:-python3}
PROFILE=${VBSIM_PROFILE:-full}
OUT=${VBSIM_OUT:-results}
KB_PER_WORKER=1258291   # 1.2 GB: a worker of E6 holds up to 1.1 GB

default_workers() {
    local cpus by_memory
    cpus=$(getconf _NPROCESSORS_ONLN)
    if [ -r /proc/meminfo ]; then
        by_memory=$(awk -v per="$KB_PER_WORKER" '/^MemAvailable:/ {print int($2 / per)}' /proc/meminfo)
        if [ "$by_memory" -lt "$cpus" ]; then cpus=$by_memory; fi
    fi
    echo $(( cpus > 0 ? cpus : 1 ))
}

step() { printf '\n=== %s %s\n' "$(date '+%F %T')" "$*"; }

WORKERS=${VBSIM_WORKERS:-$(default_workers)}
mkdir -p "$OUT"
echo "logging to $OUT/server.log"
exec >>"$OUT/server.log" 2>&1

step "host"
"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))' || { echo "vbsim needs Python 3.10 or later"; exit 2; }
"$PY" --version
openssl version || true
lscpu 2>/dev/null || uname -a
free -g 2>/dev/null || true

step "tests"
"$PY" -m unittest discover -s tests -t .
step "validation against the paper"
"$PY" -m vbsim.validate
if [ -s "$OUT/crypto.csv" ]; then
    step "crypto costs: keeping $OUT/crypto.csv"
else
    step "crypto costs"
    "$PY" -m vbsim.bench --out "$OUT"
fi

step "experiments, profile $PROFILE, $WORKERS workers"
"$PY" -m vbsim.experiments --all --profile "$PROFILE" --out "$OUT" --list
status=0
"$PY" -m vbsim.experiments --all --profile "$PROFILE" --out "$OUT" --workers "$WORKERS" || status=$?
if [ "$status" -ne 0 ]; then echo "some runs failed (tracebacks above); run this script again to retry them"; fi
step "summaries"
"$PY" -m vbsim.experiments.summary --results "$OUT"

archive="$(dirname "$OUT")/$(basename "$OUT")-$(hostname -s)-$(date +%Y%m%d-%H%M).tgz"
step "done after $(( SECONDS / 60 )) min, status $status; archive $archive"
tar czf "$archive" -C "$(dirname "$OUT")" "$(basename "$OUT")"
exit "$status"
