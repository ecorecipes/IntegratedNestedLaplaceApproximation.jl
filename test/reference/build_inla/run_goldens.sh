#!/usr/bin/env bash
## Run golden scripts (test/reference/R/*.R) with one inla program, writing the
## golden files into a scratch directory instead of test/reference/golden.
##
##   test/reference/build_inla/run_goldens.sh <binary> <outdir> [script ...]
##
## <binary> is INLA_REFERENCE_BINARY: official, rmathjl, fixes or the path of an
## inla.run; with fixes, INLA_FIXES_CALL can name another build of the fixes
## (its inla.run), run with their R package. Scripts are named without
## directory or .R; by default every script except golden_io.R. Each script's
## log is <outdir>/logs/<script>.log, and <outdir>/status.txt gets
## "<script> <exit status> <seconds>".
##
## Environment: INLA_REFERENCE_SETUP [$INLA_REFERENCE_DIR/setup.R], PARALLEL [2]
## (scripts run at once). R's temporary files (R-INLA's model directories)
## go to <outdir>/tmp.
set -euo pipefail

[ $# -ge 2 ] || { sed -n '2,15p' "$0"; exit 1; }
binary=$1
out=$2
shift 2
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$ROOT"
mkdir -p "$out/logs" "$out/tmp"
out=$(cd "$out" && pwd)

export INLA_REFERENCE_SETUP=${INLA_REFERENCE_SETUP:-${INLA_REFERENCE_DIR:?set INLA_REFERENCE_SETUP or INLA_REFERENCE_DIR}/setup.R}
export INLA_REFERENCE_BINARY=$binary
export INLA_GOLDEN_DIR=$out
export TMPDIR=$out/tmp
[ -f test/reference/deterministic/libfakeclock.dylib ] \
    || cc -O2 -dynamiclib -o test/reference/deterministic/libfakeclock.dylib test/reference/deterministic/fakeclock.c

if [ $# -gt 0 ]; then
    scripts=("$@")
else
    scripts=()
    for f in test/reference/R/*.R; do
        s=$(basename "$f" .R)
        [ "$s" = golden_io ] || scripts+=("$s")
    done
fi

run_one() {
    local s=$1 t0 rc
    t0=$(date +%s)
    rc=0
    Rscript "test/reference/R/$s.R" > "$INLA_GOLDEN_DIR/logs/$s.log" 2>&1 || rc=$?
    echo "$s $rc $(( $(date +%s) - t0 ))" >> "$INLA_GOLDEN_DIR/status.txt"
}
export -f run_one
printf '%s\n' "${scripts[@]}" | xargs -P "${PARALLEL:-2}" -I{} bash -c 'run_one "$@"' _ {}
awk '$2 != 0 {print "FAILED:", $1, "(exit", $2 ")"}' "$out/status.txt"
