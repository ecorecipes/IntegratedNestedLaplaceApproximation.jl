#!/usr/bin/env bash
# Runs the benchmark: for each model, R-INLA under settings a and b, then
# IntegratedNestedLaplaceApproximation.jl with its default numerics and with
# INLACompat(), each on 1 thread and on all of them (`-t auto`), every run in
# a fresh process, one at a time. Results go to benchmark/results/
# (timings.csv, fits.csv, machine.txt; each run's output to logs/).
#
#   benchmark/run_all.sh [model ...]
#
# R-INLA comes from R's library path (R_LIBS), its program from INLA_CALL if
# that is set; julia and Rscript from PATH. Before the first run:
#   julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'
#   julia --project=benchmark benchmark/generate_data.jl
#   Rscript benchmark/meshes.R
set -u
cd "$(dirname "$0")/.."
models=${*:-seeds epil scotland germany germany_rw2 rw2 ar1 spdetoy parana spacetime kidney_weibull kidney_cox glm_1e4 glm_1e5 lgcp}
results=${BENCHMARK_RESULTS:-benchmark/results}
mkdir -p "$results/logs"
reps=${BENCHMARK_REPS:-5}

loadavg() {
    if [ -r /proc/loadavg ]; then cut -d' ' -f1-3 /proc/loadavg; else sysctl -n vm.loadavg | tr -d '{}' | xargs; fi
}

machine_info() {
    echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    if [ "$(uname)" = Darwin ]; then
        echo "cpu: $(sysctl -n machdep.cpu.brand_string), $(sysctl -n hw.ncpu) cores" \
             "($(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null) performance," \
             "$(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null) efficiency)"
        echo "memory: $(( $(sysctl -n hw.memsize) / 1073741824 )) GB"
        echo "os: macOS $(sw_vers -productVersion) ($(uname -m))"
    else
        echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs), $(nproc) cores"
        echo "memory: $(awk '/MemTotal/ {printf "%.0f GB", $2 / 1048576}' /proc/meminfo)"
        echo "os: $(uname -sr) ($(uname -m))"
    fi
    echo "julia: $(julia --version | cut -d' ' -f3)"
    echo "R: $(Rscript --version 2>&1 | grep -o 'version [0-9.]*' | cut -d' ' -f2)"
    Rscript --vanilla -e 'suppressPackageStartupMessages(library(INLA))
        if (nzchar(Sys.getenv("INLA_CALL"))) inla.setOption(inla.call = Sys.getenv("INLA_CALL"))
        program <- inla.getOption("inla.call")
        info <- file.path(dirname(dirname(program)), "BUILDINFO")
        flags <- if (file.exists(info)) grep("INLA_TAG", readLines(info), value = TRUE)[1] else ""
        tag <- regmatches(flags, regexpr("[0-9]+[.][0-9]+[.][0-9]+[+][0-9a-f]+", flags))
        cat("R-INLA:", as.character(packageVersion("INLA")), "(program", tag, ")\n")
        cat("fmesher:", as.character(packageVersion("fmesher")), "\n")
        cat("inlabru:", as.character(packageVersion("inlabru")), "\n")
        cat("R-INLA default num.threads:", inla.getOption("num.threads"), "\n")'
    echo "package: IntegratedNestedLaplaceApproximation $(grep '^version' Project.toml | cut -d'"' -f2)" \
         "($(git rev-parse --short HEAD 2>/dev/null)), INLACompatGPL" \
         "$(julia --project=benchmark -e 'using Pkg; print(Pkg.dependencies()[Base.UUID("975ef66f-575c-4a15-9f75-b4dedba243b7")].version)')"
    echo "julia threads (-t auto): $(julia -t auto -e 'print(Threads.nthreads())')"
}

# With BENCHMARK_MAX_LOAD set, each run waits (up to BENCHMARK_MAX_WAIT
# seconds, default 900) for the 1-minute load average to fall below it.
wait_for_load() {
    [ -n "${BENCHMARK_MAX_LOAD:-}" ] || return 0
    local waited=0
    while awk -v l="$(loadavg | cut -d' ' -f1)" -v m="$BENCHMARK_MAX_LOAD" 'BEGIN {exit !(l >= m)}' &&
          [ "$waited" -lt "${BENCHMARK_MAX_WAIT:-900}" ]; do
        sleep 30
        waited=$((waited + 30))
    done
}

run() {
    local log=$1; shift
    wait_for_load
    echo "[$(date +%H:%M:%S)] load $(loadavg): $*" | tee -a "$results/logs/run_all.log"
    "$@" > "$results/logs/$log.log" 2>&1
    tail -n 1 "$results/logs/$log.log" | tee -a "$results/logs/run_all.log"
}

[ -f "$results/machine.txt" ] || machine_info > "$results/machine.txt"
for m in $models; do
    run "r_a_$m" Rscript --vanilla benchmark/run_r.R a "$m" "$reps"
    run "r_b_$m" Rscript --vanilla benchmark/run_r.R b "$m" "$reps"
    for t in 1 auto; do
        for numerics in default compat; do
            run "julia_${numerics}_t${t}_$m" \
                julia --startup-file=no --project=benchmark -t "$t" benchmark/run_julia.jl "$numerics" "$m" "$reps"
        done
    done
done
