# The merge gate: in a checkout, the full suite with INLACompatGPL, then the
# full standalone run (INLA_TEST_GPL=false, every testset), then the docs
# build, one after the other; their logs and the runs' per-file timings in a
# directory; then a summary: each run's counts, the docs build's exit status,
# and the logs' warnings with their source lines (but Pkg's about stale
# precompile pidfiles; the standalone run's INLACompat warning marked as
# expected). Exits with 1 if a run fails or errs, or the docs build fails.
#
#   JULIA_MAX_NUM_PRECOMPILE_FILES=100 julia test/impact/gate.jl --logs DIR [--checkout PATH] [--files "a.jl b.jl"]
#
#   --logs DIR        gpl.log, standalone.log, docs.log, timings_gpl.json and
#                     timings_standalone.json
#   --checkout PATH   the checkout to test (default: this one)
#   --files "..."     only these test files (INLA_TEST_FILES), to check the gate itself
#
# Docs: docs/src/design.md.

include("common.jl")

checkout = abspath(option("--checkout", REPO))
logs = option("--logs", nothing)
logs === nothing && error("usage: julia test/impact/gate.jl --logs DIR [--checkout PATH] [--files \"a.jl b.jl\"]")
logs = mkpath(abspath(logs))
files = option("--files", nothing)
# A gate runs the whole suite, whatever the environment selects.
for v in ("INLA_TEST_FILES", "INLA_TEST_SKIP_SLOW", "INLA_TEST_STANDALONE_SCOPE")
    haskey(ENV, v) && (@warn "The gate ignores $v=$(ENV[v])"; delete!(ENV, v))
end

# The counts of the suite's outer testset, from the "Test Summary:" table of a log.
function counts(log)
    lines = readlines(log)
    i = findlast(startswith("Test Summary:"), lines)
    (i === nothing || i == length(lines)) && return nothing
    row = Dict(zip(split(split(lines[i], '|')[2]), split(split(lines[i + 1], '|')[2])))
    column(name) = parse(Int, get(row, name, "0"))
    return (pass = column("Pass"), fail = column("Fail"), error = column("Error"), broken = column("Broken"),
            total = column("Total"), time = get(row, "Time", "?"))
end

# The warnings of a log with their source lines, but those about stale precompile pidfiles.
function warnings(log)
    lines = [replace(l, r"\e\[[0-9;]*m" => "") for l in readlines(log)]
    found = String[]
    for (i, line) in enumerate(lines)
        if startswith(line, "┌ Warning:")
            last = something(findnext(startswith("└"), lines, i), i)
            source = strip(chopprefix(lines[last], "└ @"))
            occursin("pidfile", line) || push!(found, "$(chopprefix(line, "┌ ")) ($source)")
        elseif startswith(line, "[ Warning:") || startswith(line, "WARNING:")
            push!(found, chopprefix(line, "[ "))
        end
    end
    return found
end

# The standalone run's expected warning: INLACompat's, once, at its first MIT
# fallback. With the companion it is flagged like any other.
expected(log, warning) = log == "standalone.log" && occursin("INLACompat without INLACompatGPL", warning)

# The logs' warnings, the expected ones marked so.
function report_warnings(logs)
    for log in ("gpl.log", "standalone.log", "docs.log")
        found = warnings(joinpath(logs, log))
        println("Warnings in $log: ", isempty(found) ? "none" : "")
        for w in unique(found)
            n = count(==(w), found)
            println("  ", expected(log, w) ? "expected: " : "", n > 1 ? "$n× " : "", w)
        end
    end
end

# What failed: the locations of failed and errored tests, or the run's error.
function problems(log)
    lines = readlines(log)
    found = unique(filter(l -> startswith(l, "Test Failed at") || startswith(l, "Error During Test at"), lines))
    isempty(found) && (found = filter(startswith("ERROR:"), lines)[1:min(1, end)])
    return found
end

minutes(start) = round((time() - start) / 60; digits = 1)
const RUN_NAMES = Dict("gpl" => "with INLACompatGPL", "standalone" => "standalone")
runs = map(("gpl", "standalone")) do config
    log, start = joinpath(logs, "$config.log"), time()
    @info "Gate: the $config run, log $log"
    p = run_suite(config; repo = checkout, files = files === nothing ? nothing : split(files), log,
                  timings = joinpath(logs, "timings_$config.json"))
    return (; config, passed = success(p), minutes = minutes(start), counts = counts(log))
end
docs_log, start = joinpath(logs, "docs.log"), time()
@info "Gate: the docs build, log $docs_log"
rm(docs_log; force = true)
docs = run(pipeline(ignorestatus(addenv(Cmd(`$(Base.julia_cmd()) --project=docs docs/make.jl`; dir = checkout), PRECOMPILE_FILES));
                    stdout = docs_log, stderr = docs_log, append = true))
docs_minutes = minutes(start)

commit = readchomp(`git -C $checkout rev-parse --short HEAD`)
dirty = isempty(readchomp(`git -C $checkout status --porcelain --untracked-files=no`)) ? "" : ", with uncommitted changes"
println("\nGate of $checkout at $commit$dirty", files === nothing ? "" : ", test files $files only", "; logs in $logs")
failed = String[]
for r in runs
    c = r.counts
    print("  ", rpad(RUN_NAMES[r.config] * ":", 21))
    println(c === nothing ? "no test summary" : "$(c.pass) passed, $(c.fail) failed, $(c.error) errored, $(c.broken) broken, " *
            "of $(c.total), in $(c.time)", " ($(r.minutes) min with Pkg)")
    r.passed && c !== nothing && c.fail == 0 && c.error == 0 && continue
    push!(failed, RUN_NAMES[r.config])
    found = problems(joinpath(logs, "$(r.config).log"))
    foreach(l -> println("    ", l), found[1:min(10, end)])
    length(found) > 10 && println("    ... and $(length(found) - 10) more")
end
println("  ", rpad("docs:", 21), "exit $(docs.exitcode) ($docs_minutes min)")
success(docs) || push!(failed, "docs")
report_warnings(logs)
if isempty(failed)
    printstyled("GATE PASSED\n"; color = :green, bold = true)
else
    printstyled(stderr, "GATE FAILED: $(join(failed, ", "))\n"; color = :red, bold = true)
    exit(1)
end
