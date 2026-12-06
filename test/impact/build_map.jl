# Builds the coverage map that test/impact/affected.jl selects test files
# with: for each test file of the suite, the files it executes (src/, ext/,
# gpl/INLACompatGPL/src/ and the suite's helpers in test/) with the number of
# their lines it executes, with INLACompatGPL or without it, and the GPL hooks
# it and each of its top-level testsets reach without it (for the standalone
# run's scope, INLA_TEST_STANDALONE_SCOPE=hooks). Runs the suite in both
# configurations, in parallel (or one after the other), under julia --code-coverage;
# test/impact/include_test.jl clears the coverage before each test file and
# writes it after (INLA_TEST_COVERAGE), and records the hooks
# (INLA_TEST_TIMINGS).
#
#   julia test/impact/build_map.jl [--out map.json] [--files "spde frontend/test_stack.jl"] [--sequential]
#
# The map is JSON, out of git: by default INLA_TEST_IMPACT_MAP, or
# test-impact/map.json in a directory beside the main checkout (common.jl), with the runs' logs, timings and
# coverage beside it. It records the commit it was built from and what
# building it cost. --files maps only these test files (INLA_TEST_FILES), for
# a quick look. --sequential runs the two configurations one after the other,
# on a machine whose load allows one run at a time. Docs: docs/src/design.md.

include("common.jl")
using Dates

const CONFIGS = ("gpl", "standalone")

# The lines executed in each file of the repository, from an LCOV file.
function read_lcov(path)
    hits = Dict{String, Set{Int}}()
    lines = Set{Int}()
    for l in eachline(path)
        if startswith(l, "SF:")
            lines = get!(Set{Int}, hits, relpath(l[4:end], REPO))
        elseif startswith(l, "DA:")
            line, count = parse.(Int, split(l[4:end], ',')[1:2])
            count > 0 && push!(lines, line)
        end
    end
    return filter!(((file, lines),) -> !isempty(lines) && !startswith(file, ".."), hits)
end

function build_map(out; entries = String[], sequential = false)
    dir = dirname(out)
    commit, main = git("rev-parse", "HEAD"), git("merge-base", "main", "HEAD")
    dirty = !isempty(git_lines("status", "--porcelain", "--untracked-files=no"))
    dirty && @warn "Uncommitted changes: the map describes the working tree, not $(commit[1:7]) alone"
    files = [f for f in suite_files() if isempty(entries) || any(e -> f == e || startswith(f, e * "/"), entries)]
    runs = [(; config, coverage = joinpath(dir, "coverage", config), timings = joinpath(dir, "timings_$config.json"),
             log = joinpath(dir, "$config.log")) for config in CONFIGS]
    for r in runs
        rm(r.coverage; recursive = true, force = true)
        rm(r.timings; force = true)
    end
    @info "Running the suite in both configurations with coverage, " *
          (sequential ? "one after the other" : "in parallel") * "; logs in $dir"
    started, load = time(), Sys.loadavg()[1]
    selection = isempty(entries) ? nothing : entries
    # A run, and its outcome and minutes once it has finished.
    function run_config(r)
        start = time()
        p = run_suite(r.config; files = selection, r.coverage, r.timings, r.log, wait = false)
        wait(p)
        return (passed = success(p), minutes = round((time() - start) / 60; digits = 1))
    end
    results = if sequential
        Dict(r.config => run_config(r) for r in runs)
    else
        tasks = [r.config => (@async run_config(r)) for r in runs]
        Dict(config => fetch(t) for (config, t) in tasks)
    end
    for r in runs
        results[r.config].passed || @warn "The $(r.config) run failed (log: $(r.log)); the map keeps what it recorded"
        # What the processes left at exit (Pkg.test's own included) is no test file's.
        foreach(f -> startswith(f, "exit-") && rm(joinpath(r.coverage, f)), readdir(r.coverage))
    end

    timings = Dict(r.config => (isfile(r.timings) ? JSON.parsefile(r.timings) : Dict()) for r in runs)
    timing(config, file, key) = get(get(timings[config], file, Dict()), key, nothing)
    tests = JSON.Object{String, Any}()
    for file in files
        hits = Dict{String, Set{Int}}()
        for r in runs
            lcov = joinpath(r.coverage, replace(file, "/" => "__") * ".info")
            isfile(lcov) ? mergewith!(union!, hits, read_lcov(lcov)) : @warn "No coverage of $file in the $(r.config) run"
        end
        gpl_seconds = Dict(t["key"] => t["seconds"] for t in something(timing("gpl", file, "testsets"), []))
        testsets = [(; line = t["line"], title = t["title"], key = t["key"], mit_fallbacks = t["mit_fallbacks"],
                     seconds_with_coverage = (gpl = get(gpl_seconds, t["key"], nothing), standalone = t["seconds"]))
                    for t in something(timing("standalone", file, "testsets"), [])]
        tests[file] = (seconds_with_coverage = Dict(c => timing(c, file, "seconds") for c in CONFIGS),
                       mit_fallbacks = timing("standalone", file, "mit_fallbacks"), testsets,
                       sources = JSON.Object(sort!([f => length(l) for (f, l) in hits])))
    end
    impact = (; commit, main, dirty, built = Dates.format(now(), "yyyy-mm-ddTHH:MM"), julia = string(VERSION),
              build_minutes = round((time() - started) / 60; digits = 1), sequential,
              runs = Dict(c => (; results[c]..., log = basename(r.log)) for (c, r) in zip(CONFIGS, runs)),
              load_average = [round(load; digits = 1), round(Sys.loadavg()[1]; digits = 1)],
              source_files = sort!(filter(endswith(".jl"), git_lines("ls-files", "src", "ext", "gpl/INLACompatGPL/src"))),
              test_files = tests)
    mkpath(dir)
    JSON.json(out, impact; pretty = true)
    return impact
end

out = option("--out", default_map())
impact = build_map(out; entries = split(option("--files", "")), sequential = flag("--sequential"))
println("Map of $(length(impact.test_files)) test files from $(impact.commit[1:7]) (main $(impact.main[1:7])) ",
        "in $(impact.build_minutes) min: $out")
for (config, r) in impact.runs
    println("  $config run: $(r.minutes) min", r.passed ? "" : ", failed (see $(r.log))")
end
reaching = count(t -> something(t.mit_fallbacks, 1) > 0, values(impact.test_files))
testsets = reduce(vcat, [t.testsets for t in values(impact.test_files)]; init = [])
println("$reaching of $(length(impact.test_files)) test files, and $(count(t -> t.mit_fallbacks > 0, testsets)) of their ",
        "$(length(testsets)) top-level testsets, reach GPL hooks without the companion.")
