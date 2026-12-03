# Shared by the scripts of this directory: the repository, the suite's test
# files, where the coverage map lives, and a runner for the suite. Docs:
# docs/src/design.md.

using Pkg
# JSON, from this directory's environment (test/impact/Project.toml).
Pkg.activate(@__DIR__; io = devnull)
isfile(joinpath(@__DIR__, "Manifest.toml")) || Pkg.instantiate(; io = devnull)
using JSON

const REPO = dirname(dirname(@__DIR__))

git(args...) = readchomp(Cmd(`git $args`; dir = REPO))
git_lines(args...) = filter!(!isempty, split(git(args...), '\n'))

# The suite's test files, in order (as test/impact/include_test.jl reads them).
suite_files() = [m[1] for m in eachmatch(r"include_test\(\"([^\"]+)\"\)", read(joinpath(REPO, "test", "runtests.jl"), String))]

# The coverage map, shared by the main checkout and its worktrees:
# INLA_TEST_IMPACT_MAP, by default test-impact/map.json in the developers'
# directory beside the main checkout (out of git).
function default_map()
    main_checkout = dirname(rstrip(normpath(joinpath(REPO, git("rev-parse", "--git-common-dir"))), '/'))
    return get(ENV, "INLA_TEST_IMPACT_MAP", joinpath(dirname(main_checkout), "lab", "test-impact", "map.json"))
end

# The value of `--name value` among the script's arguments, or `default`.
function option(name, default)
    i = findfirst(==(name), ARGS)
    return i === nothing ? default : ARGS[i + 1]
end
flag(name) = name in ARGS

# Julia keeps this many precompiled versions of a package (10 by default),
# which the checkouts sharing the depot would otherwise evict from each other.
const PRECOMPILE_FILES = "JULIA_MAX_NUM_PRECOMPILE_FILES" => get(ENV, "JULIA_MAX_NUM_PRECOMPILE_FILES", "100")

"""
    run_suite(config; repo = REPO, files = nothing, coverage = nothing, timings = nothing, log = nothing, env = (), wait = true)

Runs the test suite of the checkout `repo` with `Pkg.test` in a new process,
with INLACompatGPL (`config = "gpl"`) or without it (`"standalone"`,
INLA_TEST_GPL=false): only
the test `files` if given (INLA_TEST_FILES), each file's line coverage
written to the directory `coverage` (INLA_TEST_COVERAGE, under
--code-coverage) and its timings to `timings` (INLA_TEST_TIMINGS), the output
to `log`; with `JULIA_MAX_NUM_PRECOMPILE_FILES` 100 unless set.
"""
function run_suite(config; repo = REPO, files = nothing, coverage = nothing, timings = nothing, log = nothing, env = (), wait = true)
    vars = ["INLA_TEST_GPL" => (config == "standalone" ? "false" : "true"), PRECOMPILE_FILES, env...]
    files === nothing || push!(vars, "INLA_TEST_FILES" => join(files, " "))
    timings === nothing || push!(vars, "INLA_TEST_TIMINGS" => timings)
    test = "Pkg.test()"
    if coverage !== nothing
        mkpath(coverage)
        push!(vars, "INLA_TEST_COVERAGE" => coverage)
        # Coverage of the repository's files (Pkg's `coverage = true`); what is
        # left at exit goes to an LCOV file there, not to .cov files in src/.
        test = "Pkg.test(; coverage = true, julia_args = [$(repr("--code-coverage=" * joinpath(coverage, "exit-%p.info")))])"
    end
    cmd = ignorestatus(addenv(`$(Base.julia_cmd()) --project=$repo -e "using Pkg; $test"`, vars...))
    log === nothing || (rm(log; force = true); cmd = pipeline(cmd; stdout = log, stderr = log, append = true))
    return run(cmd; wait)
end
