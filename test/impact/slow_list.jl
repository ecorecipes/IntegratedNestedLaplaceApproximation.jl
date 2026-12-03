# Rewrites test/impact/slow.txt, the test files that INLA_TEST_SKIP_SLOW=true
# leaves out, from the per-file timings of full runs of the suite
# (INLA_TEST_TIMINGS, test/impact/include_test.jl): the files that took
# --seconds (default 60) or more in either run.
#
#   julia test/impact/slow_list.jl timings_gpl.json timings_standalone.json [--seconds 60] [--commit REF]
#
# --commit names the commit the runs tested (default: the merge base with
# main). Docs: docs/src/design.md.

include("common.jl")

# Never left out: its time is compilation that the next files would pay
# instead, and it holds the checks of the package without the companion.
const KEEP = ["numerics/test_numerical_libraries.jl"]

paths = filter(endswith(".json"), ARGS)
threshold = parse(Float64, option("--seconds", "60"))
commit = git("rev-parse", "--short", option("--commit", git("merge-base", "main", "HEAD")))
timings = [JSON.parsefile(p) for p in paths]
seconds(file) = [round(Int, t[file]["seconds"]) for t in timings if haskey(t, file)]
slow = [f for f in suite_files() if !(f in KEEP) && maximum(seconds(f); init = 0) >= threshold]
sort!(slow; by = f -> -maximum(seconds(f)))

open(joinpath(@__DIR__, "slow.txt"), "w") do io
    println(io, "# Test files that INLA_TEST_SKIP_SLOW=true leaves out (test/impact/include_test.jl):")
    println(io, "# $(round(Int, threshold)) s or more in full runs of the suite on main $commit (seconds in")
    println(io, "# each run: $(join(basename.(paths), ", "))). Rewritten by test/impact/slow_list.jl.")
    println(io, "# Not listed: ", join(KEEP, ", "), " (compilation that the next")
    println(io, "# files would pay instead, and the checks of the package without the companion).")
    width = maximum(length, slow; init = 0) + 2
    foreach(f -> println(io, rpad(f, width), "# ", join(seconds(f), ", ")), slow)
end
println("$(length(slow)) slow test files: $(joinpath(@__DIR__, "slow.txt"))")
