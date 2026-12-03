# The suite's test files go through `include_test` (test/runtests.jl), which
# runs a file if it is selected, inside runtests.jl's testsets, and can record
# its wall time and line coverage. With no selection every file runs, as
# `include` would.
#
#   INLA_TEST_FILES="spde frontend/test_stack.jl"
#       runs only these test files and directories (paths relative to test/,
#       comma- or space-separated);
#   INLA_TEST_SKIP_SLOW=true
#       leaves out the files listed in test/impact/slow.txt;
#   INLA_TEST_STANDALONE_SCOPE=hooks
#       in the standalone run (INLA_TEST_GPL=false), leaves out the top-level
#       testsets that reached no GPL hook in the coverage map's standalone run
#       and so compute there what they compute with the companion (see
#       `standalone_scope`);
#   INLA_TEST_TIMINGS=timings.json
#       writes, after each file, its wall and compile times and the GPL hooks
#       it reached (`mit_fallbacks`: `MIT_FALLBACK_CALLS` and, where the
#       package counts them, `EXACT_HOOK_CALLS`), and those of each of its
#       top-level testsets;
#   INLA_TEST_COVERAGE=dir
#       with julia --code-coverage, writes each file's line coverage to
#       dir/<file, with / as __>.info (LCOV), for test/impact/build_map.jl.
#
# Later files use helpers that earlier ones define, so a file left out still
# runs its top-level code, but for the expressions that run tests
# (`include_definitions`). Docs: docs/src/design.md.

using JSON

const TEST_DIR = dirname(@__DIR__)

# The test files of the suite, in order: the `include_test` calls of runtests.jl.
const SUITE_FILES = [m[1] for m in eachmatch(r"include_test\(\"([^\"]+)\"\)", read(joinpath(TEST_DIR, "runtests.jl"), String))]

# A list of test files, one per line; `#` starts a comment.
read_test_list(path) = filter!(!isempty, [String(strip(first(split(line, '#')))) for line in eachline(path)])

in_entry(file, entry) = file == entry || startswith(file, entry * "/")

function test_file_selection()
    entries = split(get(ENV, "INLA_TEST_FILES", ""), r"[,\s]+"; keepempty = false)
    entries = [String(rstrip(chopprefix(e, "test/"), '/')) for e in entries]
    for e in entries
        any(f -> in_entry(f, e), SUITE_FILES) || error("INLA_TEST_FILES: no test file of the suite is test/$e")
    end
    return entries
end

const TEST_SELECTION = test_file_selection()
const SLOW_TESTS = get(ENV, "INLA_TEST_SKIP_SLOW", "false") == "true" ? read_test_list(joinpath(@__DIR__, "slow.txt")) : String[]

is_selected(file) = (isempty(TEST_SELECTION) || any(e -> in_entry(file, e), TEST_SELECTION)) && !(file in SLOW_TESTS)

if !isempty(TEST_SELECTION) || !isempty(SLOW_TESTS)
    @info "Running $(count(is_selected, SUITE_FILES)) of the suite's $(length(SUITE_FILES)) test files" *
          (isempty(TEST_SELECTION) ? "" : ": INLA_TEST_FILES = $(join(TEST_SELECTION, ", "))") *
          (isempty(SLOW_TESTS) ? "" : ", without the slow ones (test/impact/slow.txt)")
end

# The GPL hooks reached so far, as the package counts them: the MIT methods
# that INLACompat took without the companion, and the hooks that ExactNumerics
# reached (none, if it holds to its design).
function hook_calls()
    package = IntegratedNestedLaplaceApproximation
    return package.MIT_FALLBACK_CALLS[] + (isdefined(package, :EXACT_HOOK_CALLS) ? package.EXACT_HOOK_CALLS[] : 0)
end

# The standalone run's scope (INLA_TEST_STANDALONE_SCOPE=hooks): for each test
# file, the keys of the top-level testsets to leave out, those that reached no
# GPL hook in the standalone run of the coverage map, which compute there what
# they compute with the companion (test/impact/affected.jl --standalone-scope
# reads them). A testset still runs if
#   * its file runs whole: numerics/test_numerical_libraries.jl, which checks
#     the package without the companion, and the test files that the
#     differences between the commit the map was built from and this checkout
#     may affect (changed test files among them), by affected.jl's rules;
#   * the map does not know it (its code changed, or it is new);
#   * it names TEST_GPL, the companion, the hooks' counters, fallbacks or the
#     standalone run's helpers (`standalone_run`, `STANDALONE_SKIP`).
# Every testset runs (the full standalone run) if there is no map, if the map
# is older than the merge base with main, was built from uncommitted changes
# or records no testsets, or if the differences affect every test file.
const ALWAYS_WHOLE = ["numerics/test_numerical_libraries.jl"]
const STANDALONE_NAMES =
    r"TEST_GPL|INLACompatGPL|GPL_LOADED|[Ff]allback|HOOK_CALLS|CompanionRequired|numerical_libraries|standalone_run|standalone_skip|STANDALONE_SKIP"

function standalone_scope()
    (TEST_GPL || get(ENV, "INLA_TEST_STANDALONE_SCOPE", "all") != "hooks") && return nothing
    selector = `$(Base.julia_cmd()) --startup-file=no $(joinpath(@__DIR__, "affected.jl")) --standalone-scope`
    environment = filter(p -> !(p.first in ("JULIA_LOAD_PATH", "JULIA_PROJECT")), ENV)
    scope = try
        JSON.parse(readchomp(setenv(selector, environment; dir = dirname(TEST_DIR))))
    catch err
        @warn "INLA_TEST_STANDALONE_SCOPE=hooks: every testset runs, as test/impact/affected.jl failed" err
        return nothing
    end
    if haskey(scope, "all")
        @info "INLA_TEST_STANDALONE_SCOPE=hooks: every testset runs, as $(scope["all"])"
        return nothing
    end
    leave_out = Dict(file => Set{String}(keys) for (file, keys) in scope["hook_free"] if !(file in ALWAYS_WHOLE))
    whole = scope["whole"]
    @info "INLA_TEST_STANDALONE_SCOPE=hooks: leaving out $(sum(length, values(leave_out); init = 0)) top-level " *
          "testsets, which reached no GPL hook in the standalone run of the coverage map of $(scope["main"][1:7]); " *
          "$(length(whole)) test files that the changes since may affect run whole" *
          (isempty(whole) ? "" : " ($(join(whole[1:min(5, end)], ", "))$(length(whole) > 5 ? ", ..." : ""))")
    return leave_out
end
const LEAVE_OUT = standalone_scope()

left_out(file, ex) = LEAVE_OUT !== nothing && runs_tests(ex) && testset_key(ex) in get(LEAVE_OUT, file, ()) &&
                     !occursin(STANDALONE_NAMES, string(ex))

const TEST_TIMINGS = get(ENV, "INLA_TEST_TIMINGS", "")
const TIMINGS = JSON.Object{String, Any}()
const TEST_COVERAGE = get(ENV, "INLA_TEST_COVERAGE", "")

function include_test(file::AbstractString)
    path = joinpath(TEST_DIR, file)
    is_selected(file) || return include_definitions(file, path)
    hooks, testsets = hook_calls(), []
    isempty(TEST_COVERAGE) || ccall(:jl_clear_coverage_data, Cvoid, ())
    Base.cumulative_compile_timing(true)
    start, compile_start = time_ns(), first(Base.cumulative_compile_time_ns())
    try
        include(path) do ex
            warn_late_load(file, ex)
            return left_out(file, ex) ? nothing : isempty(TEST_TIMINGS) ? ex : recorded(testsets, ex)
        end
    finally
        seconds = (time_ns() - start) / 1e9
        compile = (first(Base.cumulative_compile_time_ns()) - compile_start) / 1e9
        Base.cumulative_compile_timing(false)
        isempty(TEST_COVERAGE) ||
            ccall(:jl_write_coverage_data, Cvoid, (Cstring,), joinpath(TEST_COVERAGE, replace(file, "/" => "__") * ".info"))
        if !isempty(TEST_TIMINGS)
            TIMINGS[file] = (seconds = round(seconds; digits = 2), compile_seconds = round(compile; digits = 2),
                             mit_fallbacks = hook_calls() - hooks, testsets)
            JSON.json(TEST_TIMINGS, TIMINGS; pretty = true)
        end
    end
    return nothing
end

# A top-level expression that runs tests (a testset, mostly), with its time
# and the GPL hooks it reached recorded in `testsets`.
function recorded(testsets, ex)
    runs_tests(ex) || return ex
    line, title, key = something(first_line(ex), 0), something(testset_title(ex), ""), testset_key(ex)
    return Expr(:toplevel, :($start_testset()), ex, :($end_testset($testsets, $line, $title, $key)))
end
const TESTSET_START = Ref((UInt64(0), 0))
start_testset() = (TESTSET_START[] = (time_ns(), hook_calls()); nothing)
function end_testset(testsets, line, title, key)
    start, hooks = TESTSET_START[]
    push!(testsets, (; line, title, key, seconds = round((time_ns() - start) / 1e9; digits = 2), mit_fallbacks = hook_calls() - hooks))
    return nothing
end

# A testset's key: a hash of its code without line numbers, which stays as
# long as its code does.
testset_key(ex) = string(hash(string(strip_lines(ex))); base = 16)
strip_lines(ex) = ex isa LineNumberNode ? nothing : ex isa Expr ? Expr(ex.head, map(strip_lines, ex.args)...) : ex

# The first line of an expression, and the title of its first testset (nothing if none).
function first_line(ex)
    ex isa LineNumberNode && return ex.line
    for a in (ex isa Expr ? ex.args : ())
        line = first_line(a)
        line === nothing || return line
    end
    return nothing
end
function testset_title(ex)
    ex isa Expr || return nothing
    if Meta.isexpr(ex, :macrocall) && endswith(string(ex.args[1]), "@testset")
        i = findfirst(a -> a isa String || Meta.isexpr(a, :string), ex.args)
        i === nothing || return string(ex.args[i])
    end
    for a in ex.args
        title = testset_title(a)
        title === nothing || return title
    end
    return nothing
end

# A test file's top-level code without the expressions that run tests
# (`@testset`, `@test`, ...), but for definitions that contain them.
include_definitions(file, path) = (include(ex -> (warn_late_load(file, ex); runs_tests(ex) ? nothing : ex), path); nothing)

# A package that a test file loads, and nothing loaded before, loads late:
# its methods invalidate the code compiled so far, which took one or two
# minutes in the full suite and over half an hour after some selections
# (CategoricalArrays, 2026-11-30). Such packages load at the top of runtests.jl.
function warn_late_load(file, ex)
    Meta.isexpr(ex, (:using, :import)) || return
    for name in map(package_name, ex.args)
        name isa Symbol && name !== :. && !any(m -> nameof(m) === name, values(Base.loaded_modules)) &&
            @warn "test/$file loads $name late, which invalidates the code compiled so far: load it at the top of test/runtests.jl"
    end
end
package_name(ex) = Meta.isexpr(ex, (:(:), :as)) ? package_name(ex.args[1]) : Meta.isexpr(ex, :.) ? ex.args[1] : nothing

is_test_macro(ex) = Meta.isexpr(ex, :macrocall) && occursin("@test", string(ex.args[1]))
contains_test(ex) = is_test_macro(ex) || (ex isa Expr && any(contains_test, ex.args))
is_definition(ex) = Meta.isexpr(ex, (:function, :macro, :struct, :abstract, :const, :using, :import)) ||
                    (Meta.isexpr(ex, :(=)) && Meta.isexpr(ex.args[1], (:call, :where)))
runs_tests(ex) = !is_definition(ex) && contains_test(ex)
