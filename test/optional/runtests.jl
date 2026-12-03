# The opt-in test groups: the package's extensions for Makie and Rasters.jl,
# which with their own extensions take tens of minutes to precompile, so the
# default suite (test/runtests.jl) leaves them out. Each group runs in an
# environment of its own, made in test/optional/env-<group> (ignored by git):
# the package (developed from this checkout), its dependencies, its test
# target's packages (without INLACompatGPL if INLA_TEST_GPL=false, the
# standalone run) and the group's package, with the package's compat bounds.
#
#   julia test/optional/runtests.jl plots          # Makie (INLAMakieExt)
#   julia test/optional/runtests.jl rasters        # Rasters.jl (INLARastersExt)
#   julia test/optional/runtests.jl plots rasters  # both, one after the other
#
# The default suite runs them too, after its own tests, with INLA_TEST_PLOTS=true
# or INLA_TEST_RASTERS=true (test/optional/test_unloaded.jl). Docs:
# docs/src/design.md.
module OptionalGroups

using TOML

const ROOT = dirname(dirname(@__DIR__))
const GROUPS = Dict("plots" => (packages = ["Makie"], files = ["test_makie.jl", "test_extension_names.jl"]),
                    "rasters" => (packages = ["Rasters"], files = ["test_rasters.jl", "test_extension_names.jl"]))
const TEST_GPL = get(ENV, "INLA_TEST_GPL", "true") != "false"
# Pkg.test's flags, for the tests and their precompilation.
const FLAGS = `--check-bounds=yes --warn-overwrite=yes --depwarn=yes --startup-file=no --color=yes`

# A Julia command without the environment of a calling Pkg.test (its
# sandbox's load path and project).
clean(cmd::Cmd) = addenv(cmd, "JULIA_LOAD_PATH" => nothing, "JULIA_PROJECT" => nothing)

function group_environment(group::AbstractString)
    env = joinpath(@__DIR__, "env-$group")
    project = TOML.parsefile(joinpath(ROOT, "Project.toml"))
    test = filter(n -> TEST_GPL || n != "INLACompatGPL", project["targets"]["test"])
    deps = merge(Dict(project["deps"]), Dict(n => project["extras"][n] for n in test),
                 Dict(n => project["weakdeps"][n] for n in GROUPS[group].packages))
    compat = Dict(n => bound for (n, bound) in project["compat"] if haskey(deps, n))
    sources = Dict(n => Dict("path" => normpath(ROOT, s["path"])) for (n, s) in get(project, "sources", Dict())
                   if haskey(deps, n))
    mkpath(env)
    open(joinpath(env, "Project.toml"), "w") do io
        TOML.print(io, Dict("deps" => deps, "compat" => compat, "sources" => sources); sorted = true)
    end
    # Precompiled once, with the flags of the tests, as Pkg.test precompiles.
    setup = "using Pkg; Pkg.develop(PackageSpec(path = $(repr(ROOT)))); Pkg.instantiate(); " *
            "Pkg.precompile(; warn_loaded = false)"
    run(addenv(clean(`$(Base.julia_cmd()) $FLAGS --project=$env -e $setup`), "JULIA_PKG_PRECOMPILE_AUTO" => "0"))
    return env
end

# Runs a group's tests in its environment; whether they passed.
function run_group(group::AbstractString)
    haskey(GROUPS, group) ||
        error("no opt-in test group `$group`; the groups are $(join(sort(collect(keys(GROUPS))), ", "))")
    env = group_environment(group)
    files = GROUPS[group].files
    cmd = `$(Base.julia_cmd()) $FLAGS --project=$env $(joinpath(@__DIR__, "group.jl")) $group $files`
    return success(run(ignorestatus(clean(cmd))))
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) &&
        error("name the opt-in test groups to run: $(join(sort(collect(keys(OptionalGroups.GROUPS))), ", "))")
    all(OptionalGroups.run_group, ARGS) || exit(1)
end
