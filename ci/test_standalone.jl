# The core's test suite without INLACompatGPL (INLACompatGPL.jl/notes/DESIGN.md, "Tests", run 2),
# in an environment that does not contain the companion at all, so that it
# needs neither the companion nor its JLL's artifacts (CI before the JLL is
# published): the package, its dependencies and its test target's but
# INLACompatGPL and INLACompatGPL_jll, the tests run as Pkg.test runs them
# (INLA_TEST_GPL=false). The environment is made afresh in <dir> (default
# ci/env-standalone, ignored by git).
#
#   julia ci/test_standalone.jl [<dir>]      # set up and run the suite
#   julia ci/test_standalone.jl setup <dir>  # only set up the environment in <dir>
using Pkg, TOML

const ROOT = dirname(@__DIR__)
const COMPANION = ("INLACompatGPL", "INLACompatGPL_jll")

function standalone_environment(env::AbstractString)
    project = TOML.parsefile(joinpath(ROOT, "Project.toml"))
    extras = project["extras"]
    mkpath(env)
    rm(joinpath(env, "Manifest.toml"); force = true)
    # The tests use the package's own dependencies directly, as Pkg.test allows,
    # with the package's compat bounds (e.g. PROJ_jll's pin), as Pkg.test sets.
    deps = merge(Dict(project["deps"]),
                 Dict(name => extras[name] for name in project["targets"]["test"] if !(name in COMPANION)))
    compat = Dict(name => bound for (name, bound) in get(project, "compat", Dict()) if haskey(deps, name))
    open(joinpath(env, "Project.toml"), "w") do io
        TOML.print(io, Dict("deps" => deps, "compat" => compat); sorted = true)
    end
    Pkg.activate(env)
    Pkg.develop(PackageSpec(path = ROOT))
    Pkg.instantiate()
    manifest = TOML.parsefile(joinpath(env, "Manifest.toml"))
    for name in COMPANION
        haskey(manifest["deps"], name) && error("the environment contains $name")
    end
    return env
end

if length(ARGS) >= 2 && ARGS[1] == "setup"
    standalone_environment(ARGS[2])
else
    env = standalone_environment(isempty(ARGS) ? joinpath(@__DIR__, "env-standalone") : ARGS[1])
    flags = `--check-bounds=yes --warn-overwrite=yes --depwarn=yes --startup-file=no --color=yes`
    cmd = `$(Base.julia_cmd()) $flags --project=$env $(joinpath(ROOT, "test", "runtests.jl"))`
    run(addenv(cmd, "INLA_TEST_GPL" => "false"))
end
