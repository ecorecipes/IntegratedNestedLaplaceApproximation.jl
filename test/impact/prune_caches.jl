# Deletes the precompiled caches of the package, its extensions and the
# companion (INLACompatGPL and its JLL) that no checkout will load again.
# Julia keeps up to JULIA_MAX_NUM_PRECOMPILE_FILES caches of a package, and
# opens and parses all of them whenever it loads the package; but Pkg.test's
# temporary project gives each recompiled cache a new file, so the old caches
# of every checkout stay. This keeps the newest cache of each checkout, flags
# and preferences (by its header: the directory of its first source file, its
# cache flags and preferences hash), and deletes the others with their package
# images (.dylib and .dylib.dSYM). Caches it cannot read stay. A process that
# has a deleted file open keeps reading it until it closes it.
#
#   julia test/impact/prune_caches.jl [--dry-run]
#
# Run it after rebuilding the coverage map. Docs: docs/src/design.md.

include("common.jl")
using TOML

project = TOML.parsefile(joinpath(REPO, "Project.toml"))
packages = [project["name"]; sort!(collect(keys(get(project, "extensions", Dict())))); "INLACompatGPL"; "INLACompatGPL_jll"]
compiled = joinpath(DEPOT_PATH[1], "compiled", "v$(VERSION.major).$(VERSION.minor)")
dry = flag("--dry-run")

# What makes caches interchangeable: their checkout, flags and preferences.
function cache_key(path)
    io = open(path)
    try
        Base.isvalid_cache_header(io) == 0 && return nothing
        _, (includes, _, _), _, _, _, prefs_hash, _, flags = Base.parse_cache_header(io, path)
        return isempty(includes) ? nothing : (dirname(String(first(includes).filename)), flags, prefs_hash)
    catch
        return nothing
    finally
        close(io)
    end
end

for name in packages
    dir = joinpath(compiled, name)
    isdir(dir) || continue
    caches = filter(endswith(".ji"), readdir(dir; join = true))
    groups = Dict{Any, Vector{String}}()
    for path in caches
        key = cache_key(path)
        key === nothing || push!(get!(groups, key, String[]), path)
    end
    deleted, bytes = 0, 0
    for paths in values(groups)
        sort!(paths; by = p -> (mtime(p), p), rev = true)
        for path in paths[2:end]                     # never the newest of a group
            image = chopsuffix(path, ".ji") * "." * Base.BinaryPlatforms.platform_dlext()
            bytes += sum(filesize, filter(isfile, [path, image]); init = 0)
            deleted += 1
            dry && continue
            rm(path)
            rm(image; force = true)
            rm(image * ".dSYM"; force = true, recursive = true)
        end
    end
    println(rpad(name, 40), "$(length(caches)) caches, $(length(groups)) checkouts and flags: ",
            dry ? "would delete" : "deleted", " $deleted ($(round(bytes / 2^30; digits = 2)) GB)")
end
