# Checks that the repository cites only public sources. The project's private
# notes (their pages, decision records and draft bug reports) and the paths of
# its developers' machines must not be referred to: code and docs cite
# upstream code, papers and the package's own docs instead. The design notes,
# docs/src/design.md, record the decisions, and docs/src/upstream_fixes.md
# lists R-INLA's, fmesher's and inlabru's bugs by number, with the public
# forks' branches (fix/NNN-...) that fix them.
#
#   julia dev/check_public_refs.jl           the tracked files; exits with 1 if any reference is left
#   julia dev/check_public_refs.jl PATH...   the tracked files under the given paths
#
# Plain Julia (no packages), run from the repository's root. The release
# build can include this file and call `PublicRefs.private_references(dir)`
# on each repository it makes, so that both use the same patterns. The kinds
# of reference found:
#   notes     paths of the notes' pages (such as /models/latent/spde.md), and
#             the notes named as a wiki;
#   decision  decision records by number (ADR and a number);
#   drafts    draft bug reports by number, or their directory;
#   private   paths into the private directory beside the checkouts (lab and
#             a slash);
#   machine   absolute paths on a developer's machine (under /Users).
module PublicRefs

const PATTERNS = [
    "notes" => r"(?<![A-Za-z0-9_.~/-])/(?:inla|inlabru|julia|models|project|reference|rinla)/[A-Za-z0-9_./#-]*\.md",
    "notes" => r"(?i)(?<!wikipedia\.org/)\bwiki\b|\bOKF\b",
    "decision" => r"\bADR[- ]?\d+",
    # a draft and its number, also when a comment wraps between them
    "drafts" => r"(?i)upstream-reports|\bdrafts?\b[\s#*/-]*(?:(?:r-inla|inlabru|fmesher|metis)[\s/]*)?\d{3}\b",
    "private" => r"(?<![A-Za-z0-9_])lab/",
    "machine" => r"/Users/[A-Za-z0-9._-]+",
]

# Paths (relative to the root; a trailing slash for a directory) that are not
# checked: this file, which names the patterns; and the development
# repository's own files that are never published, as the release leaves them
# out: its release tools, and the local JLL package, whose Artifacts.toml
# points at local builds (the published JLL's is generated with the release's
# URLs, by INLACompatGPL.jl/jll/make_jll_repo.jl).
const EXCLUDED = ["dev/check_public_refs.jl", "dev/release/", "dev/split_gpl.sh", "INLACompatGPL_jll.jl/"]

excluded(rel) = any(e -> endswith(e, "/") ? startswith(rel, e) : rel == e, EXCLUDED)

istext(bytes) = !any(iszero, bytes)

"""
    references(text)

The references to private material in `text`, as `(line, kind, match)`
tuples, in the order of `PATTERNS`.
"""
function references(text::AbstractString)
    found = Tuple{Int, String, String}[]
    for (kind, pattern) in PATTERNS, m in eachmatch(pattern, text)
        line = count(==('\n'), SubString(text, 1, prevind(text, m.offset))) + 1
        push!(found, (line, kind, replace(m.match, r"\s+" => " ")))
    end
    return sort!(found; by = first)
end

function file_references(path)
    bytes = read(path)
    istext(bytes) || return Tuple{Int, String, String}[]
    return references(String(bytes))
end

"""
    private_references(root) -> Vector{String}

Every reference to private material in the text files under the directory
`root` (not only those git tracks), as lines `path:line: kind: match`.
"""
function private_references(root::AbstractString)
    found = String[]
    for (dir, dirs, names) in walkdir(root)
        filter!(!=(".git"), dirs)
        for name in names
            rel = replace(relpath(joinpath(dir, name), root), '\\' => '/')
            excluded(rel) && continue
            for (line, kind, match) in file_references(joinpath(dir, name))
                push!(found, "$rel:$line: $kind: $match")
            end
        end
    end
    return sort!(found)
end

tracked(paths) = readlines(`git ls-files -- $paths`)

function main(args)
    files = filter(p -> !excluded(p) && isfile(p), tracked(isempty(args) ? ["."] : args))
    counts = Dict{String, Int}()
    for path in files, (line, kind, match) in file_references(path)
        println("$path:$line: $kind: $match")
        counts[kind] = get(counts, kind, 0) + 1
    end
    if isempty(counts)
        println("check_public_refs: no reference to private material in $(length(files)) files")
        return 0
    end
    println("check_public_refs: ", join(("$n $kind" for (kind, n) in sort!(collect(counts))), ", "),
            " in $(length(files)) files")
    return 1
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(PublicRefs.main(ARGS))
end
