# Selects the test files that a change affects, and runs them if asked: the
# files changed since the merge base with main, committed or not, under
# conservative rules, with the coverage map of test/impact/build_map.jl.
#
#   julia test/impact/affected.jl [--base main | --commit REF] [--map map.json] [--run] [--standalone] [--skip-slow]
#
#   --base REF     the changes since the merge base of REF and HEAD: commits,
#                  uncommitted changes and untracked files (default main)
#   --commit REF   the changes of commit REF instead (from its first parent)
#   --map PATH     the coverage map (default INLA_TEST_IMPACT_MAP, or the map
#                  build_map.jl writes beside the main checkout, common.jl)
#   --run          runs the selected test files (Pkg.test with
#                  INLA_TEST_FILES), and the docs build if the changes need it
#   --standalone   ... without INLACompatGPL (INLA_TEST_GPL=false)
#   --skip-slow    ... but for the slow ones (INLA_TEST_SKIP_SLOW=true)
#   --standalone-scope
#                  prints, as JSON, the scope of the standalone run
#                  (INLA_TEST_STANDALONE_SCOPE=hooks, which reads it): the
#                  test files that the differences between the commit the
#                  map was built from and the working tree may affect, by the
#                  rules below, and the top-level testsets of the others that
#                  reached no GPL hook in the map's standalone run
#
# Rules, for each changed file:
#   * Project.toml, the companion's Project.toml and JLL, and the suite's
#     shared helpers (test/golden.jl, rinla_bugs.jl, impact/include_test.jl):
#     every test file (and for Project.toml the docs build);
#   * test/runtests.jl: the test files it adds, if it only adds or removes
#     `include_test` lines; otherwise every test file;
#   * a source file (src/, ext/, gpl/INLACompatGPL/src/): the test files that
#     execute it, by the map; if none does (a new file, or definitions only),
#     the test files that execute its directory, or every test file. If only
#     comments changed, none; if only docstrings, none; if only include lines
#     and exports, the included files' test files and those that name the
#     names exported or no longer exported. Any change to src/ but to comments
#     (docstrings, exports, files added, removed or renamed, which the API
#     pages may collect by name) also needs the docs build;
#   * a table in data/: as a change to the source files that name it;
#   * a test file: itself (unless only comments changed), the test files that
#     include it, those that execute its lines, and the later test files that
#     name what its changed top-level code defines (later test files use
#     earlier files' helpers);
#   * a golden (test/reference/golden/<name>.json): the test files that name
#     it, or every test file if none does;
#   * docs/ and README.md: none, but the docs build;
#   * GitHub's files (.github/): none, but actionlint for the workflows;
#   * the licences (LICENSE, LICENSES/, NOTICE), vignettes, examples, dev/,
#     other Markdown, the rest of test/reference and of this directory, the
#     companion's own tests and build scripts: none;
#   * anything else: every test file.
# Test files that the map does not know (added since it was built) are always
# selected. Coverage cannot see load-time effects (constants, new methods that
# change dispatch, macros, top-level code), so the full suite in both
# configurations remains the gate for merges. Docs: docs/src/design.md.

include("common.jl")

const ALL = [r"^Project\.toml$", r"^gpl/INLACompatGPL/Project\.toml$", r"^gpl/INLACompatGPL_jll/",
             r"^test/(golden|rinla_bugs)\.jl$", r"^test/impact/include_test\.jl$"]
const DOCS = [r"^docs/", r"^README\.md$"]
const GITHUB = r"(^|/)\.github/"
const NONE = [r"^vignettes/", r"^examples/", r"^dev/", r"\.md$", r"^(LICENSE|LICENSES/|NOTICE)", r"^\.gitignore$", GITHUB,
              r"^test/reference/(?!golden/)", r"^test/impact/", r"^gpl/(jll|measure)/", r"^gpl/INLACompatGPL/(test/|LICENSE|NOTICE)"]
is_source(file) = endswith(file, ".jl") && any(d -> startswith(file, d), ("src/", "ext/", "gpl/INLACompatGPL/src/"))

# --- What changed: from revision `old` to revision `new`, or to the working
# tree with its untracked files (`new === nothing`).

changed_files(ch) = ch.new === nothing ?
    sort!(union(git_lines("diff", "--name-only", "--no-renames", ch.old), git_lines("ls-files", "--others", "--exclude-standard"))) :
    git_lines("diff", "--name-only", "--no-renames", ch.old, ch.new)

git_show(rev, file) = read(pipeline(ignorestatus(Cmd(`git show $rev:$file`; dir = REPO)); stderr = devnull), String)
old_text(ch, file) = git_show(ch.old, file)
new_text(ch, file) = ch.new !== nothing ? git_show(ch.new, file) :
                     isfile(joinpath(REPO, file)) ? read(joinpath(REPO, file), String) : ""

# The lines of `file` that the change touches, before and after it, but blank
# and comment lines.
function changed_code_lines(ch, file, old, new)
    before, after = Int[], Int[]
    if isempty(old) || isempty(new)
        before, after = 1:countlines(IOBuffer(old)), 1:countlines(IOBuffer(new))
    else
        revisions = ch.new === nothing ? (ch.old,) : (ch.old, ch.new)
        for l in git_lines("diff", "-U0", "--no-renames", revisions..., "--", file)
            m = match(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", l)
            m === nothing && continue
            a, b, c, d = (x === nothing ? 1 : parse(Int, x) for x in m.captures)
            append!(before, a:a+b-1)
            append!(after, c:c+d-1)
        end
    end
    code(text, lines) = (ls = split(text, '\n'); [i for i in lines if i <= length(ls) && !isempty(strip(ls[i])) && !startswith(strip(ls[i]), "#")])
    return code(old, before), code(new, after)
end

# The top-level statements of Julia code (a module's own, for a module), each
# with its first line; nothing if the code does not parse.
function statements(code, file)
    items = Tuple{Int, Any}[]
    function visit(block)
        line = 0
        for ex in block.args
            Meta.isexpr(ex, :macrocall) && Meta.isexpr(ex.args[end], :module) && (ex = ex.args[end])  # a documented module
            if ex isa LineNumberNode
                line = ex.line
            elseif Meta.isexpr(ex, :module)
                visit(ex.args[3])
            else
                push!(items, (line, ex))
            end
        end
    end
    visit(Meta.parseall(code; filename = file))
    return any(((_, ex),) -> Meta.isexpr(ex, (:error, :incomplete)), items) ? nothing : items
end

# The statements that hold one of `lines` (a statement runs up to the next one).
function touched(items, lines)
    last_line(i) = i < length(items) ? items[i + 1][1] - 1 : typemax(Int)
    return [items[i][2] for i in eachindex(items) if any(l -> items[i][1] <= l <= last_line(i), lines)]
end

# What the change does to `file`: the code lines it touches (not blank or
# comment lines) and the top-level statements that hold them, before and
# after (if both versions parse).
function file_change(ch, file)
    old, new = old_text(ch, file), new_text(ch, file)
    lines_before, lines_after = changed_code_lines(ch, file, old, new)
    items_before, items_after = statements(old, file), statements(new, file)
    parsed = items_before !== nothing && items_after !== nothing
    return (; old, new, lines_before, lines_after, code_changed = !isempty(lines_before) || !isempty(lines_after), parsed,
            before = parsed ? touched(items_before, lines_before) : [], after = parsed ? touched(items_after, lines_after) : [])
end

# The lines of a source file in its docstrings: in triple-quoted strings, which
# the package's sources use for docstrings only.
function docstring_lines(text)
    lines, inside = Set{Int}(), false
    for (i, l) in enumerate(split(text, '\n'))
        quotes = count("\"\"\"", l)
        (inside || quotes > 0) && push!(lines, i)
        isodd(quotes) && (inside = !inside)
    end
    return lines
end
only_docstrings(change) = change.lines_before ⊆ docstring_lines(change.old) && change.lines_after ⊆ docstring_lines(change.new)

is_include(ex) = Meta.isexpr(ex, :call) && ex.args[1] === :include && ex.args[end] isa String
is_export(ex) = Meta.isexpr(ex, (:export, :public))

# The names that a top-level statement defines; a test macro's (`@testset`)
# are its own.
function defined_names(ex)
    Meta.isexpr(ex, :function) && return name_of(ex.args[1])
    Meta.isexpr(ex, :macro) && return "@" .* name_of(ex.args[1])
    Meta.isexpr(ex, :(=)) && return name_of(ex.args[1])
    Meta.isexpr(ex, :struct) && return name_of(ex.args[2])
    Meta.isexpr(ex, :abstract) && return name_of(ex.args[1])
    Meta.isexpr(ex, (:const, :global, :block, :toplevel, :if, :elseif)) && return reduce(vcat, defined_names.(ex.args); init = String[])
    Meta.isexpr(ex, :macrocall) && !occursin("test", string(ex.args[1])) && return defined_names(ex.args[end])
    return String[]
end
name_of(ex) = ex isa Symbol ? [string(ex)] :
              Meta.isexpr(ex, :tuple) ? reduce(vcat, name_of.(ex.args); init = String[]) :
              Meta.isexpr(ex, (:call, :where, :(::), :curly, :(<:))) ? name_of(ex.args[1]) : String[]

# --- The test side

# The files a test file reads: itself and the helpers it includes, transitively.
function test_closure(file)
    seen = [joinpath("test", file)]
    for path in seen
        isfile(joinpath(REPO, path)) || continue
        for m in eachmatch(r"include\((?:joinpath\(@__DIR__,\s*([^)]*)\)|\"([^\"]+)\")\)", read(joinpath(REPO, path), String))
            parts = m[2] !== nothing ? [m[2]] : [strip(p, ['"', ' ']) for p in split(m[1], ",")]
            q = normpath(joinpath(dirname(path), parts...))
            q in seen || push!(seen, q)
        end
    end
    return seen
end

mentions(text, name) = occursin(Regex("(?<![\\w.])\\Q$name\\E(?![\\w!])"), text)

# Whether a test file's text names a golden: "name", or "prefix_" with the
# rest as a string, symbol or keyword (`load_golden("compat_" * name)`).
function names_golden(text, stem)
    occursin("\"$stem\"", text) && return true
    parts = split(stem, "_")
    for k in 1:length(parts)-1
        prefix, rest = join(parts[1:k], "_") * "_", join(parts[k+1:end], "_")
        occursin("\"$prefix", text) && occursin(Regex("\"\\Q$rest\\E\"|(?<![\\w.]):\\Q$rest\\E\\b|\\b\\Q$rest\\E\\s*=(?!=)"), text) &&
            return true
    end
    return false
end

# --- The rules

struct Selection
    tests::Dict{String, Vector{String}}    # test file => why it runs
    changes::Dict{String, Set{String}}     # changed file => the test files it selects
    none::Dict{String, String}             # changed file => why it selects none
    all::Dict{String, String}              # changed file => why it selects every test file
    docs::Vector{String}                   # changed files that need the docs build
    workflows::Vector{String}              # changed workflows, for actionlint
end
Selection() = Selection(Dict(), Dict(), Dict(), Dict(), String[], String[])

function select!(sel, changed, files, reason)
    foreach(f -> push!(get!(sel.tests, f, String[]), reason), files)
    union!(get!(Set{String}, sel.changes, changed), files)
    isempty(files) && (sel.none[changed] = reason)
end
select_all!(sel, changed, reason) = (sel.all[changed] = reason)

executing(impact, file) = [f for (f, t) in impact.test_files if haskey(t.sources, file)]

# The test files that execute `file`, or its directory if none does.
function coverage_rule!(sel, changed, file, impact)
    users = executing(impact, file)
    isempty(users) || return select!(sel, changed, users, "executes $file")
    dir = dirname(file) * "/"
    users = [f for (f, t) in impact.test_files if any(s -> startswith(s, dir), keys(t.sources))]
    why = "$file is " * (file in impact.source_files ? "executed by no test file" : "new since the map")
    isempty(users) && return select_all!(sel, changed, "$why, and so is $dir")
    select!(sel, changed, users, "executes $dir, as $why")
end

function source_rule!(sel, ch, file, impact, texts)
    change = file_change(ch, file)
    change.code_changed || return select!(sel, file, String[], "comments only")
    startswith(file, "src/") && push!(sel.docs, file)
    only_docstrings(change) && return select!(sel, file, String[], "docstrings only")
    stmts = [change.before; change.after]
    if change.parsed && !isempty(stmts) && all(ex -> is_include(ex) || is_export(ex), stmts)
        exported(stmts) = Set(string(n) for ex in stmts if is_export(ex) for n in ex.args)
        names = sort!(collect(symdiff(exported(change.before), exported(change.after))))
        users = [f for (f, text) in texts if any(n -> mentions(text, n), names)]
        shown = join(names[1:min(3, end)], ", ") * (length(names) > 3 ? ", ..." : "")
        select!(sel, file, users, isempty(names) ? "exports reordered" : "names $shown, exported or no longer")
        for ex in filter(is_include, stmts)
            coverage_rule!(sel, file, normpath(joinpath(dirname(file), ex.args[end])), impact)
        end
        return
    end
    coverage_rule!(sel, file, file, impact)
end

function test_rule!(sel, ch, file, impact, suite, texts, closures)
    change = file_change(ch, file)
    change.code_changed || return select!(sel, file, String[], "comments only")
    change.parsed || return select_all!(sel, file, "does not parse")
    rel = chopprefix(file, "test/")
    rel in suite && select!(sel, file, [rel], "changed")
    includers = [f for f in suite if f != rel && file in closures[f]]
    isempty(includers) || select!(sel, file, includers, "includes $file")
    # What a test file defines, the files after it can use.
    defined_from = minimum(i for (i, f) in enumerate(suite) if f == rel || f in includers; init = length(suite) + 1)
    names = unique(reduce(vcat, defined_names.([change.before; change.after]); init = String[]))
    users = [f for f in suite[defined_from+1:end] if !(f in includers) && any(n -> mentions(texts[f], n), names)]
    users = sort!(union(users, filter(!=(rel), executing(impact, file))))
    isempty(users) || select!(sel, file, users, "uses what $file defines")
end

# test/runtests.jl: if the change only adds or removes `include_test` lines,
# the test files it adds; otherwise every test file.
function runtests_rule!(sel, ch, file)
    change = file_change(ch, file)
    lines_old, lines_new = split(change.old, '\n'), split(change.new, '\n')
    is_entry(line) = occursin(r"^\s*include_test\(\"[^\"]+\"\)\s*(#.*)?$", line)
    entries(text) = [m[1] for m in eachmatch(r"include_test\(\"([^\"]+)\"\)", text)]
    before, after = entries(change.old), entries(change.new)
    kept = intersect(before, after)
    if all(i -> is_entry(lines_old[i]), change.lines_before) && all(i -> is_entry(lines_new[i]), change.lines_after) &&
       filter(in(kept), before) == filter(in(kept), after)
        added = setdiff(after, before)
        return select!(sel, file, added, isempty(added) ? "test files removed" : "added to the suite")
    end
    select_all!(sel, file, "shared by all test files")
end

function affected(ch, changed, impact, suite)
    closures = Dict(f => test_closure(f) for f in suite)
    texts = Dict(f => join([read(joinpath(REPO, p), String) for p in closures[f] if isfile(joinpath(REPO, p))], "\n") for f in suite)
    sel = Selection()
    for file in changed
        if file == "test/runtests.jl"
            runtests_rule!(sel, ch, file)
        elseif any(r -> occursin(r, file), ALL)
            file == "Project.toml" && push!(sel.docs, file)
            select_all!(sel, file, "shared by all test files")
        elseif any(r -> occursin(r, file), DOCS)
            push!(sel.docs, file)
            select!(sel, file, String[], "the docs build")
        elseif any(r -> occursin(r, file), NONE)
            occursin(GITHUB, file) && occursin(r"\.ya?ml$", file) && push!(sel.workflows, file)
            select!(sel, file, String[], "not run by the suite")
        elseif is_source(file)
            source_rule!(sel, ch, file, impact, texts)
        elseif startswith(file, "data/")
            sources = git_lines("grep", "-l", "-F", basename(file), "--", "src", "ext", "gpl/INLACompatGPL/src")
            isempty(sources) && select_all!(sel, file, "no source file names it")
            foreach(s -> coverage_rule!(sel, file, s, impact), sources)
        elseif startswith(file, "test/reference/golden/") && endswith(file, ".json")
            stem = splitext(basename(file))[1]
            users = [f for f in suite if names_golden(texts[f], stem)]
            isempty(users) ? select_all!(sel, file, "no test file names it") : select!(sel, file, users, "reads golden $stem")
        elseif startswith(file, "test/") && endswith(file, ".jl")
            test_rule!(sel, ch, file, impact, suite, texts, closures)
        else
            select_all!(sel, file, "no rule for it")
        end
    end
    foreach(f -> haskey(impact.test_files, f) || push!(get!(sel.tests, f, String[]), "not in the map"), suite)
    return sel
end

# --- The standalone run's scope

is_ancestor(a, b) = success(Cmd(`git merge-base --is-ancestor $a $b`; dir = REPO))

load_impact(raw, suite) = (main = raw["main"], source_files = Set(raw["source_files"]),
                           test_files = Dict(f => (; sources = t["sources"]) for (f, t) in raw["test_files"] if f in suite))

# The scope of the standalone run (INLA_TEST_STANDALONE_SCOPE=hooks; see
# test/impact/include_test.jl), as JSON: the test files that the differences
# between the commit the map was built from and the working tree may affect,
# which run whole, and for the other test files the keys of the top-level
# testsets that reached no GPL hook in the map's standalone run; or
# {"all": why} for the full run.
function print_standalone_scope(mappath)
    print_json(x) = (JSON.json(stdout, x); println())
    isfile(mappath) || return print_json((; all = "there is no coverage map at $mappath"))
    raw = JSON.parsefile(mappath)
    map = "the coverage map of $(raw["main"][1:7])"
    base = git("merge-base", "main", "HEAD")
    raw["main"] != base && is_ancestor(raw["main"], base) &&
        return print_json((; all = "$map is older than the merge base with main, $(base[1:7])"))
    raw["dirty"] && return print_json((; all = "$map was built from uncommitted changes"))
    success(Cmd(`git cat-file -e $(raw["commit"])`; dir = REPO)) ||
        return print_json((; all = "$map was built from $(raw["commit"][1:7]), which this repository lacks"))
    any(t -> haskey(t, "testsets"), values(raw["test_files"])) || return print_json((; all = "$map records no testsets"))
    suite = suite_files()
    ch = (old = raw["commit"], new = nothing)
    sel = affected(ch, changed_files(ch), load_impact(raw, suite), suite)
    isempty(sel.all) ||
        return print_json((; all = "the changes since $map affect every test file ($(join(keys(sel.all), ", ")))"))
    whole = [f for f in suite if haskey(sel.tests, f)]
    function hook_free(file)
        testsets = get(raw["test_files"][file], "testsets", [])
        reaching = Set(t["key"] for t in testsets if t["mit_fallbacks"] > 0)
        return unique([t["key"] for t in testsets if !(t["key"] in reaching)])
    end
    print_json((; main = raw["main"], whole,
                hook_free = Dict(f => hook_free(f) for f in suite if !(f in whole) && haskey(raw["test_files"], f))))
end

# --- Main

base, commit = option("--base", "main"), option("--commit", nothing)
mappath = option("--map", default_map())
flag("--standalone-scope") && (print_standalone_scope(mappath); exit(0))
ch = commit === nothing ? (old = git("merge-base", base, "HEAD"), new = nothing) :
     (old = git("rev-parse", "$commit^"), new = git("rev-parse", commit))
isfile(mappath) || error("No coverage map at $mappath: build one with `julia test/impact/build_map.jl` " *
                         "(about an hour), or pass --map or set INLA_TEST_IMPACT_MAP.")
suite = suite_files()
impact = load_impact(JSON.parsefile(mappath), suite)
changed = changed_files(ch)
sel = affected(ch, changed, impact, suite)

behind = is_ancestor(impact.main, ch.old) ? "$(git("rev-list", "--count", "$(impact.main)..$(ch.old)")) commits older" :
         is_ancestor(ch.old, impact.main) ? "$(git("rev-list", "--count", "$(ch.old)..$(impact.main)")) commits newer" : "diverged"
println(commit === nothing ? "Changed since $(ch.old[1:7]), the merge base with $base" : "Changed by $(ch.new[1:7])",
        " (coverage map of main $(impact.main[1:7]), $behind):")
for file in changed
    n = length(get(sel.changes, file, ()))
    what = haskey(sel.all, file) ? "all: $(sel.all[file])" : n == 0 ? "none: $(get(sel.none, file, "no test file uses it"))" :
           n == 1 ? "1 test file" : "$n test files"
    println("  ", rpad(file, 48), " ", what)
end
selected = isempty(sel.all) ? [f for f in suite if haskey(sel.tests, f)] : suite
println("\nSelected ", isempty(sel.all) ? length(selected) : "all", " of the suite's $(length(suite)) test files",
        isempty(sel.all) && !isempty(selected) ? ":" : ".")
if isempty(sel.all)
    for f in selected
        why = unique(sel.tests[f])
        println("  ", rpad(f, 44), " ", join(why[1:min(2, end)], "; "), length(why) > 2 ? "; ..." : "")
    end
    isempty(selected) || println("\nINLA_TEST_FILES=\"$(join(selected, " "))\"")
end
shown(files) = join(files[1:min(3, end)], ", ") * (length(files) > 3 ? " and $(length(files) - 3) more" : "")
isempty(sel.docs) || println("\nThe docs build, for $(shown(unique(sel.docs))): julia --project=docs docs/make.jl")
isempty(sel.workflows) || println("\nThe workflows changed ($(shown(unique(sel.workflows)))): check them with actionlint")

if flag("--run")
    ok = true
    isempty(selected) && isempty(sel.docs) && println("\nNo test files nor docs build to run.")
    if !isempty(selected)
        env = flag("--skip-slow") ? ["INLA_TEST_SKIP_SLOW" => "true"] : Pair{String, String}[]
        ok = success(run_suite(flag("--standalone") ? "standalone" : "gpl"; files = isempty(sel.all) ? selected : nothing, env))
    end
    if !isempty(sel.docs)
        ok &= success(run(ignorestatus(addenv(Cmd(`$(Base.julia_cmd()) --project=docs docs/make.jl`; dir = REPO), PRECOMPILE_FILES))))
    end
    exit(ok ? 0 : 1)
end
