# The public names' renaming (docs/src/design.md, "Public names"), phase (b): the former
# names' uses moved to the new names.
#
#   julia dev/api_rename/rename.jl            the occurrences of each former name, per file (a dry run)
#   julia dev/api_rename/rename.jl --apply    rewrite the uses, then list what is left and --check
#   julia dev/api_rename/rename.jl --check    fail if the code still defines, forwards to or calls
#                                             a former name (see `check`)
#
# Run from the repository's root with plain Julia (no packages). --apply, which
# can run again (on a branch that merged a renamed main, say):
#   1. deletes phase (a)'s forwarders that the renamed implementations replace:
#      in the package's code (src, ext, the companion's src) each
#      `new(args; kwargs...) = old(args; kwargs...)` of a `:name` rename (with
#      its docstring, unless it documents the methods after it), and
#      src/bru/inlabru_names.jl;
#   2. in the package's code (and gpl/'s notes) renames the uses of each
#      `:name` rename, its implementation's and the extensions' methods among
#      them (`INLA.old(...) = ...`), to the new name, and those of each
#      `:internal` one to its internal name;
#   3. elsewhere (test, docs/src, the vignettes' .qmd sources, examples,
#      README.md, ci, dev, the companion's tests and gpl/measure) rewrites the
#      uses as each rename's `user` says;
#   4. moves the lines that continue a call under its opening bracket when a
#      rename moved the bracket;
#   5. writes src/frontend/deprecated_names.jl, the former names' aliases, and
#      includes it;
#   6. drops the former names from the module's export lists, makes the
#      engine names `public` instead of exported, and the deprecated macros and
#      the geometry types `public` where they were exported;
# then lists the occurrences left, to edit by hand, and runs --check. A use is
# a call (`old(`), a mention in backticks, a name qualified by the module or an
# alias of it (`INLA.old`), or one in a `using`/`import` list; but not one that
# names R's, inlabru's or fmesher's own function ("inlabru's `old`", or
# "inlabru's `a`, `b` and `old`"), one in R_PHRASES, nor one in the first
# column of a coverage page's table or of a table whose header names R,
# R-INLA, inlabru, fmesher or the former names. Bare words in prose are left
# alone, and so are the vignettes' R versions. test/frontend/test_api_names.jl,
# which compares the new names with the former ones, is the deprecations' test
# (README.md).

include(joinpath(@__DIR__, "renames.jl"))

const MODULE = "IntegratedNestedLaplaceApproximation"
const PACKAGE_ROOTS = ["src", "ext", "gpl/INLACompatGPL/src"]
const USER_ROOTS = ["test", "docs/src", "vignettes", "examples", "README.md", "ci", "dev", "gpl/measure",
                    "gpl/INLACompatGPL/test"]
const MODULE_FILE = "src/$MODULE.jl"
const INLABRU_NAMES = "src/bru/inlabru_names.jl"
const DEPRECATIONS = "src/frontend/deprecated_names.jl"
# The deprecations, their test, and the table of upstream bugs (R's names).
const LEFT_ALONE = [INLABRU_NAMES, DEPRECATIONS, "test/frontend/test_api_names.jl", "docs/src/upstream_fixes.md"]

source_file(path) = (endswith(path, ".jl") || endswith(path, ".md") || endswith(path, ".qmd")) &&
                    !(startswith(path, "vignettes/") && endswith(path, ".md")) &&    # rendered vignettes
                    !occursin(r"^vignettes/[^/]+/R/", path) &&                       # R's companions
                    !startswith(path, "dev/api_rename")

function files(roots)
    found = String[]
    for root in roots
        isfile(root) && (push!(found, root); continue)
        isdir(root) || continue
        for (dir, _, names) in walkdir(root), name in names
            path = joinpath(dir, name)
            source_file(path) && !(path in LEFT_ALONE) && push!(found, path)
        end
    end
    return sort!(found)
end

package_files() = vcat(files(PACKAGE_ROOTS), gpl_notes())
user_files() = files(USER_ROOTS)
# The companion's notes, in the development layout only (the public core has no gpl/).
gpl_notes() = isdir("gpl") ? filter(p -> endswith(p, ".md"), readdir("gpl"; join = true)) : String[]

# The module's name and its aliases (`... as INLA`, `const INLA = ...`).
function module_aliases(paths)
    aliases = Set([MODULE])
    for path in paths, m in eachmatch(Regex("\\b$MODULE as (\\w+)|const (\\w+) = $MODULE\\b"), read(path, String))
        push!(aliases, something(m.captures...))
    end
    return sort!(collect(aliases))
end

const QUALIFIERS = Ref(String[MODULE])

# An occurrence of the name `old`, alone (not part of another name, a macro, a
# field or a symbol) or qualified by the module or an alias of it.
name_pattern(old) =
    Regex("(?<![A-Za-z0-9_@!.:])(?:(?:" * join(QUALIFIERS[], "|") * ")\\.)?\\Q$old\\E(?![A-Za-z0-9_!])")

previous_char(text, i) = i > firstindex(text) ? text[prevind(text, i)] : '\n'
next_char(text, i) = i < lastindex(text) ? text[nextind(text, i)] : '\n'
line_of(text, i) = count(==('\n'), view(text, firstindex(text):i)) + 1
function line_text(text, i)
    s = something(findprev('\n', text, i), 0) + 1
    e = prevind(text, something(findnext('\n', text, i), lastindex(text) + 1))
    return text[s:e]
end

# Whether a match names R's, inlabru's or fmesher's own function ("inlabru's
# `old`", "inlabru's documented `old`", "inlabru's `a`, `b` and `old`"), is in
# one of R_PHRASES, or is in the first column of a coverage page's table (R's
# names) or of a table whose header's first column names R, R-INLA, inlabru,
# fmesher or the former names: those are listed, to edit by hand.
function names_r_function(path, text, a)
    before = text[max(firstindex(text), prevind(text, a, 160)):prevind(text, a)]
    occursin(r"(inlabru|fmesher)'s\s+(?:[a-z]+,?\s+){0,2}(?:`[^`\n]+`(?:,\s+|\s+and\s+|/))*`?$", before) &&
        return true
    any(phrase -> any(r -> a in r, findall(phrase, text)), R_PHRASES) && return true
    prefix = text[(something(findprev('\n', text, a), 0) + 1):prevind(text, a)]
    startswith(prefix, "|") && count(==('|'), prefix) == 1 || return false
    occursin("coverage", path) && return true
    return occursin(r"^\|\s*`?(R|R-INLA|inlabru|fmesher|Former|Deprecated)\b", table_header(text, a))
end

# The first line of the markdown table that the line at `a` belongs to.
function table_header(text, a)
    s = something(findprev('\n', text, a), 0) + 1
    while s > 1
        p = something(findprev('\n', text, prevind(text, s - 1)), 0) + 1
        startswith(text[p:prevind(text, s - 1)], "|") || break
        s = p
    end
    return text[s:(something(findnext('\n', text, s), lastindex(text) + 1) - 1)]
end

# The matches of `old` that are uses: calls, mentions in backticks, qualified
# names, names in `using`/`import` lists.
function use_ranges(path, text, old)
    ranges = UnitRange{Int}[]
    for m in eachmatch(name_pattern(old), text)
        a, b = m.offset, m.offset + ncodeunits(m.match) - 1
        names_r_function(path, text, a) && continue
        endswith(text[max(firstindex(text), prevind(text, a, 6)):prevind(text, a)], "macro ") && continue
        deprecation_test(text, a) && continue
        use = next_char(text, b) == '(' || previous_char(text, a) == '`' || m.match != old ||
              in_import_list(text, a)
        use && push!(ranges, a:b)
    end
    return ranges
end

# Whether the line at `a` tests a deprecation on purpose (`@test_deprecated`).
deprecation_test(text, a) = occursin(r"@test_deprecated|@former\b", line_text(text, a))

# Whether the line at `a` is in a `using M: ...` or `import M: ...` list: its
# first line, or one that continues it after a line ending in a comma.
function in_import_list(text, a)
    s = something(findprev('\n', text, a), 0) + 1
    while true
        line = lstrip(line_text(text, s))
        (startswith(line, "using ") || startswith(line, "import ")) && return occursin(':', line)
        s > 1 || return false
        p = something(findprev('\n', text, prevind(text, s - 1)), 0) + 1
        endswith(rstrip(text[p:prevind(text, s - 1)]), ',') || return false
        s = p
    end
end

# `old`'s uses renamed: to `mention` where in backticks (a mention in prose or
# a docstring's link), else to `new`.
function rename_uses(path, text, old, new, mention = new)
    out = IOBuffer()
    from = firstindex(text)
    for r in use_ranges(path, text, old)
        target = previous_char(text, first(r)) == '`' && next_char(text, last(r)) != '(' ? mention : new
        print(out, text[from:prevind(text, first(r))], replace(text[r], old => target))
        from = nextind(text, last(r))
    end
    print(out, text[from:end])
    return String(take!(out))
end

# ---------------------------------------------------------------------------
# Method definitions, from the parser.

# The name a method definition defines (`old`, `INLA.old`, `Base.old`), or nothing.
function defined_name(ex)
    ex isa Expr && ex.head in (:function, :(=)) || return nothing
    lhs = ex.args[1]
    while lhs isa Expr && lhs.head in (:where, :(::))
        lhs = lhs.args[1]
    end
    lhs isa Expr && lhs.head === :call || return nothing
    f = lhs.args[1]
    f isa Expr && f.head === :. && return string(f.args[end] isa QuoteNode ? f.args[end].value : f.args[end])
    return f isa Symbol ? string(f) : nothing
end

# Every method definition of a file, with its line and expression (inside
# modules and blocks too, docstrings unwrapped).
function method_definitions(text)
    found = Tuple{String, Int, Expr}[]
    line = 0
    function walk(ex)
        if ex isa LineNumberNode
            line = ex.line
        elseif ex isa Expr
            if ex.head === :macrocall && ex.args[1] == GlobalRef(Core, Symbol("@doc"))
                walk(ex.args[end])
            elseif ex.head in (:module, :toplevel, :block)
                foreach(walk, ex.args)
            else
                name = defined_name(ex)
                name === nothing || push!(found, (name, line, ex))
            end
        end
    end
    walk(Meta.parseall(text))
    return found
end

package_code() = filter(p -> endswith(p, ".jl"), files(PACKAGE_ROOTS))

# The package's methods of former names (the deprecations' aside), and its
# forwarders: a phase (a) forwarder left over (`new(args) = old(args)`), or a
# method that calls itself with its own arguments, as such a forwarder does
# once renamed (`new(args) = new(args)`, which recurses forever).
function former_name_methods()
    former = Set(r.old for r in RENAMES)
    found = String[]
    for path in package_code(), (name, line, ex) in method_definitions(read(path, String))
        name in former && push!(found, "$path:$line defines a method of `$name`")
        is_forwarder(ex) && push!(found, "$path:$line forwards `$name` to a former name")
        is_self_call(ex) && push!(found, "$path:$line: a method of `$name` that calls itself with its arguments")
    end
    return found
end

# The calls of former names (`old(...)`, `old.(...)`, `INLA.old`, `using M: old`)
# in the package's code, the tests, the examples and the scripts, but the
# deprecations and their test.
function former_name_calls()
    former = Set(Symbol(r.old) for r in RENAMES)
    qualifiers = Set(Symbol.(QUALIFIERS[]))
    found = String[]
    for path in vcat(package_code(), filter(p -> endswith(p, ".jl"), files(USER_ROOTS)))
        path == "test/frontend/test_deprecated.jl" && continue
        line = 0
        function walk(ex)
            if ex isa LineNumberNode
                line = ex.line
            elseif ex isa Expr
                ex.head === :macrocall && ex.args[1] in (Symbol("@test_deprecated"), Symbol("@former")) && return
                if ex.head in (:function, :macro) || ex.head === :(=) && defined_name(ex) !== nothing
                    return walk(ex.args[end])     # a definition: its body (a method of a former name is
                end                               # former_name_methods')
                f = ex.head === :call ? ex.args[1] : ex.head === :. && length(ex.args) == 2 ? ex : nothing
                name = f isa Symbol ? f :
                       f isa Expr && f.head === :. && f.args[1] in qualifiers && f.args[2] isa QuoteNode ?
                       f.args[2].value : nothing
                ex.head === :. && length(ex.args) == 2 && ex.args[1] in former && ex.args[2] isa Expr &&
                    (name = ex.args[1])           # old.(x)
                if ex.head in (:using, :import)
                    for item in ex.args, part in (item.head === :(:) ? item.args[2:end] : [])
                        part.args[end] in former && push!(found, "$path:$line imports `$(part.args[end])`")
                    end
                end
                name in former && push!(found, "$path:$line calls `$name`")
                if ex.head === :call                  # a former name passed as a function, map(old, x)
                    for a in ex.args[2:end]
                        a in former && push!(found, "$path:$line passes `$a`")
                    end
                end
                foreach(walk, ex.args)
            end
        end
        walk(Meta.parseall(read(path, String)))
    end
    return unique(found)
end

# ---------------------------------------------------------------------------
# Step 1: phase (a)'s forwarders that the renamed implementations replace.

# The names of a call's positional arguments (an argument that is an
# expression stays one, so that a call that computes its arguments is no
# forwarder).
positional_names(args) = [base_name(a) for a in args if !(a isa Expr && a.head === :parameters)]
function base_name(a)
    a isa Expr || return a
    a.head === :(::) && return length(a.args) == 2 ? base_name(a.args[1]) : a
    a.head in (:kw, :(=), :...) && return base_name(a.args[1])
    return a
end
called(f) = f isa Expr && f.head === :. ? (f.args[end] isa QuoteNode ? f.args[end].value : f.args[end]) : f

# A method definition's signature and its body's one call (`return`ed or
# not), or nothing.
function signature_and_call(ex)
    ex isa Expr && ex.head in (:(=), :function) && length(ex.args) == 2 || return nothing
    lhs, rhs = ex.args
    if rhs isa Expr && rhs.head === :block
        statements = filter(a -> !(a isa LineNumberNode), rhs.args)
        length(statements) == 1 || return nothing
        rhs = only(statements)
    end
    rhs isa Expr && rhs.head === :return && (rhs = rhs.args[1])
    lhs isa Expr && lhs.head === :call && rhs isa Expr && rhs.head === :call || return nothing
    return lhs, rhs
end

# The keyword arguments of a signature or call: none, or `kwargs...` alone.
function passes_keywords(lhs, rhs)
    keywords(c) = [a for a in c.args[2:end] if a isa Expr && a.head === :parameters]
    l, r = keywords(lhs), keywords(rhs)
    isempty(l) && isempty(r) && return true
    length(l) == length(r) == 1 && length(only(l).args) == length(only(r).args) == 1 || return false
    splat = only(only(l).args)
    return splat isa Expr && splat.head === :... && splat == only(only(r).args)
end

# Whether `ex` is `new(args; kwargs...) = old(args; kwargs...)` of a `:name`
# rename: the same positional arguments in the same order, and the keywords
# passed on as they come.
function is_forwarder(ex)
    sc = signature_and_call(ex)
    sc === nothing && return false
    lhs, rhs = sc
    new, old = string(called(lhs.args[1])), string(called(rhs.args[1]))
    any(r -> r.form === :name && r.old == old && r.new == new, RENAMES) || return false
    return positional_names(lhs.args[2:end]) == positional_names(rhs.args[2:end]) && passes_keywords(lhs, rhs)
end

# Whether a method calls its own function (by its name, or qualified by the
# package) with its own positional arguments: it would call itself forever.
function is_self_call(ex)
    sc = signature_and_call(ex)
    sc === nothing && return false
    lhs, rhs = sc
    own(f) = f isa Symbol || f isa Expr && f.head === :. && string(f.args[1]) in QUALIFIERS[]
    same = lhs.args[1] == rhs.args[1] || own(lhs.args[1]) && own(rhs.args[1]) && called(lhs.args[1]) == called(rhs.args[1])
    return same && positional_names(lhs.args[2:end]) == positional_names(rhs.args[2:end])
end

# The line ranges of the top-level expressions of a file, and of those in its
# modules: each one's docstring, if any, and its code.
function definitions(text)
    lines = split(text, '\n')
    found = []
    function scan(args, limit)
        items, line = Tuple{Int, Any}[], 0
        for a in args
            a isa LineNumberNode ? (line = a.line) : push!(items, (line, a))
        end
        for (k, (start, ex)) in enumerate(items)
            stop = k < length(items) ? items[k + 1][1] - 1 : limit
            while stop > start && (isempty(strip(lines[stop])) || startswith(strip(lines[stop]), "#"))
                stop -= 1
            end
            if ex isa Expr && ex.head === :module
                strip(lines[stop]) == "end" && scan(ex.args[3].args, stop - 1)
                continue
            end
            doc = ex isa Expr && ex.head === :macrocall && ex.args[1] == GlobalRef(Core, Symbol("@doc"))
            code = start
            if doc                        # the code starts after the docstring's closing quotes
                code = start + 1
                while code <= stop && strip(lines[code]) != "\"\"\""
                    code += 1
                end
                code += 1
            end
            push!(found, (doc = doc ? (start:(code - 1)) : nothing, code = code:stop, ex = doc ? ex.args[end] : ex))
        end
    end
    scan(Meta.parseall(text).args, length(lines))
    return found
end

function remove_forwarders(text)
    lines = split(text, '\n')
    drop = falses(length(lines))
    defs = definitions(text)
    forwarder = [is_forwarder(d.ex) for d in defs]
    any(forwarder) || return text
    for (k, d) in enumerate(defs)
        forwarder[k] || continue
        drop[d.code] .= true
        d.doc === nothing && continue
        # The docstring stays if it documents the methods that follow it
        # directly, past the forwarders that go.
        j, previous = k + 1, last(d.code)
        while j <= length(defs) && forwarder[j] && defs[j].doc === nothing && first(defs[j].code) == previous + 1
            previous = last(defs[j].code)
            j += 1
        end
        documents_next = j <= length(defs) && !forwarder[j] && defs[j].doc === nothing &&
                         first(defs[j].code) == previous + 1
        documents_next || (drop[d.doc] .= true)
    end
    kept = [l for (l, gone) in zip(lines, drop) if !gone]
    text = replace(join(kept, '\n'), r"\n{3,}" => "\n\n")
    # Section headers left without their section.
    return replace(text, r"# -{20,}\n# [^\n]*\n\n(?=# -{20,}|\s*$)" => "")
end

# ---------------------------------------------------------------------------
# Steps 2 and 3.

# An `:internal` rename's implementation and calls take its internal name; its
# mentions in docstrings and prose, the public name (or `mention`).
function rewrite_package(path, text)
    for r in RENAMES
        text = r.form === :name ? rename_uses(path, text, r.old, r.new) :
               rename_uses(path, text, r.old, r.internal, get(r, :mention, r.new))
    end
    return text
end

function rewrite_user(path, text)
    for r in RENAMES
        user = r.form === :name ? :name : r.user
        if user === :name
            text = rename_uses(path, text, r.old, r.new)
            continue
        end
        if user === :patterns
            for pattern in r.patterns
                text = replace_unprotected(path, text, pattern)
            end
        end
        # The mentions (in backticks, not calls) name the public function.
        text = rename_mentions(path, text, r.old, get(r, :mention, r.new))
    end
    return text
end

# `text` with `regex => replacement` applied to the matches that do not name
# R's functions (names_r_function).
function replace_unprotected(path, text, (regex, replacement)::Pair)
    out = IOBuffer()
    from = firstindex(text)
    for m in eachmatch(regex, text)
        names_r_function(path, text, m.offset) && continue
        rest = text[m.offset:end]                 # the match replaced in its context (lookaheads)
        replaced = codeunits(replace(rest, regex => replacement; count = 1))
        tail = ncodeunits(rest) - ncodeunits(m.match)
        print(out, text[from:prevind(text, m.offset)], String(replaced[1:(end - tail)]))
        from = m.offset + ncodeunits(m.match)
    end
    print(out, text[from:end])
    return String(take!(out))
end

function rename_mentions(path, text, old, mention)
    out = IOBuffer()
    from = firstindex(text)
    for r in use_ranges(path, text, old)
        previous_char(text, first(r)) == '`' && next_char(text, last(r)) != '(' || continue
        print(out, text[from:prevind(text, first(r))], replace(text[r], old => mention))
        from = nextind(text, last(r))
    end
    print(out, text[from:end])
    return String(take!(out))
end

# ---------------------------------------------------------------------------
# Step 4.

# The columns (0-based, in characters) of the brackets left open at the end of
# `line`, given those open before it, and how many of those stayed open
# throughout; strings, characters and comments skipped. `nothing` if the line
# closes a bracket that was not open.
function open_brackets(line, stack = Int[])
    stack, kept = copy(stack), length(stack)
    chars = collect(line)
    k = 1
    while k <= length(chars)
        c = chars[k]
        if c == '"'                               # a string, to its closing quote
            k += 1
            while k <= length(chars) && chars[k] != '"'
                chars[k] == '\\' && (k += 1)
                k += 1
            end
        elseif c == '\'' && k + 2 <= length(chars) && chars[k + 2] == '\''
            k += 2                                # a character such as '('
        elseif c == '#'
            break
        elseif c in "([{"
            push!(stack, k - 1)
        elseif c in ")]}"
            isempty(stack) && return nothing
            pop!(stack)
            kept = min(kept, length(stack))
        end
        k += 1
    end
    return stack, kept
end

indentation(line) = length(line) - length(lstrip(line))

# The lines that continue a call under its opening bracket (one column after
# it, or a closing bracket at it), moved as far as a rename moved the bracket.
function realign(before, after)
    old, new = split(before, '\n'), String.(split(after, '\n'))
    length(old) == length(new) || return after
    for k in eachindex(old)
        old[k] == new[k] && continue
        o, n = open_brackets(old[k]), open_brackets(new[k])
        (o === nothing || n === nothing || length(o[1]) != length(n[1]) || o[1] == n[1]) && continue
        stack = collect(zip(o[1], n[1]))          # the brackets open: (old column, new column)
        j = k + 1
        while j <= length(new) && !isempty(stack)
            stripped = lstrip(new[j])
            isempty(stripped) && break
            column = indentation(old[j])
            closing = first(stripped) in ")]}"
            at = findlast(b -> (closing ? b[1] : b[1] + 1) == column, stack)
            at === nothing && break
            moved = (closing ? stack[at][2] : stack[at][2] + 1) - column
            new[j] = " "^(column + moved) * stripped
            left = open_brackets(old[j], first.(stack))
            left === nothing && break
            columns, kept = left
            stack = vcat(stack[1:kept], [(c, c + moved) for c in columns[(kept + 1):end]])
            j += 1
        end
    end
    return join(new, '\n')
end

# ---------------------------------------------------------------------------
# Steps 5 and 6.

function deprecations()
    lines = ["# The former names of renamed functions, deprecated until 1.0 (written by",
             "# dev/api_rename/rename.jl from its renames.jl).", ""]
    unexported = String[]             # Base.@deprecate exports the others
    for r in RENAMES
        if r.alias === nothing
            push!(lines, "Base.@deprecate $(r.old)(args...; kwargs...) $(r.new)(args...; kwargs...)")
        else
            append!(lines, r.alias)
            any(l -> startswith(l, "Base.@deprecate $(r.old)("), r.alias) || push!(unexported, r.old)
        end
    end
    isempty(unexported) || append!(lines, ["", "export " * join(unique(unexported), ", ")])
    return join(map(wrap_deprecation, lines), '\n') * '\n'
end

# `Base.@deprecate old(...) new(...) [false]` over 120 characters as
# `Base.@deprecate(old(...),\n                new(...)[, false])`.
function wrap_deprecation(line)
    length(line) <= 120 && return line
    startswith(line, "Base.@deprecate ") || return line
    call = line[(length("Base.@deprecate ") + 1):end]
    depth, split_at = 0, 0
    for (i, c) in pairs(call)
        c == '(' && (depth += 1)
        c == ')' && (depth -= 1; depth == 0 && (split_at = i; break))
    end
    split_at == 0 && return line
    new = lstrip(call[(split_at + 1):end])
    flag = match(r"^(.*\))\s+(true|false)$", new)
    flag === nothing || (new = flag.captures[1] * ", " * flag.captures[2])
    return "Base.@deprecate(" * call[1:split_at] * ",\n                " * new * ")"
end

# An export statement of `names`, wrapped at 120 characters as the module's are.
function export_lines(names)
    lines, current = String[], "export"
    for (k, name) in enumerate(names)
        piece = name * (k < length(names) ? "," : "")
        if length(current) + 1 + length(piece) > 120 && current != "   "
            push!(lines, current)
            current = "   "
        end
        current *= " " * piece
    end
    return push!(lines, current)
end

# The export statements without the former names and the engine names (public
# at the end of the module), the deprecated macros and the geometry types (public
# in place); the deprecations included. Again, it changes nothing.
function export_surface(text)
    in_place = vcat(UNEXPORTED_MACROS, GEOMETRY_TYPES)
    moved = Set(vcat([r.old for r in RENAMES], ENGINE_NAMES, in_place))
    lines = split(text, '\n')
    statement(line) = startswith(line, "export ") || startswith(line, "public ")
    # A `:name` rename's new name takes the former's place in the statements
    # that do not declare it yet (a rename with no phase (a), whose new name
    # nothing exported).
    declared = Set{String}()
    for (k, line) in enumerate(lines)
        statement(line) || continue
        j = k
        while j < length(lines) && startswith(lines[j + 1], "    ")
            j += 1
        end
        union!(declared, strip.(split(join(strip.(lines[k:j]), ' ')[8:end], ',')))
    end
    renamed = Dict(r.old => r.new for r in RENAMES if r.form === :name && !(r.new in declared))
    out = String[]
    i = 1
    while i <= length(lines)
        if !statement(lines[i])
            push!(out, lines[i])
            i += 1
            continue
        end
        j = i
        while j < length(lines) && startswith(lines[j + 1], "    ")
            j += 1
        end
        names = String.(strip.(split(join(strip.(lines[i:j]), ' ')[8:end], ',')))
        mapped = [get(renamed, n, n) for n in names]
        if startswith(lines[i], "public ")
            append!(out, mapped == names ? lines[i:j] : public_lines(mapped))
            i = j + 1
            continue
        end
        kept = filter(n -> !(n in moved), mapped)
        public = filter(in(in_place), names)
        if kept == names
            append!(out, lines[i:j])
        elseif isempty(kept) && isempty(public)   # the statement goes, with its comment
            while !isempty(out) && startswith(out[end], "#")
                pop!(out)
            end
        else
            isempty(kept) || append!(out, export_lines(kept))
            isempty(public) || append!(out, ["# Public, not exported."; public_lines(public)])
        end
        i = j + 1
    end
    text = join(out, '\n')
    text = replace(text, r"\n#[^\n]*\ninclude\(\"bru/inlabru_names.jl\"\)" => "")   # phase (a)'s forwarders
    api_names = "include(\"frontend/api_names.jl\")"
    occursin("include(\"frontend/deprecated_names.jl\")", text) ||
        (text = replace(text, api_names => api_names *
                                           "\n# The former names of renamed functions, deprecated until 1.0.\n" *
                                           "include(\"frontend/deprecated_names.jl\")"))
    occursin(Regex("\\npublic $(ENGINE_NAMES[1]),"), text) && return text
    public = ["# The engine's names: public, not exported (docs/src/design.md, \"Public names\").";
              public_lines(ENGINE_NAMES)]
    return replace(text, r"\nend\s*$" => "\n" * join(public, '\n') * "\n\nend\n")
end

public_lines(names) = (lines = export_lines(names); lines[1] = "public" * lines[1][7:end]; lines)

# ---------------------------------------------------------------------------

function report(paths)
    total = 0
    for r in RENAMES
        rows = String[]
        for path in paths
            text = read(path, String)
            found = [line_of(text, m.offset) for m in eachmatch(name_pattern(r.old), text)]
            isempty(found) && continue
            total += length(found)
            push!(rows, "  $path: $(length(found)) at lines " * join(found, ", "))
        end
        isempty(rows) && continue
        how = get(r, :how, "")
        println(r.old, " -> ", r.new, isempty(how) ? "" : " ($how)")
        foreach(println, rows)
    end
    println(total, " occurrences")
end

# The package defines no method of a former name (the deprecations do),
# forwards to none and has no method that calls itself with its arguments; no
# code but the deprecations' calls a former name.
function check()
    methods, calls = former_name_methods(), former_name_calls()
    if isempty(methods) && isempty(calls)
        println("check: no method, forwarder or call of a former name outside the deprecations")
        return true
    end
    isempty(methods) || println("check: methods of former names or forwarders (rename them or delete them):")
    foreach(f -> println("  ", f), methods)
    isempty(calls) || println("check: calls of former names (call the new ones):")
    foreach(f -> println("  ", f), calls)
    return false
end

function main(args)
    package, user = package_files(), user_files()
    QUALIFIERS[] = module_aliases(vcat(package, user))
    "--check" in args && exit(check() ? 0 : 1)
    if !("--apply" in args)
        report(vcat(package, user))
        return
    end
    isfile(INLABRU_NAMES) && rm(INLABRU_NAMES)
    long = String[]                   # the rewritten lines over 120 characters
    for (paths, rewrite) in ((package, rewrite_package), (user, rewrite_user)), path in paths
        text = read(path, String)
        kept = rewrite === rewrite_package && endswith(path, ".jl") ? remove_forwarders(text) : text
        kept == text || println("Deleted forwarders to former names in $path")
        new = realign(kept, rewrite(path, kept))
        new == text && continue
        write(path, new)
        before = Set(split(text, '\n'))
        for (k, line) in enumerate(split(new, '\n'))
            endswith(path, ".jl") && length(line) > 120 && !(line in before) && push!(long, "  $path:$k")
        end
    end
    write(DEPRECATIONS, deprecations())
    write(MODULE_FILE, export_surface(read(MODULE_FILE, String)))
    println("Left to edit by hand (occurrences of the former names, uses or not):")
    report(vcat(package_files(), user_files(), ["test/frontend/test_api_names.jl"]))
    println("Rewritten lines over 120 characters, to wrap:")
    foreach(println, long)
    check() || exit(1)
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
