# The vignettes as pages of the documentation (included by docs/make.jl).
#
# Each vignette is a pair of Quarto documents rendered to GitHub-flavoured
# Markdown and checked in: vignettes/NN_name/NN_name.md, in Julia, and its R
# companion vignettes/NN_name/R/NN_name.md, each with its figures in
# NN_name_files/. `sync_vignettes` copies them into docs/src/tutorials/ and
# docs/src/tutorials/R/ at build time, so that the docs serve them without a
# second copy in git, and rewrites what Documenter's Markdown cannot show:
#
# - the author line and Quarto's table of contents go, since Documenter shows
#   its own;
# - raw HTML: the references' and figures' `<div>`s go, a figure's id staying
#   as an anchor; the HTML heading of a DataFrame's table becomes a line of
#   text; Quarto's cross-references and `<img>` tags become Markdown links and
#   images; citeproc's `<span>`s go;
# - links between vignettes and companions point at their pages, and links to
#   other files, such as a vignette's README, at GitHub.
#
# Code blocks are left alone.

const VIGNETTES = normpath(joinpath(@__DIR__, "..", "vignettes"))
const TUTORIALS = joinpath(@__DIR__, "src", "tutorials")

is_vignette(d) = occursin(r"^\d\d_\w+$", d) && isfile(joinpath(VIGNETTES, d, d * ".md"))

# The page in docs/src/tutorials/ of a vignette's source file (relative to
# vignettes/): NN/NN.md -> NN.md, NN/R/NN.md -> R/NN.md.
function tutorial_page(source::AbstractString)
    m = match(r"^(\d\d_\w+)/(R/)?\1\.(?:qmd|md|html)$", source)
    return m === nothing ? nothing : something(m[2], "") * m[1] * ".md"
end

# A link's target in the page made from `source`: unchanged for URLs, anchors
# and the figures copied beside the page; the page of a vignette or companion,
# relative to this page; GitHub for any other file.
function rewrite_link(source::AbstractString, target::AbstractString)
    occursin(r"^(?:[a-z][a-z0-9+.-]*:|#)", target) && return target
    path, fragment = match(r"^([^#]*)(.*)$", target).captures
    resolved = normpath(joinpath(dirname(source), path))
    startswith(resolved, joinpath(dirname(source), "")) &&
        occursin(r"_files/", relpath(resolved, dirname(source))) && return target
    page = tutorial_page(resolved)
    if page !== nothing
        here = dirname(tutorial_page(source))
        return relpath(page, isempty(here) ? "." : here) * fragment
    end
    return "https://$REPO/blob/main/" * normpath(joinpath("vignettes", resolved)) * fragment
end

const DATAFRAME_HEADING = r"^<div><div style = \"float: left;\"><span>(.*?)</span></div>.*<div class = \"data-frame\"[^>]*>\s*$"
const ANCHORED_DIV = r"^\s*<div id=\"((?:fig|tbl|eq|sec|lst)-[^\"]+)\"[^>]*>\s*$"
const BARE_DIV = r"^\s*</?div\b[^>]*>\s*$"

# One line of Markdown outside code blocks, rewritten for Documenter.
function documenter_line(source::AbstractString, line::AbstractString)
    m = match(DATAFRAME_HEADING, line)
    m === nothing || return "*" * m[1] * "*\n"
    occursin(BARE_DIV, line) && return ""
    line = replace(line, r"<a href=\"([^\"]*)\"[^>]*>(.*?)</a>" => s"[\2](\1)", r"</?span\b[^>]*>" => "",
                   "&nbsp;" => "\u00a0")
    return replace(line, r"\]\(([^()\s]+)\)" => s -> "](" * rewrite_link(source, s[3:(end - 1)]) * ")")
end

# A link's text that runs over lines, which Julia's Markdown does not take
# for a link, joined into one line.
join_link_texts(text) = replace(text, r"\[((?:[^\[\]\n]|\n(?!\s*\n))*)\]\(" => s -> replace(s, r"\s*\n\s*" => " "))

# Julia's Markdown takes an underscore between letters or digits for
# emphasis, where GitHub's leaves it (DataFrames' column names, say), so
# those are escaped outside code spans, math, link targets and autolinks.
const VERBATIM = r"(`+)[\s\S]*?\1|\$\$[\s\S]*?\$\$|(?<!\\)\$[^$]+?(?<!\\)\$|\]\([^)]*\)|<https?://[^>]*>"
escape_underscores(text) = replace(text, r"(?<=[A-Za-z0-9])_(?=[A-Za-z0-9])" => s"\\_")
function escape_intraword_underscores(text::AbstractString)
    out = IOBuffer()
    from = 1
    for m in eachmatch(VERBATIM, text)
        print(out, escape_underscores(text[from:prevind(text, m.offset)]), m.match)
        from = m.offset + ncodeunits(m.match)
    end
    print(out, escape_underscores(text[from:end]))
    return String(take!(out))
end

# The text between code blocks, paragraph by paragraph: link texts joined and
# underscores escaped, except in indented code blocks (printed output).
function documenter_prose(text::AbstractString)
    out = IOBuffer()
    for m in eachmatch(r"(?:[^\n]*\S[^\n]*(?:\n|$))+|(?:[ \t]*\n)+", text)
        chunk = m.match
        indented = all(l -> isempty(strip(l)) || occursin(r"^(?: {4}|\t)", l), split(chunk, '\n'))
        print(out, indented || isempty(strip(chunk)) ? chunk : escape_intraword_underscores(join_link_texts(chunk)))
    end
    return String(take!(out))
end

# The rendered vignette `source` (relative to vignettes/) as Documenter's
# Markdown, with an edit link to its Quarto document.
function documenter_markdown(source::AbstractString)
    text = read(joinpath(VIGNETTES, source), String)
    text = replace(text, r"<img\s[^>]*?src=\"([^\"]+)\"[^>]*>"s => s"![](\1)",
                   r"<div\b[^>]*>"s => tag -> replace(tag, r"\s*\n\s*" => " "))
    lines = split(text, '\n'; keepempty = true)
    title = popfirst!(lines)
    # The author lines, then Quarto's table of contents.
    while !isempty(lines) && !isempty(strip(first(lines)))
        popfirst!(lines)
    end
    while !isempty(lines) && (isempty(strip(first(lines))) || occursin(r"^\s*- \[.*\]\(#.*\)\s*$", first(lines)))
        popfirst!(lines)
    end
    # The text between code blocks, rewritten line by line, and the code
    # blocks, kept verbatim, with the figures' anchors as raw HTML.
    segments = Pair{Bool, String}[]
    buffer = IOBuffer()
    segment!(code) = (s = String(take!(buffer)); isempty(s) || push!(segments, code => s))
    fence = ""
    for line in lines
        m = match(r"^[ \t]*(`{3,}|~{3,})", line)
        if !isempty(fence)
            print(buffer, line, "\n")
            if m !== nothing && strip(line) == m[1] && first(m[1]) == first(fence)
                fence = ""
                segment!(true)
            end
        elseif m !== nothing
            segment!(false)
            fence = m[1]
            print(buffer, line, "\n")
        elseif (a = match(ANCHORED_DIV, line)) !== nothing
            segment!(false)
            push!(segments, true => "```@raw html\n<div id=\"$(a[1])\"></div>\n```\n")
        else
            print(buffer, documenter_line(source, line * "\n"))
        end
    end
    segment!(!isempty(fence))
    qmd = replace(source, r"\.md$" => ".qmd")
    body = join(code ? s : documenter_prose(s) for (code, s) in segments)
    return "```@meta\nEditURL = \"https://$REPO/blob/main/vignettes/$qmd\"\n```\n\n$title\n\n$body"
end

# Copy the vignettes and their figures into docs/src/tutorials/, and return
# each page's title by its name (NN_name for a vignette, R/NN_name for its
# companion).
function sync_vignettes()
    rm(TUTORIALS; recursive = true, force = true)
    titles = Dict{String, String}()
    for d in filter(is_vignette, readdir(VIGNETTES)), sub in ("", "R")
        source = joinpath(d, sub, d * ".md")
        isfile(joinpath(VIGNETTES, source)) || continue
        page = joinpath(TUTORIALS, tutorial_page(source))
        mkpath(dirname(page))
        text = documenter_markdown(source)
        write(page, text)
        titles[joinpath(sub, d)] = strip(match(r"^# (.+)$"m, text)[1])
        figures = joinpath(VIGNETTES, d, sub, d * "_files")
        isdir(figures) || continue
        for (root, _, files) in walkdir(figures), f in files
            rel = relpath(joinpath(root, f), joinpath(VIGNETTES, d, sub))
            startswith(rel, joinpath(d * "_files", "libs")) && continue  # Quarto's HTML assets
            mkpath(dirname(joinpath(dirname(page), rel)))
            cp(joinpath(root, f), joinpath(dirname(page), rel))
        end
    end
    return titles
end

# The navigation: the overview, then the overview's parts, each with its
# vignettes in the overview's order and their R companions, which are hidden
# from the menu but linked from their vignettes and the overview.
function vignette_navigation(titles::Dict{String, String})
    nav = Any["Overview" => "vignettes.md"]
    listed = String[]
    for line in eachline(joinpath(@__DIR__, "src", "vignettes.md"))
        heading = match(r"^## (.+)$", line)
        if heading !== nothing
            push!(nav, String(heading[1]) => Any[])
            continue
        end
        row = match(r"^\| \[[^]]*\]\(tutorials/(\d\d_\w+)\.md\)", line)
        (row === nothing || length(nav) == 1) && continue
        name = String(row[1])
        push!(listed, name)
        push!(last(nav).second, titles[name] => "tutorials/$name.md")
        haskey(titles, "R/$name") && push!(last(nav).second, hide(titles["R/$name"] => "tutorials/R/$name.md"))
    end
    missing_pages = setdiff(filter(k -> !startswith(k, "R/"), collect(keys(titles))), listed)
    isempty(missing_pages) || error("vignettes missing from docs/src/vignettes.md: $(join(sort(missing_pages), ", "))")
    return nav
end
