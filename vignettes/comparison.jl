# Shared by the Julia vignettes: the short table of their section
# "Comparison with R-INLA", which sets the Julia fits beside R-INLA's, read
# from the results that the R vignette writes (R/results_official.json for
# R-INLA's official build, R/results_fixes.json for the forked build).
using DataFrames, JSON, Printf

# R-INLA's results with one build ("official" or "fixes"), or nothing if the
# R vignette has not run it.
function rinla_results(build::AbstractString)
    path = joinpath("R", "results_$build.json")
    return isfile(path) ? JSON.parsefile(path) : nothing
end

entry(mean, sd) = @sprintf("%.5g (%.4g)", mean, sd)

# "mean (sd)" of the row named `name` of R-INLA's summary table `t`.
function rinla_entry(t, name)
    t === nothing && return "—"
    i = findfirst(==(name), t["name"])
    return i === nothing ? "—" : entry(t["mean"][i], t["sd"][i])
end

# The table as Markdown, so that Quarto renders it as a table in every format.
struct ComparisonTable
    rows::DataFrame
end

function Base.show(io::IO, ::MIME"text/markdown", t::ComparisonTable)
    header = ["", "Julia", "Julia, `INLACompat()`", "R-INLA, official", "R-INLA, forked"]
    body = [collect(String, row) for row in eachrow(t.rows)]
    widths = [maximum(length, [header[k]; getindex.(body, k)]) for k in eachindex(header)]
    println(io, "| ", join(header, " | "), " |")
    println(io, "|", join([(k == 1 ? ":" : "") * "-"^widths[k] * (k == 1 ? "" : ":") for k in eachindex(header)], "|"), "|")
    for row in body
        println(io, "| ", join(row, " | "), " |")
    end
end

Base.show(io::IO, mime::MIME"text/plain", t::ComparisonTable) = show(io, mime, t.rows)

"""
    comparison_table(fit, fit_compat, name)

The posterior means (and sds) of the fixed effects and hyperparameters of
`fit` (default numerics) and `fit_compat` (`INLACompat()`), and their log
marginal likelihoods, beside those of R-INLA's official and forked builds
for the R vignette's fit `name`.
"""
function comparison_table(fit, fit_compat, name::AbstractString)
    official, forked = rinla_results("official"), rinla_results("fixes")
    r(results, part) = results === nothing ? nothing : get(results["fits"][name], part, nothing)
    rows = DataFrame(quantity = String[], julia = String[], compat = String[], official = String[],
                     forked = String[])
    for (part, table, table_compat) in (("fixed", fit.summary_fixed, fit_compat.summary_fixed),
                                        ("hyperpar", fit.summary_hyperpar, fit_compat.summary_hyperpar))
        for (k, name) in enumerate(table.name)
            push!(rows, (name, entry(table.mean[k], table.sd[k]), entry(table_compat.mean[k], table_compat.sd[k]),
                         rinla_entry(r(official, part), name), rinla_entry(r(forked, part), name)))
        end
    end
    mlik(results) = (m = r(results, "mlik")) === nothing ? "—" : @sprintf("%.2f", m["integration"])
    push!(rows, ("log marginal likelihood", @sprintf("%.2f", fit.mlik.integration),
                 @sprintf("%.2f", fit_compat.mlik.integration), mlik(official), mlik(forked)))
    return ComparisonTable(rows)
end
