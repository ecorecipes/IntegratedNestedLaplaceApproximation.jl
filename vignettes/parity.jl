# Shared by the Julia vignettes: R-INLA's results (written by the R
# companion to R/results_<reference>.json) and tables comparing them with the
# Julia fits.
using DataFrames, JSON, Printf
# INLACompat reproduces R-INLA only with the companion package, which brings
# R-INLA's GPL-licensed numerics; without it INLACompat() refuses to run.
using INLACompatGPL: INLACompatGPL

# R-INLA's results with the builds `reference`: "fixes" (R-INLA, fmesher and
# inlabru with the fixes of the bugs that the package fixes, which INLACompat
# follows) or "official" (the builds users have); see README.md.
r_results(reference = "fixes") =
    JSON.parse(read(joinpath("R", "results_$reference.json"), String); dicttype = JSON.Object{Symbol, Any})

const SUMMARY_COLUMNS = ("mean", "sd", "0.025quant", "0.5quant", "0.975quant")

# The mean and standard deviation of `x` as R computes them for `scale()`
# (`colMeans` and `sd`): the mean as a sum divided by n; the variance in two
# passes about R's `mean`, a sum divided by n corrected by the mean of the
# deviations. Statistics.mean and std round differently, in the last bits,
# which matters for INLACompat's parity with R-INLA (see vignette 18).
function r_mean_sd(x::AbstractVector{<:Real})
    x = Float64.(x)
    n = length(x)
    s = 0.0
    for v in x
        s += v
    end
    m = s / n
    t = 0.0
    for v in x
        t += v - m
    end
    mean_r = m + t / n
    ss = 0.0
    for v in x
        ss += (v - mean_r)^2
    end
    return (mean = m, sd = sqrt(ss / (n - 1)))
end

# R's numbers, with NA (null in JSON) as NaN; strings are parsed.
numbers(v) = [x === nothing ? NaN : x isa AbstractString ? something(tryparse(Float64, x), NaN) : Float64(x) for x in v]
# The largest value, ignoring missing values (e.g. prediction rows) and NaN.
nanmaximum(x) = maximum(v for v in x if !ismissing(v) && !isnan(v))

# The largest difference `op(a, b)` between ours (`a`, missing for rows
# without a value) and R's (`b`): positions where both are NaN agree; where
# only one is, the result is NaN (one side reports a value the other leaves
# undefined, as R-INLA's PIT values without a distribution function).
function paired_maximum(op, a, b)
    d = 0.0
    for (x, y) in zip(a, b)
        x = ismissing(x) ? NaN : Float64(x)
        isnan(x) && isnan(y) && continue
        (isnan(x) || isnan(y)) && return NaN
        d = max(d, op(x, y))
    end
    return d
end

# A difference as the tables show it: 0 for none (bit for bit), NaN where
# one side has no value.
format_difference(x::Real) = iszero(x) ? "0" : isnan(x) ? "NaN" : @sprintf("%.1e", x)
format_difference(x) = string(x)

# The rows of R-INLA's table matching ours: by name where both sides use the
# same names (e.g. the fixed effects of an inlabru model), else in order.
function matching_rows(ours::DataFrame, r)
    hasproperty(ours, :name) && haskey(r, :name) || return eachindex(r[:sd])
    names = String.(r[:name])
    Set(names) == Set(ours.name) || return eachindex(names)
    return [findfirst(==(n), names) for n in ours.name]
end

# The largest difference between a Julia summary table and R-INLA's, in
# units of R-INLA's posterior standard deviation.
function sd_units(ours::DataFrame, r)
    k = matching_rows(ours, r)
    sd = Float64.(r[:sd])[k]
    return maximum(maximum(abs.(ours[!, c] .- Float64.(r[Symbol(c)])[k]) ./ sd) for c in SUMMARY_COLUMNS)
end

# R-INLA's and our posterior means and standard deviations side by side.
function side_by_side(ours::DataFrame, r)
    k = matching_rows(ours, r)
    return DataFrame("name" => ours.name, "R mean" => Float64.(r[:mean])[k], "Julia mean" => ours.mean,
                     "R sd" => Float64.(r[:sd])[k], "Julia sd" => ours.sd)
end

# Whether R-INLA's summary table `t` has rows (a model may have no fixed effects).
has_rows(t) = haskey(t, :sd) && !isempty(t[:sd])

# The largest differences of the Julia fits (the keyword arguments, e.g.
# `INLACompat = fit_compat, Exact = fit`) from R-INLA's results: `r`, those
# of R-INLA, fmesher and inlabru with the fixes of the bugs that the package
# fixes, for every fit, and `official`, those of the official builds, for
# the INLACompat fit (the column "INLACompat vs official"; `official_fit`, if
# given, is compared there instead, e.g. a fit with the official builds'
# inputs). Summaries in
# units of R-INLA's posterior sd (their means, sds and quantiles: the modes
# are left out), the marginal likelihood, DIC, WAIC and PIT values as
# absolute differences, and CPO values relative to R-INLA's. The table keeps
# its columns' fits and results, for `add_row!`.
function parity(r, official = nothing; official_fit = nothing, fits...)
    rows = Pair{String, Function}[]
    has_rows(r.summary_fixed) &&
        push!(rows, "Fixed effects (sd)" => (f, rr) -> sd_units(f.summary_fixed, rr.summary_fixed))
    haskey(r, :summary_hyperpar) && has_rows(r.summary_hyperpar) &&
        push!(rows, "Hyperparameters (sd)" => (f, rr) -> sd_units(f.summary_hyperpar, rr.summary_hyperpar))
    for name in keys(r.summary_random)
        push!(rows, "Random effect $name (sd)" =>
                    (f, rr) -> sd_units(f.summary_random[String(name)], rr.summary_random[name]))
    end
    haskey(r, :summary_fitted_values) &&
        push!(rows, "Fitted values (sd)" => (f, rr) -> sd_units(f.summary_fitted_values, rr.summary_fitted_values))
    push!(rows, "Log marginal likelihood" => (f, rr) -> abs(f.mlik.integration - rr.mlik.integration))
    haskey(r, :dic) && push!(rows, "DIC" => (f, rr) -> abs(f.dic.dic - rr.dic.dic))
    haskey(r, :waic) && push!(rows, "WAIC" => (f, rr) -> abs(f.waic.waic - rr.waic.waic))
    if haskey(r, :cpo)
        push!(rows, "CPO (relative)" =>
                    (f, rr) -> paired_maximum((x, y) -> abs(x / y - 1), f.cpo.cpo, numbers(rr.cpo.cpo)))
        push!(rows, "PIT" => (f, rr) -> paired_maximum((x, y) -> abs(x - y), f.cpo.pit, numbers(rr.cpo.pit)))
    end
    table = parity_table(r, official; official_fit, fits...)
    for (label, difference) in rows
        add_row!(table, label, difference)
    end
    return table
end

# An empty parity table with the columns that `parity` gives these
# arguments, for tables of other rows (`add_row!`).
function parity_table(r, official = nothing; official_fit = nothing, fits...)
    columns = Tuple{String, Any, Any}[]
    for (label, fit) in pairs(fits)
        push!(columns, (String(label), fit, r))
        label === :INLACompat && official !== nothing &&
            push!(columns, ("INLACompat vs official", something(official_fit, fit), official))
    end
    table = DataFrame(["Largest difference" => String[]; [header => String[] for (header, _, _) in columns]])
    metadata!(table, "parity_columns", columns; style = :note)   # :note survives push!
    return table
end

# A row of a parity table: `difference(fit, rr)` for each of its columns'
# fit and R-INLA results (`format` writes it).
function add_row!(table::DataFrame, label, difference::Function; format = format_difference)
    push!(table, [label; [format(difference(fit, rr)) for (_, fit, rr) in metadata(table, "parity_columns")]])
    return table
end
