# Cox proportional hazards through R-INLA's expansion to a Poisson model with
# a piecewise-constant baseline hazard (inla.coxph, family = "coxph").
# Docs: docs/src/guide/family_parity.md.

"""
    CoxPH(; hazard = RW1(), n_intervals = 15, cutpoints = nothing, constr = true, diagonal = nothing,
          strata = nothing)

R-INLA's `family = "coxph"`, for [`SurvivalTime`](@ref) responses: given as
the `family` of [`inla`](@ref), the model is fitted by
[`coxph`](@ref). The options are R-INLA's `control.hazard`: the latent model
of the log baseline hazard (`RW1()`, `RW2()` or `IID()`, with their priors),
the number of intervals or the cut-points themselves, a sum-to-zero
constraint and the `diagonal` added to its precision (default `1e-4` for a
constrained random walk, else 0), and an optional data column `strata` of
strata with separate baseline hazards (replicates of the hazard model).
"""
struct CoxPH
    hazard::AbstractLatentModel
    n_intervals::Int
    cutpoints::Union{Nothing, Vector{Float64}}
    constr::Bool
    diagonal::Union{Nothing, Float64}
    strata::Union{Nothing, Symbol}
end

CoxPH(; hazard::AbstractLatentModel = RW1(), n_intervals::Integer = 15, cutpoints = nothing, constr::Bool = true,
      diagonal = nothing, strata = nothing) =
    CoxPH(hazard, Int(n_intervals), cutpoints === nothing ? nothing : Vector{Float64}(cutpoints), constr,
          diagonal === nothing ? nothing : Float64(diagonal), strata)

# R's seq(0, tmax, length.out = n + 1).
function coxph_cutpoints(tmax::Real, n::Integer)
    by = tmax / n
    return [0.0; [k * by for k in 1:(n - 1)]; Float64(tmax)]
end

# The interval k (1-based) of right-closed intervals (cₖ₋₁, cₖ] holding t, as
# R's cut(); `lowest` also puts t = c₀ in the first interval. `nothing` outside.
function coxph_interval(t, cutpoints; lowest::Bool)
    (lowest ? t >= cutpoints[1] : t > cutpoints[1]) && t <= cutpoints[end] || return nothing
    return max(1, searchsortedfirst(cutpoints, t) - 1)
end

check_coxph_response(response) =
    all(y -> y isa SurvivalTime && y.event in (0, 1), response) ||
        throw(ArgumentError("a Cox model needs SurvivalTime responses with events 0 (censored) or 1 (failure)"))

# Each subject's time: its event time, or its censoring time.
coxph_times(response) = [y.event == 1 ? y.time : y.lower for y in response]

# The Poisson rows of R-INLA's expansion (inla.get.poisson.data.1): for each
# subject, one row per interval it is at risk in, from its truncation time to
# its time, with the subject, the interval, the time at risk in it (`E`) and
# its event (`y`, in the last interval).
function coxph_rows(response::AbstractVector, cutpoints::AbstractVector)
    time = coxph_times(response)
    subject, interval, E, y = Int[], Int[], Float64[], Float64[]
    for (i, r) in enumerate(response)
        last = coxph_interval(time[i], cutpoints; lowest = true)
        last === nothing && throw(DomainError(time[i], "the time is beyond the last cut-point"))
        first = r.truncation > 0 ? coxph_interval(r.truncation, cutpoints; lowest = false) : nothing
        first === nothing && (first = 1)
        first <= last || throw(ArgumentError("truncation after the event time for subject $i"))
        for k in first:last
            start = k == first ? max(r.truncation, cutpoints[k]) : cutpoints[k]
            push!(subject, i)
            push!(interval, k)
            push!(E, k == last ? time[i] - start : cutpoints[k + 1] - start)
            push!(y, k == last ? r.event : 0)
        end
    end
    return (; subject, interval, E, y)
end

# The Poisson rows of recurrent events in calendar time (R-INLA's
# inla.get.poisson.data.2, for inla.surv's `subject`): each subject 1, …, n
# (its rows of `response`) takes every interval, with its number of events
# in it and its time at risk, up to its last time (0 after it).
function coxph_recurrent_rows(response::AbstractVector, subjects::AbstractVector{<:Integer}, cutpoints::AbstractVector)
    time = coxph_times(response)
    K = length(cutpoints) - 1
    widths = diff(cutpoints)
    subject, interval, E, y = Int[], Int[], Float64[], Float64[]
    for i in 1:maximum(subjects)
        rows = findall(==(i), subjects)
        isempty(rows) && throw(ArgumentError("the subjects of recurrent events must be numbered 1, 2, …, n"))
        counts = zeros(K)
        for r in rows
            k = coxph_interval(time[r], cutpoints; lowest = false)
            k === nothing || (counts[k] += response[r].event)
        end
        tmax = maximum(time[rows])
        last = coxph_interval(tmax, cutpoints; lowest = true)
        last === nothing && throw(DomainError(tmax, "the time is beyond the last cut-point"))
        for k in 1:K
            push!(subject, i)
            push!(interval, k)
            push!(E, k < last ? widths[k] : k == last ? tmax - cutpoints[last] : 0.0)
            push!(y, counts[k])
        end
    end
    return (; subject, interval, E, y)
end

"""
    coxph_expansion(formula, data, family::CoxPH = CoxPH())

R-INLA's `inla.coxph`: the Poisson model equivalent to a Cox model with a
piecewise-constant baseline hazard. Each subject (a row of `data` whose
response, the left-hand side of `formula`, is a [`SurvivalTime`](@ref) with
event 1 or 0) contributes one row per interval it is at risk in, from its
truncation time to its event or censoring time, with exposure `E..coxph` the
time at risk in the interval and response `y..coxph` its event indicator in
the last interval; the other columns of `data` are repeated, and
`baseline.hazard` is the left end of the interval. The cut-points are
`family.cutpoints` or `n_intervals` equal intervals up to the largest time.

`formula` is a StatsModels formula, whose response is a column of `data`,
or R-INLA's formula of [`@inlaformula`](@ref), whose response may be an
expression such as `SurvivalTime(time, event)` and whose `f()` terms come
before the baseline hazard's in `random`.

Returns `(formula, data, random, cutpoints, subject)`: the Poisson model's
formula (response `y..coxph`), its data, the `f()` terms (the baseline
hazard's last) and the subject of each row.

R-INLA uses the exposure `t - cₖ₋₁` when a subject's truncation time and
event time fall in the same interval `k`; here it is `t - truncation`.
"""
function coxph_expansion(formula::StatsModels.FormulaTerm, data, family::CoxPH = CoxPH())
    table = Tables.columntable(data)
    response = getproperty(table, formula.lhs.sym)
    check_coxph_response(response)
    cutpoints = family.cutpoints === nothing ? coxph_cutpoints(maximum(coxph_times(response)), family.n_intervals) :
        family.cutpoints
    (; subject, interval, E, y) = coxph_rows(response, cutpoints)
    expanded = DataFrame(Dict(name => collect(getproperty(table, name))[subject] for name in keys(table)
                              if name != formula.lhs.sym))
    expanded[!, Symbol("y..coxph")] = y
    expanded[!, Symbol("E..coxph")] = E
    expanded[!, Symbol("expand..coxph")] = subject
    expanded[!, Symbol("baseline.hazard")] = cutpoints[interval]
    expanded[!, Symbol("baseline.hazard.idx")] = interval
    diagonal = something(family.diagonal, family.constr && family.hazard isa RandomWalk ? 1e-4 : 0.0)
    replicate = family.strata === nothing ? nothing : Symbol("baseline.hazard.strata")
    if replicate !== nothing
        levels = sort(unique(getproperty(table, family.strata)))
        codes = Dict(v => k for (k, v) in enumerate(levels))
        expanded[!, replicate] = [codes[v] for v in getproperty(table, family.strata)[subject]]
    end
    hazard = RandomTerm(Symbol("baseline.hazard"), family.hazard; values = cutpoints, constr = family.constr,
                        diagonal = diagonal, replicate = replicate)
    poisson_formula = StatsModels.FormulaTerm(StatsModels.Term(Symbol("y..coxph")), formula.rhs)
    return (formula = poisson_formula, data = expanded, random = [hazard], cutpoints = cutpoints, subject = subject)
end

"""
    coxph(formula, data, family::CoxPH = CoxPH(); random = RandomTerm[], offset = nothing, weights = nothing, kwargs...)

Fit a Cox proportional-hazards model as R-INLA does: the Poisson model of
[`coxph_expansion`](@ref) with exposure `E..coxph`, the `f()` terms `random`
and the baseline hazard, by [`inla`](@ref) (which `kwargs` go to). `offset`
and `weights` per subject (columns or vectors) are repeated over each
subject's rows. Also reached by `inla(...; family = CoxPH())`.
"""
function coxph(formula::StatsModels.FormulaTerm, data, family::CoxPH = CoxPH(); random::AbstractVector = RandomTerm[],
               offset = nothing, weights = nothing, kwargs...)
    m = coxph_expansion(formula, data, family)
    n = length(Tables.getcolumn(Tables.columntable(data), formula.lhs.sym))
    expand(x) = x isa AbstractVector ? (length(x) == n ? x[m.subject] :
                                        throw(DimensionMismatch("give one value per subject"))) : x
    return inla(m.formula, m.data; random = [collect(random); m.random], family = Poisson(), E = Symbol("E..coxph"),
                offset = expand(offset), weights = expand(weights), kwargs...)
end
