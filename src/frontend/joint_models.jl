# Joint models of longitudinal markers and times to events, competing risks,
# multi-state and joint frailty models: the expanded latent Gaussian model of
# R's INLAjoint (Rustand, van Niekerk, Krainski, Rue and Proust-Lima 2024,
# Biostatistics 25(2), 429–448; van Niekerk, Bakka and Rue 2021, Statistical
# Modelling 21(1–2), 56–71), built from the package's
# parts: several likelihoods, `Copy`, `IIDKD`, the Cox expansion and the
# survival families. INLAjoint is GPL-3: this follows the papers and its
# documentation, and the layout of the expanded model that INLAjoint's
# `joint(..., run = FALSE)` returns, observed by running it (the goldens of
# test/reference/R/joint_models.R).
# Docs: docs/src/guide/joint_models.md.

"""
    Longitudinal(formula, data; family = Normal(), Ntrials = nothing)

A longitudinal submodel of a [`JointModel`](@ref): a mixed model of a marker
measured repeatedly on the subjects, the rows of `data`. `formula` has the
marker as its response, fixed effects, and the random effects of the
subject in lme4's notation, `(1 + time | id)` (StatsModels' `@formula`;
functions of time such as `f1(time)` may appear in both, as Julia
functions). `family` is any family that [`inla`](@ref) takes, e.g. `Normal()`,
`Poisson()`, `LogNormal`, `CumulativeOrdinal` or
`Likelihood(Binomial; link = ProbitLink())`; a marker whose responses are
[`SurvivalTime`](@ref)s takes its family's survival version (a censored
marker, `LogNormal` for R-INLA's `lognormalsurv`). `Ntrials` gives the
trials of a binomial marker: a column of `data` or a number.
"""
struct Longitudinal
    formula::StatsModels.FormulaTerm
    data::Any
    family::Any
    Ntrials::Any
end

Longitudinal(formula::StatsModels.FormulaTerm, data; family = Normal(), Ntrials = nothing) =
    Longitudinal(formula, data, family, Ntrials)

"""
    TimeToEvent(formula, data; baseline = :rw1, subject = nothing)

A time-to-event submodel of a [`JointModel`](@ref): a proportional-hazards
model of the hazard of an event, `formula` on the rows of `data`. Its
response is a column of [`SurvivalTime`](@ref)s, right-censored (event 0) or
not (1), possibly left-truncated (for the later transitions of a
multi-state model); its right-hand side may hold a frailty of a group,
`(1 | group)`, a Gaussian effect on the log hazard.

`baseline` is the baseline hazard:

* `:rw1` or `:rw2`, a random walk of the log hazard over the intervals of
  the Cox expansion ([`coxph_expansion`](@ref)), each row of `data` taking a
  Poisson row per interval it is at risk in;
* `:exponential` or `:weibull`, parametric (R-INLA's `exponentialsurv` and
  `weibullsurv`, variant 0), with an intercept.

`subject` names the column of the subjects of recurrent events, several
rows of `data` per subject with their times in calendar time, as R-INLA's
`inla.surv(time, event, subject = id)`: the events of a subject are counted
per interval (with `:rw1` or `:rw2`).
"""
struct TimeToEvent
    formula::StatsModels.FormulaTerm
    data::Any
    baseline::Symbol
    subject::Union{Nothing, Symbol}
end

function TimeToEvent(formula::StatsModels.FormulaTerm, data; baseline::Symbol = :rw1,
                     subject::Union{Nothing, Symbol, AbstractString} = nothing)
    baseline in (:rw1, :rw2, :exponential, :weibull) ||
        throw(ArgumentError("the baseline hazard is :rw1, :rw2, :exponential or :weibull, not :$baseline"))
    subject === nothing || baseline in (:rw1, :rw2) ||
        throw(ArgumentError("recurrent events (`subject`) need a random-walk baseline, :rw1 or :rw2"))
    return TimeToEvent(formula, data, baseline, subject === nothing ? nothing : Symbol(subject))
end

"""
    JointModel(submodels...; id = nothing, time = nothing, association = nothing, frailty_association = false,
               correlated_markers = false, correlated_effects = true, intervals = 15, cutpoints = nothing,
               priors = (;))

A joint model of [`Longitudinal`](@ref) markers and [`TimeToEvent`](@ref) times
to events, the functionality of R's INLAjoint (`joint()`; Rustand et al.
2024): its submodels share random effects, and the latent Gaussian model
that INLA fits is built as INLAjoint builds it, so that `inla(model)` (see
[`inla`](@ref)) fits INLAjoint's model, under [`INLACompat`](@ref) as R-INLA
does. Time-to-event submodels alone give competing risks (several events on the
same data), multi-state models (one per transition, later transitions
left-truncated) and joint frailty models; longitudinal submodels alone give
multivariate mixed models.

`id` names the subjects' column, in every submodel's data (the subjects are
numbered in the order of their sorted ids, and each data set is sorted by
id); `time` names the time column of the longitudinal data, and the
longitudinal formulas' functions of time are functions of it.

The markers' random effects: each marker's `(effects | id)` are correlated
(an [`IIDKD`](@ref) of their number, or an [`IID`](@ref) for one effect;
`correlated_effects = false` makes them independent, or a vector of `Bool`
per group), and with `correlated_markers = true` all markers' effects form
one correlated group (INLAjoint's `corLong`).

`association` links the markers (rows) to the events (columns): a matrix of
`Symbol`s, a vector over the markers for one event (or over the events for
one marker), or a `Symbol` for one marker and one event (INLAjoint's
`assoc`):

* `:SRE_ind`: each random effect of the marker, scaled, in the log hazard;
* `:SRE`: the marker's random part at the time, `bᵢ₀ + bᵢ₁ t` (scaled);
* `:CV`: the marker's current value, its linear predictor at the time;
* `:CS`: its current slope, the derivative of the linear predictor in time;
* `:CV_CS`: both; `:none` (or `nothing`): no link.

The time-dependent associations take the linear predictor at the middle of
each interval of the event's Cox expansion (with a parametric baseline the
event's likelihood is split into these intervals, each left-truncated); the
linear predictor at those times enters through Gaussian pseudo-observations
of a fixed large precision (`exp(12)`) and an [`IID`](@ref) of fixed small
precision (`exp(-6)`), whose [`Copy`](@ref) the hazard takes with a free
scale, as INLAjoint does. Covariates other than time are taken from the
event's data, or else from the marker's data, where they must be constant
within each subject; functions of time are differentiated exactly (by
ForwardDiff; INLAjoint differentiates them numerically).

`frailty_association = true` shares the frailty `(1 | group)` of the first
survival submodel that has one, scaled, in the later survival submodels
(INLAjoint's `assocSurv`), or a vector of `Bool` over those later submodels.

The random-walk baselines and the time-dependent associations take
`intervals` equal intervals from 0 to each event's largest time, or the
`cutpoints` given for all.

`priors` changes INLAjoint's priors (its `control`), a `NamedTuple` of any
of:

* `fixed = (mean = 0, prec = 0.01, mean_intercept = 0, prec_intercept = 0.01)`:
  the fixed effects', the intercepts' for the intercept of each submodel;
* `association = GaussianPrior(0, 0.01)`: the scale of `:SRE`, `:CV` and
  `:CS`;
* `sre_ind = GaussianPrior(0, 1)`: the scale of `:SRE_ind` and of a shared
  frailty;
* `random = (r = nothing, R = 1)`: the Wishart prior of correlated random
  effects (`r = nothing`, the number of effects plus 1);
* `frailty = LogGamma(4, 1)`: the frailties' precision;
* `baseline = PCPrecision(0.5, 0.01)`: the random-walk baselines'
  precision (initial value 3);
* `association_initial = 0.1`: the scales' initial value.

The expanded model is in the fields `formula`, `data` (with the response
matrix `Yjoint`, one column per likelihood), `random`, `family`, `E`,
`Ntrials`, `control_fixed` and `selection`, as INLAjoint's `run = FALSE`
returns R-INLA's arguments; the summaries name the fixed effects as
INLAjoint does, `trt_L1` for the first marker's `trt` and `trt_S1` for the
first event's, and the terms `IDIntercept_L1`, `baseline1.hazard`,
`CV_L1_S1`, … .

```julia
L.time = ...; S.event = SurvivalTime.(S.years, S.status)
model = JointModel(Longitudinal(@formula(y ~ time * trt + (1 + time | id)), L),
                   TimeToEvent(@formula(event ~ trt), S); id = :id, time = :time, association = :CV)
fit = inla(model)
```
"""
struct JointModel
    longitudinal::Vector{Longitudinal}
    survival::Vector{TimeToEvent}
    association::Matrix{Symbol}
    id::Union{Nothing, Symbol}
    time::Union{Nothing, Symbol}
    formula::StatsModels.FormulaTerm
    data::NamedTuple
    random::Vector{RandomTerm}
    family::Vector{Any}
    E::Union{Nothing, Vector{Float64}}
    Ntrials::Union{Nothing, Vector{Float64}}
    control_fixed::NamedTuple
    selection::Vector{Pair{String, Any}}
    cutpoints::Vector{Union{Nothing, Vector{Float64}}}
    parts::NamedTuple
end

const JOINT_PRIORS = (fixed = (mean = 0.0, prec = 0.01, mean_intercept = 0.0, prec_intercept = 0.01),
                      association = GaussianPrior(0.0, 0.01), sre_ind = GaussianPrior(0.0, 1.0),
                      random = (r = nothing, R = 1.0), frailty = LogGamma(4.0, 1.0),
                      baseline = PCPrecision(0.5, 0.01), association_initial = 0.1)

# The kinds of association, and the letters of their pseudo-observations'
# terms (INLAjoint's uv1, us1, usre1).
const JOINT_ASSOCIATIONS = (:none, :SRE_ind, :SRE, :CV, :CS, :CV_CS)
const JOINT_SHARED_TAGS = (CV = "v", CS = "s", SRE = "sre")

# ---------------------------------------------------------------------------
# Formulas: lme4's random effects, R's names.

is_random_effect(t) = t isa StatsModels.FunctionTerm{typeof(|)}

formula_terms(f::StatsModels.FormulaTerm) = collect(StatsModels.AbstractTerm, f.rhs isa Tuple ? f.rhs : (f.rhs,))

# One random effect of `(effects | group)`: its name (INLAjoint's: "Intercept",
# "time", "f1time"), its variables, and the function of the data giving its
# weights.
struct RandomEffect
    name::String
    vars::Vector{Symbol}
    f::Any
end

effect_weights(e::RandomEffect, table, n::Integer) =
    e.f === nothing ? (isempty(e.vars) ? ones(n) : Float64.(getproperty(table, only(e.vars)))) :
    Float64.(e.f.((getproperty(table, v) for v in e.vars)...))

# The random effects and the grouping column of lme4's `(effects | group)`;
# as in lme4, an intercept unless `0 +` or `-1 +`.
function random_effects(t)
    effects, group = t.args
    group isa StatsModels.Term || throw(ArgumentError("random effects are grouped by a column: `(1 | id)`, not $(t.exorig)"))
    parts = effects isa StatsModels.FunctionTerm{typeof(+)} ? collect(effects.args) : [effects]
    intercept = true
    list = RandomEffect[]
    for e in parts
        if e isa StatsModels.ConstantTerm
            e.n in (-1, 0, 1) || throw(ArgumentError("a constant in random effects must be 1, 0 or -1, not $(e.n)"))
            intercept = e.n == 1
        elseif e isa StatsModels.Term
            push!(list, RandomEffect(string(e.sym), [e.sym], nothing))
        elseif e isa StatsModels.FunctionTerm
            all(a -> a isa StatsModels.Term, e.args) ||
                throw(ArgumentError("a function in random effects takes columns, not $(e.exorig)"))
            vars = [a.sym for a in e.args]
            push!(list, RandomEffect(string(nameof(e.f), join(vars)), vars, e.f))
        else
            throw(ArgumentError("unsupported random effect $(e)"))
        end
    end
    intercept && pushfirst!(list, RandomEffect("Intercept", Symbol[], nothing))
    isempty(list) && throw(ArgumentError("no random effects in $(t.exorig)"))
    return list, group.sym
end

# The fixed and random parts of a submodel's formula (at most one grouping).
function split_formula(f::StatsModels.FormulaTerm)
    terms = formula_terms(f)
    grouped = filter(is_random_effect, terms)
    length(grouped) <= 1 || throw(ArgumentError("a submodel takes the random effects of one grouping"))
    effects, group = isempty(grouped) ? (RandomEffect[], nothing) : random_effects(only(grouped))
    return filter(!is_random_effect, terms), effects, group
end

# INLAjoint's names of R's model.matrix columns: "Intercept", "time.X.trt",
# "f1time", with the submodel's suffix.
joint_name(name::AbstractString, suffix::AbstractString) =
    replace(name == "(Intercept)" ? "Intercept" : name, ":" => ".X.", "(" => "", ")" => "") * suffix

# The fixed effects of a submodel as R's model.matrix codes them, with R's
# intercept rules: the StatsModels terms (to evaluate at other data), the
# matrix and R's names of its columns.
function joint_fixed_design(terms::AbstractVector, table)
    n = length(first(values(table)))
    rhs = r_intercept(collect(StatsModels.AbstractTerm, terms))
    if length(rhs) == 1                 # an intercept or nothing
        intercept = rhs[1] isa StatsModels.InterceptTerm{true}
        return StatsModels.MatrixTerm((rhs[1],)), intercept ? ones(n, 1) : zeros(n, 0),
               intercept ? ["(Intercept)"] : String[]
    end
    f = StatsModels.FormulaTerm(StatsModels.Term(Symbol("(rows)")), Tuple(rhs))
    vars = StatsModels.termvars(f.rhs)
    covariates = merge((var"(rows)" = 1:n,), table, (; (k => missing_as_zero(getproperty(table, k)) for k in vars)...))
    hints = contrast_hints(nothing, ExactNumerics(), covariates, vars)
    applied = StatsModels.apply_schema(f, StatsModels.schema(f, covariates, hints), StatsModels.StatisticalModel).rhs
    X = Float64.(coalesce.(StatsModels.modelcols(applied, covariates), 0.0))
    names = StatsModels.coefnames(applied)
    return applied, reshape(X, n, :), String[r_coefname(c) for c in (names isa AbstractString ? [names] : names)]
end

# Whether each column of a fixed design depends on `time`.
function time_columns(applied, time::Symbol)
    terms = applied isa StatsModels.MatrixTerm ? applied.terms : (applied,)
    return reduce(vcat, [fill(time in StatsModels.termvars(t), StatsModels.width(t)) for t in terms]; init = Bool[])
end

# ---------------------------------------------------------------------------
# Data: columns of the expanded model, missing outside their rows.

mutable struct JointColumns
    n::Int
    columns::Vector{Pair{Symbol, Vector{Union{Missing, Float64}}}}
end
JointColumns() = JointColumns(0, Pair{Symbol, Vector{Union{Missing, Float64}}}[])

# Append a block of `n` rows with the given columns (vectors of length n);
# the block's other columns, and the earlier rows of its new columns, are
# missing.
function add_rows!(c::JointColumns, n::Integer, block::AbstractVector{<:Pair})
    names = Dict(first(p) => k for (k, p) in enumerate(c.columns))
    seen = Set{Symbol}()
    for (name, v) in block
        length(v) == n || throw(DimensionMismatch("column $name has $(length(v)) rows, the block $n"))
        name in seen && throw(ArgumentError("column $name given twice"))
        push!(seen, name)
        k = get(names, name, nothing)
        if k === nothing
            push!(c.columns, name => Vector{Union{Missing, Float64}}(missing, c.n))
            k = length(c.columns)
            names[name] = k
        end
        append!(last(c.columns[k]), v)
    end
    for (name, col) in c.columns
        name in seen || append!(col, fill(missing, n))
    end
    c.n += n
    return c
end

# ---------------------------------------------------------------------------
# Submodels.

# The rows of a data set sorted by id (stably), as a column table.
function sorted_table(data, id::Union{Nothing, Symbol})
    table = Tables.columntable(data)
    (id === nothing || !hasproperty(table, id)) && return table
    p = sortperm(collect(getproperty(table, id)); alg = Base.Sort.DEFAULT_STABLE)
    return map(v -> collect(v)[p], table)
end

struct MarkerPart
    k::Int
    table::NamedTuple
    response::Vector{Any}
    applied::Any
    X::Matrix{Float64}
    names::Vector{String}
    effects::Vector{RandomEffect}
    W::Matrix{Float64}
    subject::Vector{Int}
    likelihood::AbstractLikelihood
    Ntrials::Any
end

struct EventPart
    m::Int
    table::NamedTuple
    response::Vector{SurvivalTime}
    X::Matrix{Float64}
    names::Vector{String}
    frailty::Union{Nothing, Symbol}
    subject::Vector{Int}
    applied::Any
    add_intercept::Bool
    keep::Vector{Bool}
end

# A submodel's likelihood, as inla() sets it up for its responses.
function joint_likelihood(f, y::AbstractVector, auxkeys)
    observed = [v for v in y if !ismissing(v)]
    f isa AbstractLikelihood && return likelihood_for_data(f, observed, auxkeys)
    family = front_end_family(f; survival = any(v -> v isa SurvivalTime, observed))
    return Likelihood(family_for_data(family, observed, auxkeys); cure = cure_count(observed))
end

function marker_part(k::Int, L::Longitudinal, id::Union{Nothing, Symbol}, subjects::Dict)
    id === nothing && throw(ArgumentError("longitudinal submodels need the subjects' column `id`"))
    table = sorted_table(L.data, id)
    fixed, effects, group = split_formula(L.formula)
    group === nothing || group == id ||
        throw(ArgumentError("the random effects of marker $k are grouped by `$group`, not by the subjects' `$id`"))
    n = length(getproperty(table, id))
    applied, X, names = joint_fixed_design(fixed, table)
    W = isempty(effects) ? zeros(n, 0) : reduce(hcat, [effect_weights(e, table, n) for e in effects])
    response = collect(Any, getproperty(table, L.formula.lhs.sym))
    auxkeys = L.Ntrials === nothing ? () : (:Ntrials,)
    ℓ = joint_likelihood(L.family, response, (:E, auxkeys...))
    subject = [subjects[v] for v in getproperty(table, id)]
    return MarkerPart(k, table, response, applied, X, names, effects, reshape(W, n, :), subject, ℓ, L.Ntrials)
end

function event_part(m::Int, S::TimeToEvent, id::Union{Nothing, Symbol}, subjects::Dict)
    table = sorted_table(S.data, id)
    fixed, effects, group = split_formula(S.formula)
    (isempty(effects) || (length(effects) == 1 && only(effects).name == "Intercept")) ||
        throw(ArgumentError("a survival submodel's frailty is a random intercept, `(1 | group)`"))
    response = getproperty(table, S.formula.lhs.sym)
    check_coxph_response(response)
    applied, X, names = joint_fixed_design(fixed, table)
    # A random-walk baseline replaces the intercept; a parametric one needs it.
    add_intercept = !(S.baseline in (:rw1, :rw2)) && !("(Intercept)" in names)
    if add_intercept
        X, names = [ones(size(X, 1)) X], ["(Intercept)"; names]
    end
    keep = S.baseline in (:rw1, :rw2) ? names .!= "(Intercept)" : trues(length(names))
    subject = id === nothing || !hasproperty(table, id) ? Int[] : [subjects[v] for v in getproperty(table, id)]
    return EventPart(m, table, Vector{SurvivalTime}(response), X[:, keep], names[keep], group, subject, applied,
                     add_intercept, keep)
end

# The fixed design of a submodel at the rows of `table`, missing values as 0.
function joint_design(applied, table)
    n = length(first(values(table)))
    return reshape(Float64.(coalesce.(StatsModels.modelcols(applied, table), 0.0)), n, :)
end

# An event's fixed design at the rows of `table`, its columns as in the model.
function event_design(e::EventPart, table)
    X = joint_design(e.applied, table)
    e.add_intercept && (X = [ones(size(X, 1)) X])
    return X[:, e.keep]
end

# ---------------------------------------------------------------------------
# The builder.

function association_matrix(association, K::Int, M::Int)
    A = association === nothing ? fill(:none, K, M) :
        association isa Union{Symbol, AbstractString} ? fill(Symbol(association), 1, 1) :
        association isa AbstractVector ? reshape(Symbol.(something.(association, :none)), :, 1) :
        Symbol.(something.(association, :none))
    if association isa AbstractVector && K == 1 && M == length(association) && M > 1
        A = permutedims(A)          # one marker: a vector over the events
    end
    size(A) == (K, M) || (association === nothing && (K == 0 || M == 0)) ||
        throw(DimensionMismatch("the associations form a $(size(A, 1)) × $(size(A, 2)) matrix; " *
                                "the model has $K markers and $M events"))
    A = size(A) == (K, M) ? A : fill(:none, K, M)
    for a in A
        a in JOINT_ASSOCIATIONS || throw(ArgumentError("unknown association :$a; use one of $(JOINT_ASSOCIATIONS)"))
    end
    return A
end

association_kinds(a::Symbol) = a === :CV_CS ? (:CV, :CS) : a in (:CV, :CS, :SRE) ? (a,) : ()

function JointModel(submodels::Union{Longitudinal, TimeToEvent}...; id = nothing, time = nothing, association = nothing,
                    frailty_association = false, correlated_markers::Bool = false, correlated_effects = true,
                    intervals::Integer = 15, cutpoints = nothing, priors::NamedTuple = (;))
    isempty(submodels) && throw(ArgumentError("a joint model needs at least one submodel"))
    unknown = setdiff(keys(priors), keys(JOINT_PRIORS))
    isempty(unknown) || throw(ArgumentError("unknown priors $(Tuple(unknown)); they are $(keys(JOINT_PRIORS))"))
    p = merge(JOINT_PRIORS, priors)
    p = merge(p, (fixed = merge(JOINT_PRIORS.fixed, p.fixed), random = merge(JOINT_PRIORS.random, p.random)))
    longitudinal = Longitudinal[s for s in submodels if s isa Longitudinal]
    survival = TimeToEvent[s for s in submodels if s isa TimeToEvent]
    K, M = length(longitudinal), length(survival)
    idcol = id === nothing ? nothing : Symbol(id)
    timecol = time === nothing ? nothing : Symbol(time)
    A = association_matrix(association, K, M)
    common = cutpoints === nothing ? nothing : Vector{Float64}(cutpoints)

    # The subjects: their sorted ids across all submodels, numbered 1, 2, ….
    ids = Any[]
    for s in submodels
        t = Tables.columntable(s.data)
        idcol !== nothing && hasproperty(t, idcol) && append!(ids, getproperty(t, idcol))
    end
    subjects = Dict(v => i for (i, v) in enumerate(sort(unique(ids))))
    nsub = length(subjects)

    markers = [marker_part(k, L, idcol, subjects) for (k, L) in enumerate(longitudinal)]
    events = [event_part(m, S, idcol, subjects) for (m, S) in enumerate(survival)]
    any(a -> a !== :none, A) && (idcol === nothing || any(e -> isempty(e.subject), events)) &&
        throw(ArgumentError("associations need the subjects' column `id` in every survival submodel's data"))
    any(a -> !isempty(association_kinds(a)), A) && timecol === nothing &&
        throw(ArgumentError("time-dependent associations need the longitudinal time column `time`"))

    # The events' Cox expansions: their cut-points and rows (subject's row of
    # the event's data, interval, exposure, count).
    expanded = map(enumerate(survival)) do (m, S)
        td = any(a -> !isempty(association_kinds(a)), A[:, m])
        (S.baseline in (:rw1, :rw2) || td) || return nothing
        e = events[m]
        cuts = something(common, coxph_cutpoints(maximum(coxph_times(e.response)), intervals))
        rows = if S.subject === nothing
            coxph_rows(e.response, cuts)
        else
            visits = getproperty(e.table, S.subject)
            numbers = Dict(v => i for (i, v) in enumerate(sort(unique(visits))))
            coxph_recurrent_rows(e.response, [numbers[v] for v in visits], cuts)
        end
        return (cutpoints = Vector{Float64}(cuts), rows...)
    end
    # The data row of each expanded row (for recurrent events, a subject's
    # first row, as inla.coxph takes its covariates).
    data_rows = map(enumerate(survival)) do (m, S)
        x = expanded[m]
        x === nothing && return collect(1:length(events[m].response))
        S.subject === nothing && return x.subject
        visits = getproperty(events[m].table, S.subject)
        first_row = Dict{Any, Int}()
        for (r, v) in enumerate(visits)
            haskey(first_row, v) || (first_row[v] = r)
        end
        keys_sorted = sort(collect(keys(first_row)))
        return [first_row[keys_sorted[s]] for s in x.subject]
    end

    data = JointColumns()
    responses = Vector{Any}[]          # per likelihood, (rows, values)
    families = Any[]
    E = Union{Missing, Float64}[]
    Ntrials = Union{Missing, Float64}[]
    fixed_order = String[]
    terms_random = RandomTerm[]
    terms_survival = RandomTerm[]
    terms_association = RandomTerm[]
    terms_frailty = RandomTerm[]
    selection = Pair{String, Any}[]
    intercepts = String[]
    likelihood_rows = Vector{UnitRange{Int}}()

    function add_likelihood!(n, values, ℓ, Evalues, Nvalues)
        start = data.n
        push!(likelihood_rows, (start - n + 1):start)
        push!(responses, collect(Any, values))
        push!(families, ℓ)
        append!(E, Evalues)
        append!(Ntrials, Nvalues)
    end

    # Random effects of the markers: groups, their terms and each effect's IDs.
    groups = correlated_markers ? [collect(1:K)] : [[k] for k in 1:K]
    correlated = correlated_effects isa Bool ? fill(correlated_effects, length(groups)) : collect(Bool, correlated_effects)
    length(correlated) == length(groups) ||
        throw(DimensionMismatch("give `correlated_effects` for each of the $(length(groups)) groups of random effects"))
    effect_offset = Dict{Tuple{Int, Int}, Int}()       # (marker, effect) => offset of its IDs
    effect_term = Dict{Tuple{Int, Int}, Tuple{String, Int}}()  # ... => its group's term, its place in the group
    for (g, members) in enumerate(groups)
        list = [(k, j) for k in members for j in eachindex(markers[k].effects)]
        Q = length(list)
        Q == 0 && continue
        column(k, j) = Symbol("ID$(markers[k].effects[j].name)_L$k")
        weights(k, j) = Symbol("W$(markers[k].effects[j].name)_L$k")
        for (e, (k, j)) in enumerate(list)
            effect_term[(k, j)] = Q == 1 || !correlated[g] ? (String(column(k, j)), 1) : (String(column(list[1]...)), e)
            if Q == 1 || !correlated[g]
                effect_offset[(k, j)] = 0
                push!(terms_random, RandomTerm(column(k, j), IID(); values = 1.0:nsub, weights = weights(k, j),
                                               constr = false))
            elseif e == 1
                effect_offset[(k, j)] = 0
                r = something(p.random.r, Q + 1)
                R = p.random.R isa AbstractMatrix ? Matrix{Float64}(p.random.R) : Matrix(Float64(p.random.R) * I, Q, Q)
                kd = IIDKD(Q, Q * nsub; prior = WishartCholeskyPrior(Q; r = r, R = R))
                push!(terms_random, RandomTerm(column(k, j), kd; values = 1.0:(Q * nsub), weights = weights(k, j),
                                               constr = false))
            else
                # The group's other effects are the IIDKD's later blocks, through copies.
                effect_offset[(k, j)] = (e - 1) * nsub
                push!(terms_random, RandomTerm(column(k, j), Copy(String(column(list[1]...))); weights = weights(k, j)))
            end
        end
    end
    effect_id(k, j, s) = Float64(effect_offset[(k, j)] + s)

    # The markers' blocks: their rows, then the pseudo-observations of their
    # time-dependent associations.
    u_count = 0
    marker_likelihood = Int[]
    event_likelihood = Int[]
    shared = Dict{Tuple{Int, Symbol}, Vector{Any}}()    # (marker, kind) => [(key, indices)]
    association_columns = [Pair{Symbol, Vector{Float64}}[] for _ in 1:M]   # per event: copies' indices
    for (k, part) in enumerate(markers)
        n = length(part.response)
        rows = 1:n
        block = Pair{Symbol, Vector{Union{Missing, Float64}}}[]
        for (c, name) in enumerate(part.names)
            push!(block, Symbol(joint_name(name, "_L$k")) => part.X[:, c])
        end
        for (j, e) in enumerate(part.effects)
            push!(block, Symbol("ID$(e.name)_L$k") => [effect_id(k, j, s) for s in part.subject])
            push!(block, Symbol("W$(e.name)_L$k") => part.W[:, j])
        end
        yname = Symbol(string(longitudinal[k].formula.lhs.sym, "_L$k"))
        numeric = all(v -> ismissing(v) || v isa Real, part.response)
        numeric && push!(block, yname => [ismissing(v) ? missing : Float64(v) for v in part.response])
        add_rows!(data, n, block)
        uses(name) = haskey(aux_defaults(part.likelihood), name)
        trials = part.Ntrials === nothing ? 1.0 :
            part.Ntrials isa Real ? Float64(part.Ntrials) : Float64.(getproperty(part.table, Symbol(part.Ntrials)))
        add_likelihood!(n, part.response, part.likelihood, fill(uses(:E) ? 1.0 : missing, n),
                        uses(:Ntrials) ? (trials isa Real ? fill(trials, n) : trials) : fill(missing, n))
        push!(marker_likelihood, length(families))
        append!(fixed_order, [joint_name(nm, "_L$k") for nm in part.names])
        append!(intercepts, [joint_name(nm, "_L$k") for nm in part.names if nm == "(Intercept)"])

        for m in 1:M
            kinds = association_kinds(A[k, m])
            new_terms = RandomTerm[]
            copies = RandomTerm[]
            for kind in kinds
                x = expanded[m]
                key = (x.subject, x.interval, x.cutpoints)
                tag = getfield(JOINT_SHARED_TAGS, kind)
                ucol, wcol = Symbol("u$tag$k"), Symbol("w$tag$k")
                made = get!(shared, (k, kind), Any[])
                found = findfirst(b -> b[1] == key, made)
                if found === nothing
                    isempty(made) && push!(new_terms, RandomTerm(ucol, IID(; precision = (initial = -6.0, fixed = true));
                                                                weights = wcol, constr = false))
                    indices = collect((u_count + 1):(u_count + length(x.subject)))
                    u_count += length(indices)
                    push!(made, (key, indices))
                    add_shared_rows!(data, part, kind, m, x, events[m], data_rows[m], timecol, ucol, wcol, indices,
                                     effect_id)
                    nf = length(indices)
                    add_likelihood!(nf, zeros(nf), Likelihood(Normal; precision = (initial = 12.0, fixed = true)),
                                    fill(missing, nf), fill(missing, nf))
                else
                    indices = made[found][2]
                end
                name = "$(kind)_L$(k)_S$m"
                push!(association_columns[m], Symbol(name) => Float64.(indices))
                push!(copies, RandomTerm(Symbol(name), Copy(String(ucol); fixed = false,
                                                            beta = (prior = p.association, initial = p.association_initial))))
            end
            if A[k, m] === :SRE_ind
                for (j, e) in enumerate(part.effects)
                    name = "SRE_$(e.name)_L$(k)_S$m"
                    s = events[m].subject[data_rows[m]]
                    push!(association_columns[m], Symbol(name) => [effect_id(k, j, si) for si in s])
                    push!(copies, RandomTerm(Symbol(name), Copy("ID$(e.name)_L$k"; fixed = false,
                                                                beta = (prior = p.sre_ind, initial = p.association_initial))))
                end
            end
            append!(terms_association, new_terms, copies)
        end
    end

    # The events' blocks.
    frailty_source = findfirst(e -> e.frailty !== nothing, events)
    later = frailty_source === nothing ? 0 : M - frailty_source
    frailty_association isa Bool || length(frailty_association) == later ||
        throw(DimensionMismatch("give `frailty_association` for each of the $later survival submodels after the " *
                                "first with a frailty"))
    shares = [frailty_source !== nothing && m > frailty_source &&
              (frailty_association isa Bool ? frailty_association : frailty_association[m - frailty_source])
              for m in 1:M]
    frailty_groups = Dict{Any, Int}()
    frailty_term = nothing
    if frailty_source !== nothing
        g = events[frailty_source].frailty
        values = sort(unique(getproperty(events[frailty_source].table, g)))
        frailty_groups = Dict(v => i for (i, v) in enumerate(values))
    end
    for (m, (S, e)) in enumerate(zip(survival, events))
        x = expanded[m]
        r = data_rows[m]
        n = length(r)
        block = Pair{Symbol, Vector{Union{Missing, Float64}}}[]
        parametric = !(S.baseline in (:rw1, :rw2))
        if x === nothing
            push!(block, Symbol("y$m..coxph") => Float64[y.event for y in e.response])
            push!(block, Symbol("surv$(m)time") => coxph_times(e.response))
            push!(block, Symbol("E..coxph") => ones(n))
        else
            push!(block, Symbol("y$m..coxph") => x.y)
            push!(block, Symbol("E..coxph") => parametric ? ones(n) : x.E)
            push!(block, Symbol("expand$m..coxph") => Float64.(x.subject))
            push!(block, Symbol("baseline$m.hazard") => x.cutpoints[x.interval])
            push!(block, Symbol("baseline$m.hazard.idx") => Float64.(x.interval))
            push!(block, Symbol("baseline$m.hazard.time") => x.cutpoints[x.interval])
            push!(block, Symbol("baseline$m.hazard.length") => diff(x.cutpoints)[x.interval])
        end
        for (c, name) in enumerate(e.names)
            push!(block, Symbol(joint_name(name, "_S$m")) => e.X[r, c])
        end
        isempty(e.subject) || push!(block, Symbol(something(idcol, :id)) => Float64.(e.subject[r]))
        if e.frailty !== nothing
            m == frailty_source || throw(ArgumentError("only one survival submodel may have a frailty"))
            push!(block, Symbol("IDIntercept_S$m") => [Float64(frailty_groups[v]) for v in getproperty(e.table, e.frailty)[r]])
            push!(block, Symbol("WIntercept_S$m") => ones(n))
        end
        if shares[m]
            g = events[frailty_source].frailty
            hasproperty(e.table, g) || throw(ArgumentError("the shared frailty's group `$g` is not in event $m's data"))
            push!(block, Symbol("IDIntercept_S$(frailty_source)_S$m") =>
                             [Float64(frailty_groups[v]) for v in getproperty(e.table, g)[r]])
        end
        append!(block, association_columns[m])
        add_rows!(data, n, block)
        if x === nothing
            values = e.response
            ℓ = S.baseline === :weibull ? Likelihood(Weibull; survival = true, variant = 0) :
                Likelihood(Exponential; survival = true)
        elseif parametric
            # The event's likelihood in each interval, left-truncated at its start.
            values = [SurvivalTime(c + E, Int(y); truncation = c)
                      for (c, E, y) in zip(x.cutpoints[x.interval], x.E, x.y)]
            ℓ = S.baseline === :weibull ? Likelihood(Weibull; survival = true, variant = 0) :
                Likelihood(Exponential; survival = true)
        else
            values = x.y
            ℓ = Likelihood(Poisson())
        end
        add_likelihood!(n, values, ℓ, parametric ? ones(n) : x.E, fill(missing, n))
        push!(event_likelihood, length(families))
        names_m = [joint_name(nm, "_S$m") for nm in e.names]
        append!(intercepts, [joint_name(nm, "_S$m") for nm in e.names if nm == "(Intercept)"])
        append!(fixed_order, names_m)
        if !parametric
            walk = (S.baseline === :rw1 ? RW1 : RW2)(; scale_model = true,
                                                      precision = (prior = p.baseline, initial = 3.0))
            push!(terms_survival, RandomTerm(Symbol("baseline$m.hazard"), walk; values = x.cutpoints, constr = false,
                                             diagonal = 0.01))
            push!(selection, "baseline$m.hazard" => collect(1:length(x.cutpoints)))
        end
        if e.frailty !== nothing
            frailty_term = RandomTerm(Symbol("IDIntercept_S$m"), IID(; precision = p.frailty);
                                      values = 1.0:length(frailty_groups), weights = Symbol("WIntercept_S$m"))
        end
        if shares[m]
            push!(terms_frailty, RandomTerm(Symbol("IDIntercept_S$(frailty_source)_S$m"),
                                            Copy("IDIntercept_S$frailty_source"; fixed = false,
                                                 beta = (prior = p.sre_ind, initial = p.association_initial))))
        end
    end

    # INLAjoint's selection: the baselines, then the fixed effects of the
    # events and of the markers, then the shared frailties' first node.
    fixed_survival = [nm for nm in fixed_order if endswith(nm, r"_S\d+")]
    fixed_marker = [nm for nm in fixed_order if endswith(nm, r"_L\d+")]
    order = [fixed_survival; fixed_marker]
    append!(selection, [nm => 1 for nm in order])
    append!(selection, [t.name => 1 for t in terms_frailty])

    nrows = data.n
    Y = Matrix{Any}(missing, nrows, length(families))
    for (j, (rows, values)) in enumerate(zip(likelihood_rows, responses))
        Y[rows, j] .= values
    end
    table = (; data.columns..., Yjoint = Y)
    rhs = (StatsModels.ConstantTerm(0), (StatsModels.Term(Symbol(nm)) for nm in order)...)
    formula = StatsModels.FormulaTerm(StatsModels.Term(:Yjoint), rhs)
    # INLAjoint's order: the baselines, the frailty, the markers' random
    # effects, the associations, the shared frailties.
    frailty_term === nothing || push!(terms_survival, frailty_term)
    random = [terms_survival; terms_random; terms_association; terms_frailty]
    uses_E = any(ℓ -> haskey(aux_defaults(ℓ), :E), families)
    uses_N = any(ℓ -> haskey(aux_defaults(ℓ), :Ntrials), families)
    f = p.fixed
    prior(value, intercept) = value == intercept ? Float64(value) :
        Dict{String, Float64}("default" => value, (nm => intercept for nm in intercepts)...)
    control_fixed = (mean = prior(f.mean, f.mean_intercept), prec = prior(f.prec, f.prec_intercept))
    # What predictions need of the builder's parts (joint_predict.jl).
    frailty = frailty_source === nothing ? nothing :
        (event = frailty_source, term = "IDIntercept_S$frailty_source",
         shared = Dict(m => "IDIntercept_S$(frailty_source)_S$m" for m in 1:M if shares[m]))
    parts = (; markers, events, marker_likelihood, event_likelihood, effect_term, frailty)
    return JointModel(longitudinal, survival, A, idcol, timecol, formula, table, random, families,
                      uses_E ? Float64[coalesce(v, 1.0) for v in E] : nothing,
                      uses_N ? Float64[coalesce(v, 1.0) for v in Ntrials] : nothing, control_fixed, selection,
                      Union{Nothing, Vector{Float64}}[x === nothing ? nothing : x.cutpoints for x in expanded], parts)
end

# The pseudo-observations of a time-dependent association of marker `part`
# with event `m`: one per interval of the event's expansion `x`, at its
# middle, whose linear predictor is the marker's (`:CV`), its derivative in
# time (`:CS`) or its random part (`:SRE`) minus the IID node `ucol` (weight
# `wcol` = -1), observed as 0.
function add_shared_rows!(data::JointColumns, part::MarkerPart, kind::Symbol, m::Int, x, event::EventPart, rows,
                          time::Symbol, ucol::Symbol, wcol::Symbol, indices, effect_id)
    k = part.k
    n = length(x.subject)
    middle = x.cutpoints[x.interval] .+ diff(x.cutpoints)[x.interval] ./ 2
    s = event.subject[rows]
    table = shared_table(part, event, rows, time, middle, s)
    block = Pair{Symbol, Vector{Union{Missing, Float64}}}[]
    if kind === :CV
        X = reshape(Float64.(coalesce.(StatsModels.modelcols(part.applied, table), 0.0)), n, :)
        for (c, name) in enumerate(part.names)
            push!(block, Symbol(joint_name(name, "_L$k")) => X[:, c])
        end
    elseif kind === :CS
        dX = time_derivative(part.applied, table, time)
        dependent = time_columns(part.applied, time)
        for (c, name) in enumerate(part.names)
            dependent[c] && push!(block, Symbol(joint_name(name, "_L$k")) => dX[:, c])
        end
    end
    for (j, e) in enumerate(part.effects)
        dependent = time in e.vars
        kind === :CS && !dependent && continue
        w = kind === :CS ? effect_derivative(e, table, time) : effect_weights(e, table, n)
        push!(block, Symbol("ID$(e.name)_L$k") => [effect_id(k, j, si) for si in s])
        push!(block, Symbol("W$(e.name)_L$k") => w)
    end
    push!(block, ucol => Float64.(indices))
    push!(block, wcol => fill(-1.0, n))
    add_rows!(data, n, block)
end

# The covariates of the marker's formula at the middle times: time, the
# others from the event's data (or, failing that, constant within subject
# in the marker's data).
function shared_table(part::MarkerPart, event::EventPart, rows, time::Symbol, middle, s)
    vars = unique([StatsModels.termvars(part.applied); [v for e in part.effects for v in e.vars]])
    columns = Pair{Symbol, Any}[time => middle]
    for v in vars
        v === time && continue
        if hasproperty(event.table, v)
            push!(columns, v => collect(getproperty(event.table, v))[rows])
        else
            values = Dict{Int, Any}()
            for (i, si) in enumerate(part.subject)
                x = getproperty(part.table, v)[i]
                haskey(values, si) && !isequal(values[si], x) &&
                    throw(ArgumentError("`$v` varies within a subject and is not in the event's data; a time-dependent " *
                                        "association needs its value at any time"))
                values[si] = x
            end
            all(si -> haskey(values, si), s) ||
                throw(ArgumentError("`$v` is not in the event's data, and some subjects of event $(event.m) have no " *
                                    "measurements of marker $(part.k) to take it from"))
            push!(columns, v => [values[si] for si in s])
        end
    end
    return (; columns...)
end

# The derivative in time of the fixed design at the rows of `table`.
function time_derivative(applied, table, time::Symbol)
    t = getproperty(table, time)
    dual = merge(table, NamedTuple{(time,)}((ForwardDiff.Dual{:joint}.(t, 1.0),)))
    D = StatsModels.modelcols(applied, dual)
    D = reshape(D, length(t), :)
    return [d isa ForwardDiff.Dual ? ForwardDiff.partials(d, 1) : 0.0 for d in D]
end

function effect_derivative(e::RandomEffect, table, time::Symbol)
    t = getproperty(table, time)
    e.f === nothing && return ones(length(t))
    args = [v === time ? ForwardDiff.Dual{:joint}.(t, 1.0) : getproperty(table, v) for v in e.vars]
    return [ForwardDiff.partials(d, 1) for d in e.f.(args...)]
end

function Base.show(io::IO, ::MIME"text/plain", m::JointModel)
    K, M = length(m.longitudinal), length(m.survival)
    println(io, "JointModel: $K marker$(K == 1 ? "" : "s"), $M event$(M == 1 ? "" : "s"), ",
            "$(size(m.data.Yjoint, 1)) rows, $(length(m.family)) likelihoods")
    for (k, L) in enumerate(m.longitudinal)
        println(io, "  L$k: ", L.formula)
    end
    for (j, S) in enumerate(m.survival)
        println(io, "  S$j: ", S.formula, " (baseline :", S.baseline, ")")
    end
    for k in 1:K, j in 1:M
        m.association[k, j] === :none || println(io, "  L$k → S$j: :", m.association[k, j])
    end
    print(io, "  fixed effects: ", join(string.(m.formula.rhs[2:end]), ", "))
end

Base.show(io::IO, m::JointModel) =
    print(io, "JointModel($(length(m.longitudinal)) markers, $(length(m.survival)) events)")

"""
    inla(model::JointModel; safe = true, criteria = :data, kwargs...)

Fit a [`JointModel`](@ref) as INLAjoint does: [`inla`](@ref) of its expanded
model with INLAjoint's options (`cmin = 0`, DIC and WAIC, R-INLA's
`control.predictor = list(link = 1)` and the joint posterior of the
baselines and fixed effects, `selection`). Other keywords (`numerics`,
`control_inla`, …) go to `inla`. With `safe = true` and
[`INLACompat`](@ref), as R-INLA's safe mode that INLAjoint uses, a fit whose
Hessian of the hyperparameters' posterior had negative eigenvalues (and so
was made diagonal) is fitted again from its mode ([`refit`](@ref)).

The time-dependent associations' pseudo-observations (observations of 0
with a large fixed precision, see [`JointModel`](@ref)) are a likelihood of
the expanded model, whose terms dominate R-INLA's DIC and WAIC. With
`criteria = :data`, the default, the fit's DIC and WAIC are INLAjoint's:
`dic.dic`, `dic.p_eff`, `waic.waic` and `waic.p_eff` sum the local values of
the markers' and the events' observations only, and the
pseudo-observations' local values (`local_dic`, `local_p_eff`,
`local_waic`) are 0; the other fields, and the criteria of a model without
pseudo-observations, are R-INLA's. With `criteria = :all` they are R-INLA's,
over all the likelihoods. [`refit`](@ref) of the fit keeps its criteria, or
takes `criteria` (`refit(fit; criteria = :all)` for R-INLA's).
"""
function inla(model::JointModel; safe::Bool = true, criteria::Symbol = :data, kwargs...)
    check_criteria(criteria)
    options = (random = model.random, family = model.family, control_fixed = model.control_fixed,
               control_predictor = (link = 1,), cmin = 0.0, dic = true, waic = true, selection = model.selection)
    model.E === nothing || (options = merge(options, (E = model.E,)))
    model.Ntrials === nothing || (options = merge(options, (Ntrials = model.Ntrials,)))
    fit = with_criteria(model, inla(model.formula, model.data; merge(options, values(kwargs))...), criteria)
    safe && fit.theta.numerics isa INLACompat && diagonal_hessian(fit) && (fit = refit(fit))
    return fit
end

check_criteria(criteria::Symbol) =
    criteria in (:data, :all) || throw(ArgumentError("`criteria` is :data or :all, not :$criteria"))

# A JointModel's fit with its criteria, and the model and the criteria in its
# arguments (`args.joint`), which `refit` keeps (joint_refit).
function with_criteria(model::JointModel, fit::INLAResult, criteria::Symbol)
    fit = with_field(fit, :args, merge(fit.args, (joint = (; model, criteria),)))
    return criteria === :data ? data_criteria(model, fit) : fit
end

# `refit` of a JointModel's fit (api_names.jl): refitted as a fit of `inla`,
# with the fit's criteria or `criteria`.
function joint_refit(fit::INLAResult; criteria::Symbol = fit.args.joint.criteria, kwargs...)
    check_criteria(criteria)
    return with_criteria(fit.args.joint.model, inla_refit(fit; kwargs...), criteria)
end

# INLAjoint's DIC and WAIC: R's sums of the local values of the markers' and
# the events' observations, the pseudo-observations' local values set to 0,
# when the model has pseudo-observations (a likelihood that is neither a
# marker's nor an event's); R-INLA's otherwise.
function data_criteria(model::JointModel, fit::INLAResult)
    observed = Set([model.parts.marker_likelihood; model.parts.event_likelihood])
    blocks = fit.compiled.model.observations
    length(observed) == length(blocks) && return fit
    pseudo = falses(npredictor(fit.compiled.model))
    for (b, block) in enumerate(blocks)
        b in observed || (pseudo[block.rows] .= true)
    end
    zeroed(v) = Union{Missing, Float64}[pseudo[i] && !ismissing(x) ? 0.0 : x for (i, x) in enumerate(v)]
    total(v) = r_sum(x for (i, x) in enumerate(v) if !pseudo[i] && !ismissing(x))
    dic, waic = fit.dic, fit.waic
    dic === nothing || (fit = with_field(fit, :dic, merge(dic, (dic = total(dic.local_dic),
                                                                p_eff = total(dic.local_p_eff),
                                                                local_dic = zeroed(dic.local_dic),
                                                                local_p_eff = zeroed(dic.local_p_eff)))))
    waic === nothing || (fit = with_field(fit, :waic, merge(waic, (waic = total(waic.local_waic),
                                                                   p_eff = total(waic.local_p_eff),
                                                                   local_waic = zeroed(waic.local_waic),
                                                                   local_p_eff = zeroed(waic.local_p_eff)))))
    return fit
end

# R-INLA's test in inla.core.safe: a diagonal covariance of the
# hyperparameters, not the identity, comes from a Hessian with negative
# eigenvalues.
function diagonal_hessian(fit::INLAResult)
    S = fit.theta.mode.covariance
    size(S, 1) > 1 || return false
    return all(iszero(S[i, j]) for i in axes(S, 1), j in axes(S, 2) if i < j) && !all(isone, diag(S))
end
