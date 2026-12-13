# R-INLA's model: f() terms, compiling a StatsModels formula and data into a
# LatentGaussianModel, inla() and its result. Formulas written with
# @inlaformula build on these (frontend/models.jl).
# Docs: docs/src/design.md ("One front end").

"""
    RandomTerm(column, model; name = string(column), values = nothing, weights = nothing,
               constr = nothing, extraconstr = nothing, diagonal = nothing, rankdef = nothing,
               group = nothing, ngroup = nothing, control_group = GroupExchangeable(),
               replicate = nothing, nrep = nothing, A = nothing, vb_correct = nothing, quantiles = nothing)

An `f()` term: the latent `model` indexed by the data `column`, as in R-INLA's
`f(column, model = ...)`. The model is bound to the term's locations: `values`
if given, else `1, …, n` for models of fixed size (graph and matrix models such
as [`Besag`](@ref)), else the sorted distinct values of the column. An
observation whose value is missing gets no contribution. `weights` (a column
or vector) scales the term in each observation; missing weights count as
zero, as R-INLA's `NA`, and, as in R-INLA's predictor matrix, a zero weight
leaves the observation out of the term. `constr`, `extraconstr`
(a [`LinearConstraints`](@ref) or `(A = …, e = …)` on the model's nodes),
`diagonal`, `rankdef` and `vb_correct` (R-INLA's `vb.correct`: `true`,
`false` or the nodes `1, …, n` to correct) are as in [`LatentTerm`](@ref).
`quantiles` are the probabilities of the term's summary in place of the
fit's (R-INLA's `f(quantiles = ...)`).

`group` and `replicate` (columns or vectors of indices `1, 2, …`) expand the
term into `ngroup` dependent groups, with the group model `control_group`
(see [`AbstractGroupModel`](@ref)), and `nrep` independent replicates.
`ngroup` and `nrep` default to the largest index. As in R-INLA, a group or
replicate index may only be missing where the column is.

A [`Copy`](@ref) (or [`SCopy`](@ref)) model makes the term a scaled copy of
the term it names, with that term's locations, groups and replicates; copies
are placed after all other terms, as R-INLA does.

A spatial model ([`SPDE2`](@ref), [`SPDE3`](@ref)) is indexed by coordinates
instead: a tuple of columns, such as `(:x, :y)`, or one column of points; see
[`term_design`](@ref). Its groups and replicates take the projector's rows
to their blocks, as R-INLA's `inla.spde.make.A` does. One column of numbers
indexes a planar, spherical or 3-D model by node number `1, …, n`, as
R-INLA's `f(i, model = spde)` does (a 1-D mesh's one column is its
coordinate). With a predictor
matrix (an [`INLAStack`](@ref) or `control_predictor`, see [`compile`](@ref))
every term is indexed by its column's values as in R-INLA, an SPDE model by
node numbers `1, …, n`.

`A`, a matrix with one row per observation and one column per node of the
model, gives the term's contribution `A x` directly, as R-INLA's
`control.predictor = list(A = ...)` and `inla.stack` do (for example a
projector from [`basis`](@ref)). `column` then only names the term, and
`weights` scale its rows. The IDs in the summary are `values` (default
`1, …, n`), or `0, …, n - 1` for an SPDE model as in R-INLA.

In a formula of [`@inlaformula`](@ref) write `f(column, Model(...); options...)`
or `f((x, y), spde; options...)`; there `weights`, `group` and `replicate`
are expressions of the data (functions of the data here).
"""
struct RandomTerm
    column::Union{Symbol, Tuple{Vararg{Symbol}}}
    model::AbstractLatentModel
    name::String
    values::Union{Nothing, AbstractVector}
    weights::Union{Nothing, Symbol, AbstractVector, Function}
    constr::Union{Nothing, Bool}
    extraconstr::Union{Nothing, LinearConstraints, NamedTuple}
    diagonal::Union{Nothing, Real}
    rankdef::Union{Nothing, Integer}
    group::Union{Nothing, Symbol, AbstractVector, Function}
    ngroup::Union{Nothing, Integer}
    control_group::AbstractGroupModel
    replicate::Union{Nothing, Symbol, AbstractVector, Function}
    nrep::Union{Nothing, Integer}
    A::Union{Nothing, AbstractMatrix}
    vb_correct::Union{Nothing, Bool, AbstractVector{<:Integer}}
    quantiles::Union{Nothing, Vector{Float64}}
end

RandomTerm(column::Union{Symbol, Tuple{Vararg{Symbol}}}, model::AbstractLatentModel;
           name::AbstractString = column isa Symbol ? string(column) : join(column, "_"), values = nothing,
           weights = nothing, constr = nothing, extraconstr = nothing, diagonal = nothing, rankdef = nothing,
           group = nothing, ngroup = nothing, control_group::AbstractGroupModel = GroupExchangeable(),
           replicate = nothing, nrep = nothing, A::Union{Nothing, AbstractMatrix} = nothing, vb_correct = nothing,
           quantiles = nothing) =
    RandomTerm(column, model, String(name), values, weights, constr, extraconstr, diagonal, rankdef,
               group, ngroup, control_group, replicate, nrep, A, vb_correct,
               quantiles === nothing ? nothing : value_vector(quantiles))

# The options of an f() term that its LatentTerm takes.
const LATENT_TERM_OPTIONS = (:constr, :extraconstr, :diagonal, :rankdef, :vb_correct)

"""
    f(column, model; options...)

R-INLA's `f()`: the same as [`RandomTerm`](@ref).
"""
f(column::Union{Symbol, Tuple{Vararg{Symbol}}}, model::AbstractLatentModel; kwargs...) =
    RandomTerm(column, model; kwargs...)

"""
    bind_values(model, values; numerics)

The latent `model` bound to the term's sorted locations `values`: their
number for exchangeable or equally spaced models, their positions for random
walks.
"""
bind_values(m::IID, values; numerics = ExactNumerics()) = bind(m, length(values))
bind_values(m::AR1, values; numerics = ExactNumerics()) = bind(m, length(values))
bind_values(m::RandomWalk, values; numerics = ExactNumerics()) = bind(m, Float64.(values); numerics = numerics)
function bind_values(m::AbstractLatentModel, values; numerics = ExactNumerics())
    nlatent(m) == length(values) && return m
    throw(ArgumentError("$(typeof(m)) has $(nlatent(m)) nodes but the term has $(length(values)) locations"))
end

# A column of `data` (a Tables.jl column table), a function of the data, or a
# literal: a vector, or a scalar repeated.
function data_column(data, x, n::Integer)
    x isa Symbol && return getproperty(data, x)
    x isa Function && (x = x(data))
    x isa AbstractVector && return x
    return fill(x, n)
end

# A term's weights in the rows of `data`. Missing and NaN weights count as zero,
# as R-INLA's NA weights do.
function term_weights(r::RandomTerm, data, n::Integer)
    r.weights === nothing && return ones(n)
    return [isabsent(w) ? 0.0 : Float64(w) for w in data_column(data, r.weights, n)]
end

"""
    term_design(term, model, data, n; numerics = ExactNumerics())

The columns of the predictor matrix `A` that belong to the `f()` term
`term` with latent `model`, for the `n` rows of `data` (a column table).
Returns `(A_term, bound_model, ids)`: the `n × nlatent` block, the model
bound to the term's locations, and the IDs R-INLA reports for its nodes.

For index-based models each row has the term's weight in the column of its
location (none if the location is missing). Spatial models dispatch to
their own method, which evaluates the mesh's basis at the coordinates.
"""
function term_design(r::RandomTerm, m::AbstractLatentModel, data, n::Integer; numerics::Numerics = ExactNumerics())
    r.column isa Symbol || throw(ArgumentError("$(nameof(typeof(m))) terms are indexed by a single data column"))
    column = getproperty(data, r.column)
    locations = r.values === nothing ? sort(unique(skipmissing(column))) : collect(r.values)
    index = Dict(v => j for (j, v) in enumerate(locations))
    w = term_weights(r, data, n)
    rows = [i for i in 1:n if !ismissing(column[i])]
    cols = [index[column[i]] for i in rows]
    block = sparse(rows, cols, w[rows], n, length(locations))
    return block, bind_values(m, locations; numerics = numerics), collect(Any, locations)
end

"""
    CompiledModel

A [`LatentGaussianModel`](@ref) compiled from a formula and data, with the
names R-INLA reports: the fixed effects, the locations (`ID`) of each `f()`
term, and the response (missing for prediction rows; numbers or
[`SurvivalTime`](@ref)s). With a predictor matrix, the first
`n_apredictor` rows of the linear predictor are R-INLA's `APredictor`
(the observations) and the rest its `Predictor` (the formula's predictor).
`links` gives, for each row of the predictor, `nothing` or the family
(`(family = k, aux = ...)`) whose inverse link gives the fitted value of the
row when it has no data (`control_predictor`'s `link`).

For prediction at new data, a model compiled by [`compile`](@ref) also keeps
the fixed effects' StatsModels terms (`fixed_terms`, with their schema), the
`f()` terms (`random`, in the order of the model's terms), each term's
`layout`: its locations, nodes, groups and replicates, and whether its
`f()` terms are `indexed` by node, as with `control_predictor`'s A (a
projected term in R-INLA's form, see [`compile`](@ref), keeps its
coordinates).
"""
struct CompiledModel
    model::LatentGaussianModel
    fixed_names::Vector{String}
    term_values::Vector{Vector{Any}}
    response::Vector
    n_apredictor::Int
    links::Vector{Union{Nothing, @NamedTuple{family::Int, aux::NamedTuple}}}
    fixed_terms::Any
    random::Vector{RandomTerm}
    layouts::Vector{Any}
    indexed::Bool
end

CompiledModel(model, fixed_names, term_values, response, n_apredictor = 0,
              links = Vector{Union{Nothing, @NamedTuple{family::Int, aux::NamedTuple}}}(nothing, npredictor(model))) =
    CompiledModel(model, fixed_names, term_values, response, n_apredictor, links, nothing, RandomTerm[], Any[],
                  n_apredictor > 0)

# StatsModels coefficient names in R's model.matrix style ("gB", "x:z").
r_coefname(name::AbstractString) = replace(name, ": " => "", " & " => ":")

# The terms of a right-hand side with R's intercept rules: `1` keeps the
# intercept, `0`, `-1` and a trailing `- 1` (`x - 1`) remove it, and without
# any of them it is implicit.
function r_intercept(rhs::AbstractVector)
    intercept = true
    terms = StatsModels.AbstractTerm[]
    for t in rhs
        if t isa StatsModels.ConstantTerm
            t.n in (-1, 0, 1) || throw(ArgumentError("a constant term in a formula must be 1, 0 or -1, not $(t.n)"))
            intercept = t.n == 1
        elseif t isa StatsModels.InterceptTerm
            intercept = t isa StatsModels.InterceptTerm{true}
        elseif t isa StatsModels.FunctionTerm{typeof(-)}
            (length(t.args) == 2 && t.args[2] isa StatsModels.ConstantTerm && t.args[2].n == 1 &&
             !(t.args[1] isa StatsModels.FunctionTerm)) ||
                throw(ArgumentError("unsupported subtraction `$(t.exorig)` in a formula; remove the intercept with `0 +`"))
            intercept = false
            push!(terms, t.args[1])
        else
            push!(terms, t)
        end
    end
    return pushfirst!(terms, StatsModels.InterceptTerm{intercept}())
end

"""
    compile(formula, data; random = RandomTerm[], family = Normal(), family_index = nothing, E = nothing,
            Ntrials = nothing, scale = nothing, aux = (;), weights = nothing, offset = nothing, control_fixed = (;),
            control_predictor = (;), contrasts = nothing, control_expert = (;), control_update = (;),
            lp_scale = nothing, control_lp_scale = (;), numerics = ExactNumerics())

Build the [`LatentGaussianModel`](@ref) for a StatsModels `formula` of the
response and fixed effects (an intercept is added unless the formula has
`0`, `-1` or `1`), the `f()` terms in `random`, and the observation model
`family` (a Distributions.jl family or a [`Likelihood`](@ref)). Missing
responses become prediction rows. A response column of
[`SurvivalTime`](@ref)s gives censored time-to-event data (with R-INLA's
defaults for the family's survival version).

Several likelihoods (R-INLA's `family = c(...)`) are given as a vector
`family`, and each row's family either by a `family_index` (1, 2, ...) or,
as in R-INLA, by a response matrix with one column per family, `missing` (or
`NaN`) elsewhere: a row's family is the column of its response, and rows
without one are predictions. A response matrix is a column of a
`NamedTuple` of data, or of an [`INLAStack`](@ref)'s data. `E`, `Ntrials` and
`scale` go to the families that use them, and may be missing in the rows of
other families; so does any other auxiliary data given by name in `aux`, e.g.
`aux = (link_covariates = :z,)` or the censoring bounds `(low = :L, high = :H)`
of a [`CensoredPoisson`](@ref). `E`, `Ntrials`, `scale`, the values of `aux`,
`weights`, `offset`, `family_index` and `lp_scale` are columns of `data`
(symbols), vectors, scalars or functions of the data.

`lp_scale` is R-INLA's `lp.scale`: a scale number `k` for each observation
(`missing`, `NaN` or 0 for none) whose likelihood then takes the predictor
`offset + βₖ (A x)`, with hyperparameters `βₖ` (`"beta[k] for lp_scale"`,
last among the hyperparameters; identity scale, initial value 1, prior
N(1, precision 10)). `control_lp_scale = (hyper = (theta2 = (prior = GaussianPrior(1, 1),
initial = 0.5, fixed = true),),)` sets scale 2's (R-INLA's
`control.lp.scale`). The reported linear predictor and fitted values stay
unscaled, as in R-INLA.

Families whose options come from the data (the classes of an ordinal family, the
cure covariates of survival responses) are set up from the responses, and those
that take covariates as auxiliary data (a [`BlendedGEV`](@ref)'s spread and
tail) from its names.

`control_fixed` sets the fixed-effect priors as in R-INLA: `mean`, `prec`
(scalars, or Dicts by name), `mean_intercept` and `prec_intercept`, and the
coding of factors, `expand_factor_strategy`: `"model.matrix"` (the default, R's
coding, with missing factor values an error) or `"inla"` (one effect per level
whatever the intercept, and none for a missing value, as needed for factors in
the effect blocks of a stack; see [`LevelIndicatorTerm`](@ref)),
`correlation_matrix = true`, which adds a linear combination for each fixed
effect (see [`inla`](@ref)), and `remove_names`, fixed effects to leave out
after the coding, e.g. `"(Intercept)"` to code factors as with an intercept and
have none.

`contrasts` is R's `contrasts` argument: the coding of factors under
`"model.matrix"`, a `NamedTuple` or `Dict` giving for a factor a StatsModels
coding (`DummyCoding(base = "b")`, `EffectsCoding()`, `HelmertCoding()`, ...),
R's name of one (`"contr.sum"`, `"contr.helmert"`, `"contr.poly"`, ...) or a
matrix, for which R's names of the columns are those of [`RContrasts`](@ref);
factors not listed have R's defaults, `contr.treatment`, and `contr.poly` for
ordered factors (ordered `CategoricalArray`s, with CategoricalArrays loaded). As
in R-INLA, missing values of numeric covariates count as zero.

`control_expert = (globalconstr = (A = A, e = e),)` is R-INLA's
`control.expert = list(globalconstr = list(A = A, e = e))`: constraints
`A x = e` on the whole latent field, one row of `A` per constraint and one
column per node of R-INLA's latent field (see [`global_constraints`](@ref
IntegratedNestedLaplaceApproximation.global_constraints)), added after the
terms' own constraints. As in R-INLA, the normalising constant is not
corrected for them. `control_expert = (disable_gaussian_check = true,)`
treats Gaussian observations with the identity link as any others: Newton
iterations rather than one exact step, and the VB correction (R-INLA's
`disable.gaussian.check`, the model's `gaussian_check = false`).

`control_expert = (jp = f,)` is R-INLA's `control.expert = list(jp =
inla.jp.define(f))`: a joint prior of all the free hyperparameters, in place
of their own priors. `f(θ)` returns its log density at the internal values
`θ`, in the order of `fit.internal_summary_hyperpar`; `f(θ, names)` also
receives their names. A [`UserPrior`](@ref) of them all serves too.

```julia
# independent N(0, 1) priors on the two log precisions, and a penalty on their difference
jp(θ) = -0.5 * (θ[1]^2 + θ[2]^2 + 4 * (θ[1] - θ[2])^2)
inla(formula, data; control_expert = (jp = jp,))
```

`control_update = (result = fit,)` is R-INLA's `control.update =
list(result = fit)`: the posterior of the hyperparameters of an earlier fit
of a model with the same hyperparameters is their joint prior, in place of
their own priors (see [`ThetaUpdatePrior`](@ref), which `result` can also
be). A fit takes `control_update` or `control_expert`'s `jp`, not both, as
R-INLA does.

`control_predictor = (A = A,)` is R-INLA's `control.predictor = list(A = A)`
(see [`INLAStack`](@ref)): the formula's predictor `η` (fixed effects and
`f()` terms, one row per column of `A`) is observed through
`η* = A η + offset`, one row per observation. The response, `E`, `Ntrials`,
`scale`, `aux`, `weights`, `offset` and `family_index` then have one entry
per row of `A`, and the covariates and `f()` columns one per column (columns
of other lengths are ignored). The `f()` terms are indexed as in R-INLA: an
SPDE term's column holds node numbers `1, …, n`. The linear predictor of the
model is `(η*, η)`, R-INLA's `APredictor` and `Predictor`.

Under [`INLACompat`](@ref), a model whose only `f()` term is projected (an
SPDE term at coordinates, or a term given by its matrix `A`), without groups,
replicates or weights, and whose only fixed effect is the intercept, is
compiled as R-INLA fits it: `y ~ 1 + f(field, model)` on the term's nodes
with `control.predictor = list(A = A)`, the projector. Its linear predictor
is then R-INLA's `(η*, η)`, and its fits R-INLA's bit for bit.

`control_predictor = (link = k,)` is R-INLA's `control.predictor =
list(link = k)`: the fitted values of rows without data use the inverse link
of family `k` (the identity otherwise; rows with data always use their own
family's). `link` is a family number for every row, or a vector with one
per row of the predictor (`missing` for the identity). With `A`, a number
or a vector with one entry per row of `A` covers the `APredictor` rows only,
and a vector of length `nrow(A) + ncol(A)` covers both.
"""
function compile(formula::StatsModels.FormulaTerm, data; random::AbstractVector = RandomTerm[],
                 family = Normal(), family_index = nothing, E = nothing, Ntrials = nothing, scale = nothing,
                 aux::NamedTuple = (;), weights = nothing, offset = nothing, control_fixed::NamedTuple = (;),
                 control_predictor::NamedTuple = (;), contrasts = nothing, control_expert::NamedTuple = (;),
                 control_update::NamedTuple = (;), lp_scale = nothing, control_lp_scale::NamedTuple = (;),
                 numerics::Numerics = ExactNumerics())
    data, family_index = response_matrix_families(data, formula.lhs.sym, family, family_index)
    table = Tables.columntable(data)
    pA = predictor_matrix(control_predictor)
    # n rows of the formula's predictor (from `effects`), m observation rows (from `table`).
    n = pA === nothing ? length(first(values(table))) : size(pA, 2)
    m = pA === nothing ? n : size(pA, 1)
    effects = pA === nothing ? table : (; (k => v for (k, v) in pairs(table) if v isa AbstractVector && length(v) == n)...)
    response = [ismissing(v) ? missing : response_value(v) for v in getproperty(table, formula.lhs.sym)]
    length(response) == m || throw(DimensionMismatch("the response has $(length(response)) rows, A has $m"))
    # Fixed effects through StatsModels, with R's intercept rules.
    rhs = r_intercept(collect(StatsModels.AbstractTerm, formula.rhs isa Tuple ? formula.rhs : (formula.rhs,)))
    # The schema is applied to a whole formula so that StatsModels codes
    # factors as R's model.matrix does: without an intercept, the first
    # factor gets one column per level. Its left-hand side is a dummy.
    fixed_formula = StatsModels.FormulaTerm(StatsModels.Term(Symbol("(rows)")), Tuple(rhs))
    covariates = merge((var"(rows)" = 1:n,), effects,
                       (; (k => missing_as_zero(getproperty(effects, k)) for k in StatsModels.termvars(fixed_formula.rhs))...))
    hints = contrast_hints(contrasts, numerics, covariates, StatsModels.termvars(fixed_formula.rhs))
    terms = StatsModels.apply_schema(fixed_formula, StatsModels.schema(fixed_formula, covariates, hints),
                                     StatsModels.StatisticalModel).rhs
    if factor_strategy(control_fixed) === :inla
        terms = inla_factor_terms(terms)
    else
        check_factor_missing(terms, covariates)
    end
    X = Float64.(coalesce.(StatsModels.modelcols(terms, covariates), 0.0))
    coefnames = StatsModels.coefnames(terms)
    names = String[r_coefname(c) for c in (coefnames isa AbstractString ? [coefnames] : coefnames)]
    X, names = remove_fixed_effects(X, names, get(control_fixed, :remove_names, nothing))
    fixed = fixed_effects(names, control_fixed)
    # f() terms, copies last: bind each model to its locations and build its columns of A.
    latent_terms = LatentTerm[]
    blocks = SparseMatrixCSC{Float64, Int}[]
    term_values = Vector{Any}[]
    layouts = Dict{String, Any}()
    term_layouts = Any[]
    random_terms = sort(collect(RandomTerm, random); by = r -> r.model isa AbstractCopy)      # stable
    for r in random_terms
        term, block, ids, layout = compile_term(r, effects, n, layouts, numerics; indexed = pA !== nothing)
        layouts[r.name] = layout
        push!(term_layouts, layout)
        push!(latent_terms, term)
        push!(blocks, block)
        push!(term_values, ids)
    end
    A = hcat(blocks..., sparse(X))
    indexed = pA !== nothing
    if !indexed && (projected = rinla_projector_layout(random_terms, blocks, names, effects, numerics)) !== nothing
        pA, A = projected
        n = size(A, 1)
    end
    aux_data = Dict(name => aux_values(data_column(table, x, m))
                    for (name, x) in ((:E, E), (:Ntrials, Ntrials), (:scale, scale), pairs(aux)...) if x !== nothing)
    obs_weights = weights === nothing ? ones(m) : Float64.(data_column(table, weights, m))
    index = family_index === nothing ? nothing : data_column(table, family_index, m)
    model_offset = offset === nothing ? zeros(m) : Float64.(data_column(table, offset, m))
    scales = lp_scale === nothing ? nothing : lp_scale_groups(data_column(table, lp_scale, m))
    if pA !== nothing
        # The predictor (η*, η): observations first, then the formula's rows.
        A = [pA * A; A]
        model_offset = [model_offset; zeros(n)]
        response = [response; fill(missing, n)]
        index === nothing || (index = [index; fill(1, n)])
        aux_data = Dict(k => [v; zeros(n)] for (k, v) in aux_data)
        obs_weights = [obs_weights; ones(n)]
        scales === nothing || (scales = [scales; zeros(Int, n)])
    end
    used = scales === nothing ? Int[] : sort!(unique(filter(>(0), scales)))
    lp_index = scales === nothing ? zeros(Int, length(response)) : [k == 0 ? 0 : searchsortedfirst(used, k) for k in scales]
    observations = observation_blocks(family, index, response, aux_data, obs_weights; lp_scale = lp_index)
    constraints = global_constraints(control_expert, random, latent_terms, length(names))
    theta_prior = theta_joint_prior(control_update, control_expert)
    model = model_ini(LatentGaussianModel(latent_terms, fixed, A, observations; offset = model_offset,
                                          constraints = constraints, n_apredictor = pA === nothing ? 0 : m,
                                          lp_scale = [lp_scale_hyperparameter(k, control_lp_scale) for k in used],
                                          theta_prior = theta_prior,
                                          gaussian_check = !get(control_expert, :disable_gaussian_check, false)),
                      numerics)
    if haskey(control_expert, :jp)
        theta_prior = expert_joint_prior(control_expert.jp, theta_names(model))
        model = with_theta_prior(model, theta_prior)
    end
    nprior = ntheta_prior(theta_prior)
    nprior === nothing || nprior == ntheta(model) ||
        throw(DimensionMismatch("the joint prior is of $nprior hyperparameters, the model has $(ntheta(model))"))
    links = predictor_links(get(control_predictor, :link, nothing), observations, aux_data, m, n, pA !== nothing)
    return CompiledModel(model, names, term_values, response, pA === nothing ? 0 : m, links, terms, random_terms,
                         term_layouts, indexed)
end

# Under INLACompat, R-INLA's form of a model whose only f() term is projected
# (an SPDE term at coordinates, or a term given by its matrix A) and whose
# only fixed effect is the intercept: `y ~ 1 + f(field, model)` on the
# term's nodes, observed through `control.predictor = list(A = A)`. R-INLA's
# likelihood then sees the projector times the formula's rows, whose
# intercept column holds the projector's row sums as R-INLA rounds them.
# That is the same model only when every row of the projector sums to one
# (fmesher's barycentric weights do); other matrices, such as a lag's
# `I + L` or a row outside the mesh, would scale the intercept, and keep the
# term's own columns (R-INLA's `A.local` with a missing index).
# Returns the projector and the formula's rows, or nothing.
function rinla_projector_layout(random_terms, blocks, names, table, numerics::Numerics)
    (numerics isa INLACompat && length(random_terms) == 1) || return nothing
    r = only(random_terms)
    (r.A !== nothing || designed_term(r, table)) || return nothing
    (r.group === nothing && r.replicate === nothing && r.weights === nothing) || return nothing
    names in (String[], ["(Intercept)"]) || return nothing
    P = only(blocks)
    isempty(names) || all(s -> isapprox(s, 1; atol = sqrt(eps())), sum(P; dims = 2)) || return nothing
    N = size(P, 2)
    return P, [sparse(1.0I, N, N) sparse(ones(N, length(names)))]
end

# R-INLA's response matrix of several likelihoods: one column per family, with
# missing (or NaN) values elsewhere. Returns the data with the matrix replaced
# by each row's response, and the rows' family numbers (1 for rows without a
# response, the predictions); other data pass through.
function response_matrix_families(data, response::Symbol, family, family_index)
    (data isa NamedTuple && haskey(data, response) && data[response] isa AbstractMatrix) || return data, family_index
    Y = data[response]
    families = family isa AbstractVector ? family : [family]
    size(Y, 2) == length(families) ||
        throw(DimensionMismatch("the response matrix has $(size(Y, 2)) columns for $(length(families)) families"))
    family_index === nothing ||
        throw(ArgumentError("give the rows' families by the response matrix or by `family_index`, not both"))
    absent(v) = ismissing(v) || (v isa AbstractFloat && isnan(v))
    y = Vector{Any}(missing, size(Y, 1))
    index = ones(Int, size(Y, 1))
    for i in axes(Y, 1)
        k = findall(j -> !absent(Y[i, j]), axes(Y, 2))
        length(k) > 1 && throw(ArgumentError("row $i of the response matrix has responses for families $k; " *
                                             "an observation belongs to one family"))
        isempty(k) || ((y[i], index[i]) = (Y[i, only(k)], only(k)))
    end
    return merge(data, NamedTuple{(response,)}((y,))), index
end

# Auxiliary data as numbers, missing values as NaN (for rows of families
# that do not use them; see observation_blocks).
aux_values(v) = Float64[ismissing(a) ? NaN : a for a in v]

# control_predictor's A as a sparse matrix, or nothing.
function predictor_matrix(control::NamedTuple)
    unknown = setdiff(keys(control), (:A, :link, :quantiles, :cdf))
    isempty(unknown) || throw(ArgumentError("unsupported control_predictor options $(Tuple(unknown))"))
    A = get(control, :A, nothing)
    A === nothing && return nothing
    any(x -> !isfinite(x), nonzeros(sparse(A))) && throw(ArgumentError("control_predictor's A must be finite"))
    return dropzeros(SparseMatrixCSC{Float64, Int}(sparse(A)))
end

# control_predictor's `link` (R-INLA's control.predictor$link, inla.R): per
# predictor row, nothing (identity) or the family whose inverse link gives the
# fitted value of a row without data, with the row's auxiliary data. A number
# covers every row, or with a predictor matrix A (m rows, n columns) the m
# APredictor rows; a vector has n entries, or m or m + n with A.
function predictor_links(link, observations, aux_data::AbstractDict, m::Integer, n::Integer, has_A::Bool)
    total = has_A ? m + n : n
    Link = Union{Nothing, @NamedTuple{family::Int, aux::NamedTuple}}
    link === nothing && return Vector{Link}(nothing, total)
    values = link isa AbstractVector ? collect(link) : fill(link, has_A ? m : n)
    has_A && length(values) == m && (values = [values; fill(missing, n)])
    length(values) == total ||
        throw(DimensionMismatch("control_predictor's link has $(length(values)) entries; it needs " *
                                (has_A ? "$m (the rows of A) or $total" : "$n")))
    absent(k) = k === nothing || ismissing(k) || (k isa AbstractFloat && isnan(k))
    families = length(observations)
    all(k -> absent(k) || (isinteger(k) && 1 <= k <= families), values) ||
        throw(ArgumentError("control_predictor's link must hold family numbers 1 to $families or missing values"))
    return map(enumerate(values)) do (row, k)
        absent(k) && return nothing
        ℓ = observations[Int(k)].likelihood
        defaults = aux_defaults(ℓ)
        value(name) = haskey(aux_data, name) && !isnan(aux_data[name][row]) ? aux_data[name][row] : Float64(defaults[name])
        aux = NamedTuple{keys(defaults)}(map(value, keys(defaults)))
        return (family = Int(k), aux = aux)
    end |> Vector{Link}
end

# R-INLA sets missing values of numeric covariates to zero (inla.na.action).
function missing_as_zero(v::AbstractVector)
    S = nonmissingtype(eltype(v))
    if eltype(v) >: Missing && S <: Real && S !== Union{}
        return S[coalesce(x, zero(S)) for x in v]
    end
    return v
end

"""
    has_term_design(model)

Whether a latent model builds its own columns of the predictor matrix with
[`term_design`](@ref), like spatial models indexed by coordinates. Others
are indexed by the values of a column.
"""
has_term_design(::AbstractLatentModel) = false

# Whether the term `r` builds its own columns from `table` (term_design): a
# spatial model at coordinates, not by node.
designed_term(r::RandomTerm, table) = has_term_design(r.model) && !node_indexed(r.model, r.column, table)
node_indexed(::AbstractLatentModel, column, table) = false

# The LatentTerm, columns of A and summary IDs of one f() term. `layouts`
# holds (locations, N, ngroup, nrep, ids) of the terms compiled so far, for copies.
function compile_term(r::RandomTerm, table, n::Integer, layouts, numerics; indexed::Bool = false)
    r.A === nothing || return compile_matrix_term(r, table, n, numerics)
    if !indexed && designed_term(r, table)
        block, model, ids = term_design(r, r.model, table, n; numerics = numerics)
        options = (; (k => getfield(r, k) for k in LATENT_TERM_OPTIONS if getfield(r, k) !== nothing)...)
        N = nlatent(model)
        (r.group === nothing && r.replicate === nothing) &&
            return LatentTerm(r.name, model; options...), block, ids, (ids, N, 1, 1, ids)
        ng = r.group === nothing ? 1 : something(r.ngroup, index_count(table, r.group, n, r.control_group))
        nr = r.replicate === nothing ? 1 : something(r.nrep, index_count(table, r.replicate, n, nothing))
        block = grouped_block(r, block, N, ng, nr, table, n)
        groupmodel = ng == 1 ? nothing : bind(r.control_group, ng; numerics = numerics)
        ids = grouped_ids(model, ids, ng, nr)
        return LatentTerm(r.name, model; options..., group = groupmodel, nrep = nr), block, ids, (ids, N, ng, nr, ids)
    end
    column = getproperty(table, r.column)
    if r.model isa AbstractCopy
        haskey(layouts, r.model.of) || throw(ArgumentError("f($(r.column)) copies `$(r.model.of)`, which is not a term"))
        locations, N, ng, nr, ids = layouts[r.model.of]
        model = bind(r.model, N * ng * nr)
        groupmodel = nothing
    else
        locations = r.values !== nothing ? collect(r.values) :
            nvalues(r.model) !== nothing ? collect(1:nvalues(r.model)) :
            bound_locations(r.model) !== nothing ? collect(bound_locations(r.model)) : sort(unique(skipmissing(column)))
        model = bind_values(r.model, locations; numerics = numerics)
        N = nlatent(model)
        ng = r.group === nothing ? 1 : something(r.ngroup, index_count(table, r.group, n, r.control_group))
        nr = r.replicate === nothing ? 1 : something(r.nrep, index_count(table, r.replicate, n, nothing))
        groupmodel = ng == 1 ? nothing : bind(r.control_group, ng; numerics = numerics)
        ids = grouped_ids(model, collect(Any, node_ids(model, locations)), ng, nr)
    end
    block = index_block(r, column, locations, N, ng, nr, table, n)
    options = (; (k => getfield(r, k) for k in LATENT_TERM_OPTIONS if getfield(r, k) !== nothing)...)
    term = LatentTerm(r.name, model; options..., group = groupmodel, nrep = nr)
    return term, block, ids, (locations, N, ng, nr, ids)
end

# The rows of a spatial term's projector `block` moved to the blocks of their
# group and replicate (as inla.spde.make.A does).
function grouped_block(r::RandomTerm, block, N, ng, nr, table, n)
    blockt = sparse(block')
    used = [isempty(nzrange(blockt, i)) ? missing : 1 for i in 1:n]
    group = term_index(table, r.group, used, n, ng, "group")
    replicate = term_index(table, r.replicate, used, n, nr, "replicate")
    rows, cols, vals = findnz(block)
    return sparse(rows, cols .+ (group[rows] .- 1) .* N .+ (replicate[rows] .- 1) .* (N * ng), vals, n, N * ng * nr)
end

# The columns of an index-based term: each row's weight at its value's
# location, in its group and replicate.
function index_block(r::RandomTerm, column, locations, N, ng, nr, table, n)
    group = term_index(table, r.group, column, n, ng, "group")
    replicate = term_index(table, r.replicate, column, n, nr, "replicate")
    index = Dict(v => j for (j, v) in enumerate(locations))
    w = term_weights(r, table, n)
    # R-INLA's predictor matrix leaves out zero weights (GMRFLib_preopt_init),
    # the missing ones (R-INLA's NA, set to 0) included.
    rows = [i for i in 1:n if !ismissing(column[i]) && !iszero(w[i])]
    cols = map(rows) do i
        haskey(index, column[i]) || throw(ArgumentError("f($(r.column)): $(column[i]) is not one of the term's values"))
        index[column[i]] + (group[i] - 1) * N + (replicate[i] - 1) * N * ng
    end
    return sparse(rows, cols, Float64[w[i] for i in rows], n, N * ng * nr)
end

"""
    term_block(term, layout, table, n; indexed = false, numerics = ExactNumerics())

The columns of the fitted `f()` term `term` (a [`RandomTerm`](@ref) with
the `layout` it was compiled to, see [`CompiledModel`](@ref)) for the `n`
rows of `table`, under the fit's `numerics`: its effect at new data is
`term_block(...) * x`. Values of an index-based term must be among its
locations; terms given by a matrix `A` cannot be evaluated at new data.
"""
function term_block(r::RandomTerm, layout, table, n::Integer; indexed::Bool = false,
                    numerics::Numerics = ExactNumerics())
    r.A === nothing ||
        throw(ArgumentError("f($(r.name); A = ...) is given by its matrix, so it cannot be evaluated at new data"))
    locations, N, ng, nr, _ = layout
    if !indexed && designed_term(r, table)
        block = first(term_design(r, r.model, table, n; numerics = numerics))
        return r.group === nothing && r.replicate === nothing ? block : grouped_block(r, block, N, ng, nr, table, n)
    end
    column = getproperty(table, r.column)
    known = Set(locations)
    new = findfirst(v -> !ismissing(v) && !(v in known), column)
    new === nothing ||
        throw(ArgumentError("f($(r.name)) has latent values only at the values it was fitted at, as in R-INLA, " *
                            "and $(column[new]) is not one of them; to predict at new values, fit with rows of " *
                            "missing responses at them"))
    return index_block(r, column, locations, N, ng, nr, table, n)
end

# The IDs R-INLA reports for the nodes of a term in ng groups and nr
# replicates: the model's IDs repeated (SPDE models number all nodes).
grouped_ids(model::AbstractLatentModel, ids, ng, nr) = repeat(ids, ng * nr)

# A term given by its matrix A: block A (rows scaled by the weights), model
# bound to A's columns.
function compile_matrix_term(r::RandomTerm, table, n::Integer, numerics)
    (r.group === nothing && r.replicate === nothing && !(r.model isa AbstractCopy)) ||
        throw(ArgumentError("f($(r.name)): `A` does not combine with group, replicate or copy"))
    size(r.A, 1) == n || throw(DimensionMismatch("f($(r.name)): `A` has $(size(r.A, 1)) rows for $n observations"))
    N = size(r.A, 2)
    locations = r.values === nothing ? collect(1:N) : collect(r.values)
    model = has_term_design(r.model) ? with_numerics(r.model, numerics) : bind_values(r.model, locations; numerics = numerics)
    nlatent(model) == N || throw(DimensionMismatch("f($(r.name)): `A` has $N columns for $(nlatent(model)) nodes"))
    ids = has_term_design(model) ? collect(Any, 0:(N - 1)) : collect(Any, locations)
    block = sparse(Diagonal(term_weights(r, table, n)) * r.A)
    options = (; (k => getfield(r, k) for k in LATENT_TERM_OPTIONS if getfield(r, k) !== nothing)...)
    return LatentTerm(r.name, model; options...), block, ids, (ids, N, 1, 1, ids)
end

# The number of groups or replicates: that of a bound group model, else the largest index.
function index_count(table, x, n, model)
    model isa AbstractGroupModel && ngroup(model) > 0 && return ngroup(model)
    return Int(maximum(skipmissing(data_column(table, x, n))))
end

# Group or replicate indices (1 where the term's column is missing, as R-INLA does).
function term_index(table, x, column, n, count, what)
    x === nothing && return ones(Int, n)
    v = data_column(table, x, n)
    length(v) == n || throw(DimensionMismatch("$what must have one entry per observation"))
    return map(1:n) do i
        ismissing(column[i]) && return 1
        ismissing(v[i]) && throw(ArgumentError("$what is missing for observation $i, where the term's index is not"))
        1 <= v[i] <= count || throw(ArgumentError("$what $(v[i]) of observation $i is not in 1:$count"))
        Int(v[i])
    end
end

response_value(v::Real) = Float64(v)
response_value(v::SurvivalTime) = v

# One observation block per family: the rows of family k (all rows for a
# single family) with a response, and the auxiliary data that family uses.
function observation_blocks(family, index, response, aux::AbstractDict, weights; lp_scale = zeros(Int, length(response)))
    families = family isa AbstractVector ? family : [family]
    if index === nothing
        length(families) == 1 || throw(ArgumentError("several families need a `family_index` for the rows"))
        index = ones(Int, length(response))
    end
    all(k -> !ismissing(k) && k in eachindex(families), index) ||
        throw(ArgumentError("`family_index` must give a family number 1 to $(length(families)) for every row"))
    survival = any(v -> v isa SurvivalTime, response)
    family_rows = [[i for i in eachindex(response) if index[i] == k && !ismissing(response[i])] for k in eachindex(families)]
    likelihoods = map(zip(families, family_rows)) do (f, rows)
        y = [response[i] for i in rows]
        f isa AbstractLikelihood && return likelihood_for_data(f, y, keys(aux))
        family = front_end_family(f; survival = survival)
        return Likelihood(family_for_data(family, y, keys(aux)); cure = cure_count(y))
    end
    unused = [name for name in keys(aux) if !any(ℓ -> haskey(aux_defaults(ℓ), name), likelihoods)]
    isempty(unused) || throw(ArgumentError("no family uses the auxiliary data $(Tuple(unused))"))
    return map(enumerate(likelihoods)) do (k, ℓ)
        rows = family_rows[k]
        block_aux = (; (name => v[rows] for (name, v) in aux if haskey(aux_defaults(ℓ), name))...)
        for (name, v) in pairs(block_aux)
            any(isnan, v) && throw(ArgumentError("the auxiliary data `$name` are missing for observations of family $k"))
        end
        ObservationBlock(ℓ, rows, [response[i] for i in rows]; aux = block_aux, weights = weights[rows],
                         lp_scale = lp_scale[rows])
    end
end

# R-INLA's lp.scale: the scale of each observation, a positive integer, or
# none for `missing`, `NaN` and numbers up to 0.
function lp_scale_groups(values)
    return map(values) do v
        (ismissing(v) || (v isa AbstractFloat && isnan(v)) || v <= 0) && return 0
        isinteger(v) || throw(ArgumentError("lp_scale must give integer scale numbers (or missing), not $v"))
        return Int(v)
    end
end

# The scale βₖ of lp.scale's group k (R-INLA's `beta[k] for lp_scale`):
# identity transform, initial value 1, prior N(1, precision 10), with
# `control_lp_scale = (hyper = (thetak = (prior = ..., initial = ..., fixed = ...),),)`.
function lp_scale_hyperparameter(k::Integer, control::NamedTuple)
    name = "beta[$k] for lp_scale"
    h = Hyperparameter(name, IdentityTransform(), GaussianPrior(1.0, 10.0), 1.0)
    hyper = get(control, :hyper, (;))
    spec = hyper isa AbstractDict ? get(hyper, k, get(hyper, "theta$k", nothing)) : get(hyper, Symbol("theta$k"), nothing)
    return override(h, spec)
end

# control.fixed's remove.names: the named columns of the fixed effects' design
# left out, after the expansion of factors (to keep the coding an intercept
# gives, without the intercept), with R-INLA's warning for names not found.
function remove_fixed_effects(X::AbstractMatrix, names::Vector{String}, remove)
    remove === nothing && return X, names
    remove = remove isa AbstractString ? [String(remove)] : collect(String, remove)
    keep = [!(name in remove) for name in names]
    removed = count(!, keep)
    removed < length(remove) &&
        @warn "remove_names asks to remove $(length(remove)) fixed effects, but only $removed are in the model"
    return X[:, keep], names[keep]
end

function fixed_effects(names, control::NamedTuple)
    lookup(x, name, default) = x isa AbstractDict ? get(x, name, get(x, "default", default)) : x
    mean = [name == "(Intercept)" ? get(control, :mean_intercept, 0.0) : lookup(get(control, :mean, 0.0), name, 0.0)
            for name in names]
    prec = [name == "(Intercept)" ? get(control, :prec_intercept, 0.0) : lookup(get(control, :prec, 0.001), name, 0.001)
            for name in names]
    return FixedEffects(names; mean = Float64.(mean), precision = Float64.(prec))
end

"""
    INLAResult

The result of [`inla`](@ref) (and [`bru`](@ref), [`lgcp`](@ref)):
summaries as DataFrames named as in R-INLA (`summary_fixed`,
`summary_random` by term, `summary_hyperpar`, `internal_summary_hyperpar`,
`summary_linear_predictor`, `summary_fitted_values`,
`summary_lincomb_derived`), the log marginal likelihood `mlik`, the model
criteria requested (`dic`, `waic`, `cpo`, `po`, `gcpo`, `residuals`;
`nothing` otherwise, see [`model_criteria`](@ref) and [`model_gcpo`](@ref);
with a predictor matrix their per-observation vectors cover the
observations, R-INLA's `APredictor` rows, as in R-INLA),
and the underlying [`ThetaPosterior`](@ref) and [`LatentPosterior`](@ref).

A model with effects named by labels (inlabru's) also has `iterations`, an
[`IterationHistory`](@ref): its [`BruModel`](@ref) and the history of its
INLA runs (`fit.iterations.states`, `fit.iterations.converged`, ...); the
summaries are those of the last run. `iterations` is `nothing` for R-INLA's
models.

`libraries` records whether an [`INLACompat`](@ref) fit called R-INLA's
libraries (GSL, its Rmath, R's nmath) where R-INLA does, from the companion
package INLACompatGPL, `(gpl = …, rinla_rmath = …, fallbacks = …)` (see
[`numerical_libraries`](@ref)), `fallbacks` whether it took the package's
MIT implementations instead (`INLACompat(fallbacks = true)` without the
companion); it is `nothing` under [`ExactNumerics`](@ref), which calls none.

`args` holds the arguments of an R-INLA model's fit (R-INLA's `.args`:
`(formula = ..., data = ..., kwargs = (...))`, the formula, the data and
the keywords as [`inla`](@ref)`(formula, data; kwargs...)` takes them), so
that it can be refitted ([`refit_cpo`](@ref), [`conflict_pvalues`](@ref)); `nothing`
for other models. It refers to the data given, not a copy: data changed
after the fit change its refits. A fit of a [`JointModel`](@ref) has also
`joint = (model = ..., criteria = ...)`, which [`refit`](@ref) keeps.

`selection` is the [`JointMarginal`](@ref) of the nodes `inla`'s `selection`
selects (`nothing` without one).
"""
struct INLAResult
    compiled::CompiledModel
    theta::ThetaPosterior
    latent::LatentPosterior
    quantiles::Vector{Float64}
    summary_fixed::DataFrame
    summary_random::Dict{String, DataFrame}
    summary_hyperpar::DataFrame
    internal_summary_hyperpar::DataFrame
    summary_linear_predictor::DataFrame
    summary_fitted_values::DataFrame
    summary_lincomb_derived::DataFrame
    mlik::@NamedTuple{integration::Float64, gaussian::Float64}
    dic::Union{Nothing, NamedTuple}
    waic::Union{Nothing, NamedTuple}
    cpo::Union{Nothing, NamedTuple}
    po::Union{Nothing, NamedTuple}
    gcpo::Union{Nothing, NamedTuple}
    residuals::Union{Nothing, Vector{Union{Missing, Float64}}}
    iterations::Union{Nothing, IterationHistory}
    libraries::Union{Nothing, @NamedTuple{gpl::Bool, rinla_rmath::Bool, fallbacks::Bool}}
    args::Union{Nothing, NamedTuple}
    selection::Union{Nothing, JointMarginal}
end

Base.show(io::IO, r::INLAResult) =
    print(io, "INLAResult($(nameof(typeof(r.theta.numerics))), $(counted(length(r.theta.mode), "hyperparameter")))")

# "1 node", "2 nodes".
counted(n::Integer, noun::AbstractString) = "$n $noun$(n == 1 ? "" : "s")"

function Base.show(io::IO, ::MIME"text/plain", r::INLAResult)
    println(io, "INLAResult ($(nameof(typeof(r.theta.numerics)))$(libraries_note(r.libraries)), ",
            "$(counted(length(r.theta.mode), "hyperparameter")))")
    history = r.iterations
    if history !== nothing
        runs = length(history.track) + 1
        println(io, counted(runs, "INLA run"), is_linear(history.model) ? " (linear model)" :
                                               history.converged ? ", converged" : ", not converged")
    end
    println(io, "\nFixed effects:")
    show(io, r.summary_fixed; summary = false, eltypes = false)
    for (name, df) in r.summary_random
        print(io, "\n\nRandom effect $name: $(counted(nrow(df), "node"))")
    end
    if nrow(r.summary_hyperpar) > 0
        println(io, "\n\nHyperparameters:")
        show(io, r.summary_hyperpar; summary = false, eltypes = false)
    end
    print(io, "\n\nlog marginal likelihood: $(r.mlik.integration) (integration), $(r.mlik.gaussian) (Gaussian)")
    r.dic === nothing || print(io, "\nDIC: $(r.dic.dic) (effective parameters $(r.dic.p_eff))")
    r.waic === nothing || print(io, "\nWAIC: $(r.waic.waic) (effective parameters $(r.waic.p_eff))")
end

libraries_note(::Nothing) = ""
function libraries_note(libraries::NamedTuple)
    libraries.gpl || return libraries.fallbacks ? " without INLACompatGPL: MIT fallbacks, R-INLA's results approximately" :
                            " without INLACompatGPL"
    return libraries.rinla_rmath ? " with INLACompatGPL" : " with INLACompatGPL (R's Rmath for R-INLA's)"
end

quantile_names(q) = ["$(p)quant" for p in q]
# Probabilities or values given as a number or a collection, as a vector.
value_vector(x) = x isa Real ? [Float64(x)] : collect(Float64, x)
# R's names of the cdf columns (as.character: 0 as "0", 0.5 as "0.5").
cdf_names(c) = [(isinteger(x) && abs(x) < 1e15 ? string(Int(x)) : string(x)) * "cdf" for x in c]

# `cdf_points(i, map)`, if given, are the values at which row i's cdf
# columns (labelled by `cdf`) take the distribution function.
function summary_table(marginals, maps, numerics, q; names = nothing, ids = nothing, kld = true, cdf = Float64[],
                       cdf_points = nothing)
    rows = Vector{Any}(undef, length(marginals))
    probabilities = Vector{Vector{Float64}}(undef, length(marginals))
    Threads.@threads for i in eachindex(marginals)                # independent rows
        map = maps === nothing ? nothing : maps[i]
        rows[i] = summarise(marginals[i], map, numerics; quantiles = q, kld)
        points = cdf_points === nothing ? cdf : cdf_points(i, map)
        probabilities[i] = isempty(cdf) ? Float64[] : marginal_probabilities(marginals[i], map, numerics, points)
    end
    df = DataFrame()
    names === nothing || (df.name = names)
    ids === nothing || (df.ID = identity.(ids))                 # e.g. Vector{Float64}, as R gives
    df.mean = [r.mean for r in rows]
    df.sd = [r.sd for r in rows]
    for (k, name) in enumerate(quantile_names(q))
        df[!, name] = [r.quantiles[k] for r in rows]
    end
    df.mode = [r.mode for r in rows]
    for (k, name) in enumerate(cdf_names(cdf))
        df[!, name] = [p[k] for p in probabilities]
    end
    kld && (df.kld = [r.kld for r in rows])
    return df
end

# P(X ≤ c) at each of the values `c`, inverting the quantile function of the
# summary's quantiles: R-INLA's under INLACompat (inla_probability), the
# exact distribution function otherwise.
marginal_probabilities(density::INLADensity, map, ::INLACompat, c) = [inla_probability(density, x, map) for x in c]
marginal_probabilities(density, map, numerics, c) =
    [Float64(Distributions.cdf(result_marginal(density, map, numerics), x)) for x in c]

# R-INLA's zero-padded row labels (inla.num): Predictor.01, ..., Predictor.20,
# and a single one to ten digits, Predictor.0000000001.
padded(prefix, n) = ["$prefix$(lpad(i, n == 1 ? 10 : ndigits(n), '0'))" for i in 1:n]

"""
    LinearCombinations

Linear combinations of the latent effects given by the effects' names, from
[`LinearCombinations`](@ref), for the keyword `lincombs` of [`inla`](@ref). Each
effect's weights are stored as R-INLA keeps them (see `LinearCombinations`).
"""
struct LinearCombinations
    names::Vector{String}
    effects::Vector{Pair{String, SparseMatrixCSC{Float64, Int}}}
end

"""
    LinearCombinations(effect => weights, ...)

R-INLA's `inla.make.lincombs`: `k` linear combinations of the latent
effects, one per row of the weights. Each effect is named as in the model,
a fixed effect by its name (`"(Intercept)"`, `"x"`) and an `f()` term by its
name, and its weights are a vector of `k` numbers (an effect with one node)
or a `k × n` matrix for a term with `n` nodes, in the order of its IDs
(or with fewer columns, for its first nodes, as R-INLA allows: the first
half of a [`BYM2`](@ref) term, say).
`"Predictor"` combines the rows of the linear predictor (with
`control_predictor`'s `A`, its `Predictor` rows; `"APredictor"` its
`APredictor` rows), which R-INLA expands into the latent nodes through the
rows of the predictor matrix, as does the package.
Missing and `NaN` weights count as zero, as R's `NA`. As R-INLA, the
combinations keep the zero weights of a vector and those stored in a sparse
matrix, but not those of a dense matrix; a zero weight changes no
combination, only, under [`INLACompat`](@ref), the rounding of R-INLA's
computation of their variances. The combinations are named `"lc01"`,
`"lc02"`, … as in R-INLA; pass them as `lincombs` and read them from
`summary_lincomb_derived` and `marginals_lincomb_derived`.

```julia
# The intercept plus each of the 21 nodes of the term "year".
lc = LinearCombinations("(Intercept)" => ones(21), "year" => Matrix(1.0I, 21, 21))
fit = inla(@inlaformula(y ~ 1 + f(year, RW1())), df; family = Poisson(), lincombs = lc)
```
"""
function LinearCombinations(effects::Pair...)
    isempty(effects) && throw(ArgumentError("LinearCombinations needs at least one effect"))
    weight(x) = ismissing(x) || isnan(x) ? 0.0 : Float64(x)
    weights = Pair{String, SparseMatrixCSC{Float64, Int}}[]
    for (name, w) in effects
        W = if w isa AbstractVector
            v = map(weight, collect(w))
            SparseMatrixCSC(length(v), 1, [1, length(v) + 1], collect(1:length(v)), v)
        elseif w isa AbstractSparseMatrix
            S = SparseMatrixCSC{Float64, Int}(copy(w))       # its stored entries, explicit zeros included
            nonzeros(S) .= weight.(nonzeros(S))
            S
        else
            sparse(map(weight, Matrix(w)))
        end
        push!(weights, String(name) => W)
    end
    k = size(last(first(weights)), 1)
    all(size(last(p), 1) == k for p in weights) ||
        throw(DimensionMismatch("the weights of every effect need one row per linear combination"))
    return LinearCombinations(lincomb_names(k), weights)
end

# R-INLA's names of k linear combinations (inla.num: zero-padded to the width
# of k, or of 10 digits for a single one).
lincomb_names(k::Integer) = k == 1 ? ["lc0000000001"] : padded("lc", k)

"""
    lincomb_matrix(lincombs, compiled)

The `nlatent × k` matrix of the linear combinations `lincombs` (`nothing`, a
matrix, or a [`LinearCombinations`](@ref) resolved by the effects' names in
the compiled model) and their names.
"""
lincomb_matrix(::Nothing, compiled) = spzeros(nlatent(compiled.model), 0), String[]
lincomb_matrix(L::AbstractMatrix, compiled) = L, ["lc$k" for k in 1:size(L, 2)]

function lincomb_matrix(lc::LinearCombinations, compiled)
    model = compiled.model
    k = length(lc.names)
    nA, npred = compiled.n_apredictor, npredictor(model)
    predictor = Dict("Predictor" => (nA + 1):npred)
    nA > 0 && (predictor["APredictor"] = 1:nA)
    # Each combination's entries, numbered as R-INLA numbers them: the
    # predictor's rows (APredictor, then Predictor), then the latent nodes.
    entries = [Tuple{Int, Float64}[] for _ in 1:k]
    for (name, W) in lc.effects
        term = findfirst(t -> t.name == name, model.terms)
        fixed = findfirst(==(name), compiled.fixed_names)
        index = haskey(predictor, name) ? predictor[name] :
            term !== nothing ? npred .+ model.ranges[term] : fixed !== nothing ? npred .+ model.ranges[end][fixed:fixed] :
            throw(ArgumentError("LinearCombinations: no effect named \"$name\"; the effects are " *
                                join(repr.([sort(collect(keys(predictor))); [t.name for t in model.terms];
                                            compiled.fixed_names]), ", ")))
        size(W, 2) <= length(index) ||
            throw(DimensionMismatch("LinearCombinations: \"$name\" has $(length(index)) nodes but " *
                                    "$(size(W, 2)) columns of weights"))
        for c in axes(W, 2), q in nzrange(W, c)
            push!(entries[rowvals(W)[q]], (index[c], nonzeros(W)[q]))
        end
    end
    # inla.c: in order of their numbers, a predictor row adds its weight times
    # the row's coefficients to the latent nodes, a node its weight, each node
    # summing what it gets in that order (GMRFLib_idxval_addto).
    At = sparse(model.A')
    I, J, V = Int[], Int[], Float64[]
    for (r, e) in enumerate(entries)
        nodes, weights = Int[], Float64[]
        function add!(j, w)
            p = findfirst(==(j), nodes)
            p === nothing ? (push!(nodes, j); push!(weights, w)) : (weights[p] += w)
        end
        for (g, w) in sort!(e; by = first)
            if g <= npred
                for q in nzrange(At, g)
                    add!(rowvals(At)[q], w * nonzeros(At)[q])
                end
            else
                add!(g - npred, w)
            end
        end
        append!(I, nodes); append!(J, fill(r, length(nodes))); append!(V, weights)
    end
    return sparse(I, J, V, nlatent(model), k), lc.names
end

"""
    inla(formula, data; random = RandomTerm[], family = Normal(), numerics = ExactNumerics(),
         design = GridDesign(), cmin = -Inf, quantiles = (0.025, 0.5, 0.975), cdf = (), lincombs = nothing,
         vb = nothing, dic = false, waic = false, cpo = false, po = false, gcpo = false,
         residuals = false, control_mode = nothing, control_inla = nothing, selection = nothing, kwargs...)

Fit a latent Gaussian model by INLA: the response and fixed effects from the
StatsModels `formula`, the latent terms `random` ([`RandomTerm`](@ref)s), and
the observation model `family` (or a vector of families with
`family_index`; or [`CoxPH`](@ref) for a Cox model), with `data` any
Tables.jl table. Other keywords
(`family_index`, `E`, `Ntrials`, `scale`, `aux`, `weights`, `offset`,
`control_fixed`, `control_predictor`) go to [`compile`](@ref); with
`control_predictor = (A = A,)` (or an [`INLAStack`](@ref) as `data`) the
summaries list R-INLA's `APredictor` rows (the observations) before its
`Predictor` rows. `lincombs` are linear combinations of the latent effects,
from [`LinearCombinations`](@ref) (or a sparse `nlatent × k` matrix). `vb` sets
R-INLA's variational-Bayes corrections (`control.vb`): `true` or `false`
overrides R-INLA's rule for the correction of the latent means (on unless
all data are Gaussian), `vb = :variance` corrects the variances too, and a
`NamedTuple` gives `control.vb`'s options, e.g. `vb = (strategy = :variance,
f_enable_limit = (10, 6, 1024, 768))` (see [`VBOptions`](@ref)). Use
`numerics = INLACompat()` to reproduce R-INLA.

With `control_fixed = (correlation_matrix = true,)` (R-INLA's
`control.fixed = list(correlation.matrix = TRUE)`) a linear combination of
each fixed effect, named after it, follows those of `lincombs`. The
covariance and correlation matrices of the linear combinations are the fit's
`lincomb_derived_covariance_matrix` and `lincomb_derived_correlation_matrix`
(R-INLA's `misc`'s), in the order of `summary_lincomb_derived`.

`selection` selects latent nodes for R-INLA's joint approximation of them,
the fit's `selection` (a [`JointMarginal`](@ref)): pairs of an effect's name
(a term or a fixed effect) and the indices of its nodes, in order, as
R-INLA's named list, e.g. `selection = ["t" => [5, 2], "x" => 1]` or
`(x = 1, t = [5, 2])`. As in R-INLA, each node becomes a linear combination,
after those of `lincombs`, which the summaries then leave out.

`quantiles` are the probabilities of the summaries' quantile columns, and
`cdf` values `c` at which the summaries of the fixed effects, the terms, the
linear predictors, the fitted values and the linear combinations give
`P(X ≤ c)`, each on its table's scale, in columns `"<c>cdf"` (R-INLA's
`control.fixed` and `control.predictor` option `cdf`). They invert the
quantile columns' function, so that the probability at a reported quantile
is its level: under `INLACompat` R-INLA's quantile function, by bisection
([`inla_probability`](@ref IntegratedNestedLaplaceApproximation.inla_probability)),
otherwise the exact distribution function. R-INLA's own cdf columns come
from a Newton iteration that is wrong for its spline densities, which both
numerics correct. `control_fixed`'s and `control_predictor`'s `quantiles`
and `cdf`, and an `f()` term's `quantiles`, replace them for the fixed
effects, for the linear predictors and fitted values, and for the term, as
in R-INLA (whose `f()` no longer takes `cdf`); with `control_predictor`'s
`cdf` the fitted values take `P(g⁻¹(η) ≤ g⁻¹(c))`, in columns labelled by
`g⁻¹(c)`, as R-INLA's do.

The model criteria are R-INLA's `control.compute` flags: `dic`, `waic`, `cpo`,
`po` and `gcpo` (`true` or [`GCPOOptions`](@ref)). `residuals = true` adds
deviance residuals (and turns on `dic` and `po`).

`control_mode` is R-INLA's `control.mode`, a `NamedTuple` with `theta` (the
internal hyperparameters), `x` (the latent field), `restart` and `fixed`, or
`result`, a previous fit (see [`theta_posterior_from_mode`](@ref
IntegratedNestedLaplaceApproximation.theta_posterior_from_mode)): with
`restart = true` (the default) the mode search starts there; with
`restart = false`, `theta` is taken as the mode; with `fixed = true` the
hyperparameters are known, fixed at `theta`. For example
`inla(formula, data; control_mode = (result = fit, restart = false))`
continues from `fit`'s mode.

`control_inla` is R-INLA's `control.inla`, a `NamedTuple` of its entries
with `_` for `.`, for example `control_inla = (h = 0.002, tolerance = 0.001,
optimise_strategy = "plain", stencil = 7, dz = 0.5)`: the θ optimiser's
settings, the Newton iterations' tolerance, damping and finite differences,
the hyperparameters' marginals (`dz`, `interpolator`), `cpo_diff`, and
GMRFLib's `reordering` and `constr_marginal_diagonal` for the whole fit
(see [`ControlINLA`](@ref) for every entry, its meaning and which apply
under `ExactNumerics`). `cmin` can be given there too. [`refit`](@ref)
refits with the tighter settings of R-INLA's `inla.rerun`. `safe` is
R-INLA's `safe` (default `true`): under [`INLACompat`](@ref), a fit whose
Hessian of the hyperparameters' log posterior had negative eigenvalues, so
that R-INLA made it diagonal (the covariance of the hyperparameters is
diagonal and not the identity), is fitted again from its mode by `refit`,
once, as R-INLA's safe mode does ("rerun to try to solve negative
eigenvalue(s) in the Hessian"); `safe = false` keeps the first fit, as
R-INLA's `safe = FALSE`. `ExactNumerics` ignores it.

This is the programmatic form of R-INLA's model; formulas of
[`@inlaformula`](@ref) (`inla(@inlaformula(y ~ 1 + x + f(g, IID())), data; ...)`)
build on it.
"""
inla(formula::StatsModels.FormulaTerm, data; kwargs...) = fit_dynamically(fit_formula_term, formula, data; kwargs...)

function fit_formula_term(formula::StatsModels.FormulaTerm, data; random::AbstractVector = RandomTerm[],
                          family = Normal(), numerics::Numerics = ExactNumerics(), design::IntegrationDesign = GridDesign(),
                          cmin::Real = -Inf, quantiles = (0.025, 0.5, 0.975), cdf = (), lincombs = nothing, vb = nothing,
                          dic::Bool = false, waic::Bool = false, cpo::Bool = false, po::Bool = false, gcpo = false,
                          residuals::Bool = false, control_mode::Union{Nothing, NamedTuple} = nothing,
                          control_inla::Union{Nothing, NamedTuple} = nothing, selection = nothing, safe::Bool = true,
                          kwargs...)
    family isa CoxPH &&
        return with_fit_numerics(numerics) do
            coxph(formula, data, family; random = random, numerics = numerics, design = design, cmin = cmin,
                  quantiles = quantiles, cdf = cdf, lincombs = lincombs, vb = vb, dic = dic, waic = waic, cpo = cpo,
                  po = po, gcpo = gcpo, residuals = residuals, control_mode = control_mode, control_inla = control_inla,
                  selection = selection, safe = safe, kwargs...)
        end
    fit = with_fit_numerics(numerics) do
        control, θcmin = fit_control(control_inla, cmin, numerics)
        with_gmrflib_settings(control, numerics) do
            compiled = compile(formula, data; random = random, family = family, numerics = numerics, kwargs...)
            combinations = fixed_effect_lincombs(lincombs, compiled, get(kwargs, :control_fixed, (;)))
            picked = selection === nothing ? nothing : selected_nodes(compiled, selection)
            picked === nothing || (combinations = selection_lincombs(combinations, compiled, picked))
            tp = if control_mode === nothing
                theta_posterior(compiled.model; numerics = numerics, design = design, cmin = θcmin, control = control)
            else
                model, tp = theta_posterior_from_mode(compiled.model, control_mode; numerics, design, cmin = θcmin,
                                                      control_inla = control)
                compiled = with_model(compiled, model)
                tp
            end
            args = (formula = formula, data = data,
                    kwargs = (; random, family, numerics, design, cmin, quantiles, cdf, lincombs, vb, dic, waic, cpo,
                              po, gcpo, residuals, control_mode, control_inla, selection, kwargs...))
            r = inla_result(compiled, tp; quantiles = quantiles, cdf = cdf, lincombs = combinations, vb = vb,
                            dic = dic, waic = waic, cpo = cpo, po = po, gcpo = gcpo, residuals = residuals,
                            args = args, control_fixed = get(kwargs, :control_fixed, (;)),
                            control_predictor = get(kwargs, :control_predictor, (;)))
            return picked === nothing ? r : with_selection(r, picked)
        end
    end
    # R-INLA's safe mode (inla.core.safe): a Hessian made diagonal for its negative eigenvalues, run again from the
    # mode, once.
    return safe && numerics isa INLACompat && diagonal_hessian(fit) ? inla_refit(fit; safe = false) : fit
end

# The compiled model with another latent Gaussian model of the same layout
# (its hyperparameters fixed by control_mode).
with_model(c::CompiledModel, model::LatentGaussianModel) =
    CompiledModel(model, c.fixed_names, c.term_values, c.response, c.n_apredictor, c.links, c.fixed_terms, c.random,
                  c.layouts, c.indexed)

"""
    inla_result(compiled, θposterior; quantiles = (0.025, 0.5, 0.975), cdf = (), lincombs = nothing, vb = nothing,
                dic = false, waic = false, cpo = false, po = false, gcpo = false, residuals = false,
                iterations = nothing, args = nothing)

The [`INLAResult`](@ref) of a compiled model from the posterior of its
hyperparameters: the latent marginals, R-INLA's summaries and the requested
criteria (see [`inla`](@ref)). `iterations` is the [`IterationHistory`](@ref)
of an inlabru model, `args` the arguments of an R-INLA model's fit.
"""
inla_result(compiled::CompiledModel, tp::ThetaPosterior; kwargs...) =
    with_numerics(() -> fit_result(compiled, tp; kwargs...), tp.numerics)

function fit_result(compiled::CompiledModel, tp::ThetaPosterior; quantiles = (0.025, 0.5, 0.975), cdf = (),
                    lincombs = nothing, vb = nothing, dic::Bool = false, waic::Bool = false, cpo::Bool = false,
                    po::Bool = false, gcpo = false, residuals::Bool = false,
                    iterations::Union{Nothing, IterationHistory} = nothing,
                    @nospecialize(args::Union{Nothing, NamedTuple} = nothing), control_fixed::NamedTuple = (;),
                    control_predictor::NamedTuple = (;))
    # `args` (the formula, data and keywords, for refits) is only stored: not
    # specialising on it compiles the summaries once for every formula.
    model = compiled.model
    numerics = tp.numerics
    L, lincomb_labels = lincomb_matrix(lincombs, compiled)
    latent = latent_posterior(model, tp; vb = vb, lincombs = L,
                              links = compiled.links)
    q, c = value_vector(quantiles), value_vector(cdf)
    # The fixed effects' and the predictors' own quantiles and cdf values
    # (control.fixed, control.predictor), and the terms' own quantiles (f()).
    qf, cf = (value_vector(get(control_fixed, k, d)) for (k, d) in ((:quantiles, q), (:cdf, c)))
    qp, cp = (value_vector(get(control_predictor, k, d)) for (k, d) in ((:quantiles, q), (:cdf, c)))
    term_quantiles(k) = k <= length(compiled.random) ? something(compiled.random[k].quantiles, q) : q
    summary_fixed = summary_table(latent.latent[model.ranges[end]], nothing, numerics, qf; names = compiled.fixed_names,
                                  cdf = cf)
    term_table(k) = summary_table(latent.latent[model.ranges[k]], nothing, numerics, term_quantiles(k);
                                  ids = compiled.term_values[k], cdf = c)
    summary_random = Dict{String, DataFrame}(term.name => term_table(k) for (k, term) in enumerate(model.terms))
    summary_hyperpar = summary_table(tp.marginals, tp.transforms, numerics, q; names = theta_names(model; user = true),
                                     kld = false)
    internal = summary_table(tp.marginals, nothing, numerics, q; names = theta_names(model), kld = false)
    nA = compiled.n_apredictor
    names = vcat(padded("APredictor.", nA), padded("Predictor.", npredictor(model) - nA))
    summary_linear_predictor = summary_table(latent.predictor, nothing, numerics, qp; names = names, cdf = cp)
    # With control_predictor's cdf, R-INLA's fitted values take P(g⁻¹(η) ≤ g⁻¹(c)),
    # labelled by the first row's g⁻¹(c) as R writes it.
    label(x) = numerics isa INLACompat ? r_character_value(x) : r_character_value(MITBackend(), x)
    fitted_cdf, fitted_points = if haskey(control_predictor, :cdf) && !isempty(latent.fitted_maps)
        [label(Float64(map_value(first(latent.fitted_maps), x))) for x in cp],
        (i, map) -> [map_value(map, x) for x in cp]
    else
        cp, nothing
    end
    summary_fitted_values = summary_table(latent.predictor, latent.fitted_maps, numerics, qp;
                                          names = "fitted." .* names, kld = false, cdf = fitted_cdf,
                                          cdf_points = fitted_points)
    summary_lincomb = summary_table(latent.lincombs, nothing, numerics, q; names = lincomb_labels, cdf = c)
    criteria = model_criteria(model, tp, latent; dic = dic || residuals, waic = waic, cpo = cpo, po = po || residuals)
    nA > 0 && (criteria = apredictor_criteria(criteria, nA))
    gcpo_result = gcpo === false ? nothing : model_gcpo(model, tp, latent, gcpo === true ? GCPOOptions() : gcpo)
    nA > 0 && gcpo_result !== nothing && (gcpo_result = apredictor_gcpo(gcpo_result, nA))
    return INLAResult(compiled, tp, latent, q, summary_fixed, summary_random, summary_hyperpar, internal,
                      summary_linear_predictor, summary_fitted_values, summary_lincomb, tp.log_marginal_likelihood,
                      criteria.dic, criteria.waic, criteria.cpo, criteria.po, gcpo_result, criteria.residuals,
                      iterations, fit_libraries(numerics), args, nothing)
end

# With a predictor matrix, R-INLA reports the per-observation criteria of its
# observations, the APredictor rows, alone.
function apredictor_criteria(c::NamedTuple, nA::Integer)
    function rows(x, fields)
        x === nothing && return nothing
        return merge(x, NamedTuple{fields}(map(f -> getfield(x, f)[1:nA], fields)))
    end
    return (dic = rows(c.dic, (:family, :local_dic, :local_dic_sat, :local_p_eff)),
            waic = rows(c.waic, (:local_waic, :local_p_eff)), cpo = rows(c.cpo, (:cpo, :pit, :failure)),
            po = rows(c.po, (:po,)), residuals = c.residuals === nothing ? nothing : c.residuals[1:nA])
end

apredictor_gcpo(g::NamedTuple, nA::Integer) =
    merge(g, (gcpo = g.gcpo[1:nA], pit = g.pit[1:nA], kld = g.kld[1:nA], mean = g.mean[1:nA], sd = g.sd[1:nA],
              groups = g.groups[1:nA]))

# The number of cure covariates of survival responses (all the same).
function cure_count(y)
    counts = unique(length(v.cure) for v in y if v isa SurvivalTime)
    length(counts) <= 1 || throw(ArgumentError("survival responses must all have the same number of cure covariates"))
    return isempty(counts) ? 0 : only(counts)
end
