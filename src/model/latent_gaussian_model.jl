"""
    LatentGaussianModel(terms, fixed, A, observations; offset, constraints, n_apredictor = 0,
                        lp_scale = Hyperparameter[], theta_prior = nothing, gaussian_check = true)

A latent Gaussian model ready for inference.

* The latent field is `x = (x⁽¹⁾, …, x⁽ᴷ⁾, β)`: one block per
  [`LatentTerm`](@ref) in order, then the fixed effects `β`
  ([`FixedEffects`](@ref)).
* The linear predictor is `η = A x + offset`, with one row per data point
  (rows without observations are predictions).
* `observations` is a vector of [`ObservationBlock`](@ref)s covering the
  observed rows.
* The hyperparameters `θ` are the free hyperparameters of the likelihoods (in
  order), then those of the terms (in order), then the scales of `lp_scale`,
  as in R-INLA.
* `lp_scale` are hyperparameters `βₖ` that scale the linear predictor in the
  likelihood (R-INLA's `lp.scale`): an observation whose block gives it
  scale `k` (its `lp_scale`, [`ObservationBlock`](@ref)) has the likelihood
  `π(y | offset + βₖ (A x))`. The reported linear predictor stays `A x +
  offset`.
* The constraints `C x = e` collect the terms' constraints, plus any global
  `constraints` given.
* `theta_prior`, if given, is a joint prior of all the free hyperparameters,
  which replaces their own priors (R-INLA's `control.update`, see
  [`ThetaUpdatePrior`](@ref), or `control.expert`'s `jp`, see
  [`ExpertJointPrior`](@ref)): `logdensity(theta_prior, θ, numerics)`.
* With a `control.predictor` matrix `pA`, `A = [pA A₀; A₀]`: the first
  `n_apredictor` rows are R-INLA's `APredictor` (the observations), the rest
  its `Predictor`.
* `gaussian_check = false` treats Gaussian observations with the identity
  link as any others (R-INLA's `control.expert\$disable.gaussian.check`):
  Newton iterations rather than one exact step, and the VB correction (see
  [`gaussian_data`](@ref IntegratedNestedLaplaceApproximation.gaussian_data)).

The sparsity pattern of the posterior precision `Q_p(θ) + Aᵀ diag(c) A` is
fixed when the model is built, so the symbolic Cholesky analysis is shared by
every `θ`.
"""
struct LatentGaussianModel
    terms::Vector{LatentTerm}
    fixed::FixedEffects
    ranges::Vector{UnitRange{Int}}
    A::SparseMatrixCSC{Float64, Int}
    offset::Vector{Float64}
    observations::Vector{ObservationBlock}
    constraints::LinearConstraints
    hyper::Vector{Vector{Hyperparameter}}
    free::Vector{Tuple{Int, Int}}
    structure::PrecisionStructure
    n_apredictor::Int
    theta_prior::Any
    gaussian_check::Bool
end

LatentGaussianModel(terms, fixed, ranges, A, offset, observations, constraints, hyper, free, structure,
                    n_apredictor::Integer = 0, theta_prior = nothing) =
    LatentGaussianModel(terms, fixed, ranges, A, offset, observations, constraints, hyper, free, structure, n_apredictor,
                        theta_prior, true)

# The model with another joint prior of all its hyperparameters.
with_theta_prior(m::LatentGaussianModel, prior) =
    LatentGaussianModel(m.terms, m.fixed, m.ranges, m.A, m.offset, m.observations, m.constraints, m.hyper, m.free,
                        m.structure, m.n_apredictor, prior, m.gaussian_check)

function LatentGaussianModel(terms::AbstractVector{<:LatentTerm}, fixed::FixedEffects,
                             A::AbstractMatrix, observations::AbstractVector{<:ObservationBlock};
                             offset::AbstractVector = zeros(size(A, 1)),
                             constraints::Union{Nothing, LinearConstraints} = nothing, n_apredictor::Integer = 0,
                             lp_scale::AbstractVector{<:Hyperparameter} = Hyperparameter[], theta_prior = nothing,
                             gaussian_check::Bool = true)
    terms = share_copy_hyperparameters(terms)
    ranges = UnitRange{Int}[]
    start = 1
    for t in terms
        push!(ranges, start:(start + nlatent(t) - 1))
        start += nlatent(t)
    end
    push!(ranges, start:(start + nlatent(fixed) - 1))
    N = last(ranges[end])
    size(A, 2) == N || throw(DimensionMismatch("A has $(size(A, 2)) columns, the latent field has $N"))
    length(offset) == size(A, 1) || throw(DimensionMismatch("offset must have one entry per row of A"))
    for b in observations, r in b.rows
        1 <= r <= size(A, 1) || throw(ArgumentError("observation row $r is not a row of A"))
    end
    all_constraints = latent_constraints(terms, ranges, N, constraints)
    nscale = maximum(b -> maximum(b.lp_scale; init = 0), observations; init = 0)
    nscale <= length(lp_scale) ||
        throw(ArgumentError("an observation takes lp.scale $nscale, but the model has $(length(lp_scale)) scales"))
    hyper = vcat([collect(Hyperparameter, hyperparameters(b.likelihood)) for b in observations],
                 [collect(Hyperparameter, hyperparameters(t)) for t in terms],
                 isempty(lp_scale) ? Vector{Hyperparameter}[] : [collect(Hyperparameter, lp_scale)])
    free = [(c, j) for (c, hs) in enumerate(hyper) for (j, h) in enumerate(hs) if !h.fixed]
    model_terms = collect(LatentTerm, terms)
    nobs = length(observations)
    structure = PrecisionStructure(model_terms, fixed, ranges, sparse(A), observations,
                                   [[h.initial for h in hs] for hs in hyper][(nobs + 1):(nobs + length(terms))];
                                   supports = term_supports(model_terms, ranges))
    return LatentGaussianModel(model_terms, fixed, ranges, sparse(A), Vector{Float64}(offset),
                               collect(ObservationBlock, observations), all_constraints, hyper, free, structure,
                               Int(n_apredictor), theta_prior, gaussian_check)
end

# Latent indices on which each term's precision acts: its own range, or for
# a copy the range of the copied term followed by its own.
function term_supports(terms, ranges)
    return map(enumerate(terms)) do (k, t)
        of = copied_term(t.model)
        of === nothing && return collect(ranges[k])
        j = findfirst(u -> u.name == of, terms)
        (j === nothing || j == k) && throw(ArgumentError("term `$(t.name)` copies `$of`, which is not a term of the model"))
        nlatent(terms[j]) == nlatent(t) ||
            throw(DimensionMismatch("term `$(t.name)` has $(nlatent(t)) nodes but `$of` has $(nlatent(terms[j]))"))
        vcat(ranges[j], ranges[k])
    end
end

function latent_constraints(terms, ranges, N, extra)
    rows = SparseMatrixCSC{Float64, Int}[]
    e = Float64[]
    for (t, r) in zip(terms, ranges)
        isempty(t.constraints) && continue
        C = spzeros(nconstraints(t.constraints), N)
        C[:, r] = t.constraints.C
        push!(rows, C)
        append!(e, t.constraints.e)
    end
    if extra !== nothing && !isempty(extra)
        size(extra.C, 2) == N || throw(DimensionMismatch("global constraints must act on all $N latent variables"))
        push!(rows, extra.C)
        append!(e, extra.e)
    end
    isempty(rows) && return LinearConstraints(N)
    return LinearConstraints(reduce(vcat, rows), e)
end

"""
    rinla_constraint_order(model)

The rows of `model.constraints` in R-INLA's order (`GMRFLib_preopt_init`): the
plain sum-to-zero constraints of the terms (`f_sumzero`, see
[`LatentTerm`](@ref)), then the terms' other constraints, then the global
ones, each group in term order. The constrained solves round differently in
another order.
"""
function rinla_constraint_order(model::LatentGaussianModel)
    sumzero, other = Int[], Int[]
    row = 0
    for t in model.terms
        nc = nconstraints(t.constraints)
        nc == 0 && continue
        t.sumzero && push!(sumzero, row + 1)
        append!(other, (row + (t.sumzero ? 2 : 1)):(row + nc))
        row += nc
    end
    return [sumzero; other; (row + 1):nconstraints(model.constraints)]
end

nlatent(m::LatentGaussianModel) = size(m.A, 2)
npredictor(m::LatentGaussianModel) = size(m.A, 1)

"""
    ntheta(model)

Number of free hyperparameters.
"""
ntheta(m::LatentGaussianModel) = length(m.free)

"""
    initial_theta(model)

Initial values of the free hyperparameters (internal scale).
"""
initial_theta(m::LatentGaussianModel) = [m.hyper[c][j].initial for (c, j) in m.free]

"""
    theta_names(model; user = false)

R-INLA's names of the free hyperparameters on the internal (or user) scale:
a likelihood's names as the family gives them, with "[k]" appended for the
k-th likelihood when k > 1 (e.g. "Precision for the Gaussian
observations[2]"), and a term's qualified by the term ("Log precision for g",
see `qualified_name`).
"""
function theta_names(m::LatentGaussianModel; user::Bool = false)
    nobs = length(m.observations)
    function name(c, j)
        h = m.hyper[c][j]
        label = user ? h.user_name : h.name
        c > nobs + length(m.terms) && return label
        c > nobs && return qualified_name(label, m.terms[c - nobs].name)
        return c == 1 ? label : "$label[$c]"
    end
    return [name(c, j) for (c, j) in m.free]
end

# R-INLA's "<name> for <owner>", or the owner substituted for `{}` in names
# such as "Log precision for {} (idd component)".
qualified_name(name, owner) = occursin("{}", name) ? replace(name, "{}" => owner) : "$name for $owner"

"""
    component_theta(model, θ)

Full internal hyperparameter vectors of every component (likelihood blocks,
then terms), with fixed hyperparameters at their initial values. A
[`Copy`](@ref) with `same_as` takes the `β` of the copy it names.
"""
function component_theta(m::LatentGaussianModel, θ::AbstractVector)
    length(θ) == ntheta(m) || throw(DimensionMismatch("θ must have length $(ntheta(m))"))
    full = [Vector{eltype(θ)}([h.initial for h in hs]) for hs in m.hyper]
    for (k, (c, j)) in enumerate(m.free)
        full[c][j] = θ[k]
    end
    nobs = length(m.observations)
    for (k, t) in enumerate(m.terms)            # copies sharing another copy's β (same_as)
        if t.model isa Copy && t.model.same_as !== nothing
            full[nobs + k][1] = full[nobs + shared_copy_index(m.terms, k)][1]
        end
    end
    return full
end

"""
    log_hyperprior(model, θ, numerics)

Sum of the log priors of the free hyperparameters. A hyperparameter with a
[`JointPrior`](@ref) contributes that prior, of it and the hyperparameters
after it in its component, if any of those it covers is free. A model's
`theta_prior` replaces them all.
"""
function log_hyperprior(m::LatentGaussianModel, θ::AbstractVector, numerics::Numerics = ExactNumerics())
    m.theta_prior === nothing || return logdensity(m.theta_prior, θ, numerics)
    total = sum((logdensity(m.hyper[c][j].prior, θ[k], numerics) for (k, (c, j)) in enumerate(m.free)
                 if !(m.hyper[c][j].prior isa JointPrior)); init = 0.0)
    any(hs -> any(h -> h.prior isa JointPrior, hs), m.hyper) || return total
    full = component_theta(m, θ)
    for (c, hs) in enumerate(m.hyper), (j, h) in enumerate(hs)
        h.prior isa JointPrior && joint_prior_free(hs, j) &&
            (total += logdensity(h.prior, joint_prior_theta(full[c], j), numerics))
    end
    return total
end

# Whether any of the hyperparameters that the JointPrior of a component's
# hyperparameter j covers is free; the values it takes, those of the
# component from j on (all of them, a group model's included, for the first).
joint_prior_covered(hs::AbstractVector{Hyperparameter}, j::Integer) =
    hs[j:(j - 1 + min(joint_size(hs[j].prior), length(hs) - j + 1))]
joint_prior_free(hs::AbstractVector{Hyperparameter}, j::Integer) = any(h -> !h.fixed, joint_prior_covered(hs, j))
joint_prior_theta(θ::AbstractVector, j::Integer) = j == 1 ? θ : θ[j:end]
joint_prior_partly_fixed(hs::AbstractVector{Hyperparameter}, j::Integer) =
    any(h -> h.fixed, joint_prior_covered(hs, j)) && any(h -> !h.fixed, joint_prior_covered(hs, j))

"""
    prior_linear_term(model, full, numerics = ExactNumerics())

The linear term `b_p` of the canonical form of the latent prior,
`log π(x | θ) = -½ xᵀQ_p x + b_pᵀx + const`, for the full component
hyperparameters `full` ([`component_theta`](@ref)): `(Q + dI)μ` on the
nodes of terms with a prior mean ([`prior_mean`](@ref)), `Q m` on the fixed
effects, and zero elsewhere.
"""
function prior_linear_term(m::LatentGaussianModel, full, numerics::Numerics = ExactNumerics())
    nobs = length(m.observations)
    T = mapreduce(eltype, promote_type, full; init = Float64)
    b = zeros(T, nlatent(m))
    for (k, t) in enumerate(m.terms)
        has_prior_mean(t.model) && (b[m.ranges[k]] .+= first(prior_linear_term(t, full[nobs + k], numerics)))
    end
    b[m.ranges[end]] .= linear_term(m.fixed)
    return b
end

"""
    compat_mean_constant(model, full)

The constant `-½ Σᵢ bᵢμᵢ` of the terms with a prior mean, as `GMRFLib_bnew`
sums it over the latent nodes ([`prior_linear_term`](@ref) under
[`INLACompat`](@ref)). R-INLA adds it to the Laplace approximation's value
before `extra()`'s priors and constants; `-0.0` without such terms.
"""
function compat_mean_constant(m::LatentGaussianModel, full)
    nobs = length(m.observations)
    con = 0.0
    for (k, t) in enumerate(m.terms)
        has_prior_mean(t.model) || continue
        b, μ = prior_linear_term(t, full[nobs + k], INLACompat())
        for i in eachindex(μ)
            iszero(μ[i]) || (con += b[i] * μ[i])
        end
    end
    return -con / 2
end

"""
    log_latent_normalizing_constant(model, θ; with_mean = true)

Sum of R-INLA's log normalising constants of the latent terms and fixed
effects (with or without the prior means' `-½ μᵀb`).
"""
function log_latent_normalizing_constant(m::LatentGaussianModel, θ::AbstractVector; with_mean::Bool = true)
    full = component_theta(m, θ)
    nobs = length(m.observations)
    terms = sum((log_normalizing_constant(t, full[nobs + k]; with_mean) for (k, t) in enumerate(m.terms)); init = 0.0)
    return terms + log_normalizing_constant(m.fixed)
end

# The terms of log π̃(θ | y) besides the Laplace approximation: the log priors
# of the hyperparameters and the latent normalising constants. Under
# INLACompat they are added as inla.c's extra() adds them: the likelihoods'
# priors (a joint one, as pom's Dirichlet prior, where its first
# hyperparameter is read), the fixed effects' constants, then for each term the priors of its
# group model (_SET_GROUP_RHO), its constant and its own priors (or its joint
# prior, as for spde2's pc.matern; or its own priors first for the models
# whose case reads and evaluates them first, compat_priors_first). A term
# whose constant is numerical takes it from GMRFLib's factorisation on the
# model's CompatPreopt. The prior means' constant is not part of extra()
# (compat_mean_constant). A joint prior of all the hyperparameters (theta_prior,
# R-INLA's control.update) comes first and replaces the others
# (extra()'s evaluate_hyper_prior = 0).
log_extra(m::LatentGaussianModel, θ::AbstractVector, numerics::Numerics) =
    log_hyperprior(m, θ, numerics) + log_latent_normalizing_constant(m, θ)

function log_extra(m::LatentGaussianModel, θ::AbstractVector, numerics::INLACompat)
    nobs = length(m.observations)
    joint(c) = !isempty(m.hyper[c]) && first(m.hyper[c]).prior isa JointPrior
    priors = m.theta_prior === nothing
    # A likelihood's joint prior of free and fixed hyperparameters (extra() passes it the free ones only) is
    # added as log_hyperprior adds it.
    priors &&
        (any(c -> joint(c) && joint_prior_partly_fixed(m.hyper[c], 1), 1:nobs) ||
         any(k -> joint(nobs + k) && !compat_joint_prior(m.terms[k].model), eachindex(m.terms))) &&
        return log_hyperprior(m, θ, numerics) + log_latent_normalizing_constant(m, θ; with_mean = false)
    full = component_theta(m, θ)
    pre = compat_preopt(m)
    value = priors ? 0.0 : logdensity(m.theta_prior, θ, numerics)
    k = 1
    function add_priors!(c)
        while k <= length(m.free) && first(m.free[k]) == c
            j = last(m.free[k])
            prior = m.hyper[c][j].prior
            if priors
                value += prior isa JointPrior ? logdensity(prior, joint_prior_theta(full[c], j), numerics) :
                         logdensity(prior, θ[k], numerics)
            end
            k += 1
        end
    end
    foreach(add_priors!, 1:nobs)
    for (μ, p) in zip(m.fixed.mean, m.fixed.precision)
        p > 0 && (value += fma(-(0.5 * p), μ * μ, fma(0.5, amath_log(p), LOG_NORMC_GAUSSIAN)))
    end
    for (i, t) in enumerate(m.terms)
        c = nobs + i
        free = fill(NaN, length(m.hyper[c]))
        while k <= length(m.free) && first(m.free[k]) == c
            free[last(m.free[k])] = θ[k]
            k += 1
        end
        nm = nhyper(t.model)
        function priors!(js)
            priors || return
            for j in js
                prior = m.hyper[c][j].prior
                if prior isa JointPrior
                    joint_prior_free(m.hyper[c], j) &&
                        (value += logdensity(prior, joint_prior_theta(full[c], j), numerics))
                else
                    isnan(free[j]) || (value += logdensity(prior, free[j], numerics))
                end
            end
        end
        first_priors = compat_priors_first(t.model)
        first_priors && priors!(1:nm)
        priors!((nm + 1):length(free))
        value = compat_add_constant(value, t, full[c], pre === nothing ? nothing : pre.term_symbolic[i], priors)
        if compat_joint_prior(t.model)
            priors && (value = compat_add_joint_prior(value, t.model, m.hyper[c][1:nm], free[1:nm], full[c]))
        elseif !first_priors
            priors!(1:nm)
        end
    end
    # lp.scale's priors come last (extra()'s end).
    lp_scale_component(m) === nothing || add_priors!(lp_scale_component(m))
    return value
end

"""
    lp_scale_component(model)

The component of `model.hyper` holding the scales of `lp.scale` (after the
likelihoods' and the terms'), or `nothing` without them.
"""
lp_scale_component(m::LatentGaussianModel) =
    length(m.hyper) > length(m.observations) + length(m.terms) ? length(m.observations) + length(m.terms) + 1 : nothing

"""
    observation_scales(model, full, b)

The scale of each observation of block `b` in the likelihood (R-INLA's
`lp.scale`) for the full hyperparameters `full` ([`component_theta`](@ref)),
1 for unscaled observations; `nothing` when none of the block's are scaled.
"""
function observation_scales(m::LatentGaussianModel, full, b::Integer)
    block = m.observations[b]
    any(>(0), block.lp_scale) || return nothing
    β = full[lp_scale_component(m)]
    return [k == 0 ? one(eltype(β)) : β[k] for k in block.lp_scale]
end

# Whether extra() evaluates a model's own priors as it reads its
# hyperparameters, before the group's priors and the constant (mec, meb and
# the parametric effects).
compat_priors_first(::AbstractLatentModel) = false

# extra()'s value after a term's normalising constant, val += nrep c with c
# the constant of one replicate (compat_replicate_constant), the product fused
# into the running total as R-INLA's build compiles it; for a model whose
# constant is not ported, the package's. Terms with a numerical constant
# (compat_symbolic) override it.
function compat_add_constant(value, t::LatentTerm, θ, symbolic)
    c = compat_replicate_constant(t, θ)
    c === nothing && return value + log_normalizing_constant(t, θ; with_mean = false)
    return fma(Float64(t.nrep), c, value)
end

# With `priors`, a term whose case of extra() evaluates its priors with its
# constant (intslope, rgeneric and cgeneric) adds them too; without (a
# control_update prior, extra()'s evaluate_hyper_prior = 0), only the constant.
compat_add_constant(value, t::LatentTerm, θ, symbolic, priors::Bool) = compat_add_constant(value, t, θ, symbolic)

# Whether extra() evaluates a model's hyperparameter priors jointly after its
# constant: compat_add_joint_prior with the model's hyperparameters as
# Model.ini gives them, the free values (NaN for fixed ones) and all of them,
# by default one joint prior (compat_joint_logprior).
compat_joint_prior(::AbstractLatentModel) = false
compat_add_joint_prior(value, m::AbstractLatentModel, hyper, free, θ) = value + compat_joint_logprior(m, hyper, free)

# A term's constant as extra() computes it (nrep times compat_replicate_constant),
# or the package's for a model whose constant is not ported.
function compat_log_normalizing_constant(t::LatentTerm, θ)
    c = compat_replicate_constant(t, θ)
    return c === nothing ? log_normalizing_constant(t, θ; with_mean = false) : t.nrep * c
end

# The constant of one replicate of a term as extra() computes it for the
# models with one precision: (N - r) log(1/√(2π)) + (N - r)/2 (log τ + c),
# with c the mean log scale of an IID model, with groups normc_g + gcorr X
# (_SET_GROUP_RHO); nothing for a model whose constant is not ported.
function compat_replicate_constant(t::LatentTerm, θ)
    m = t.model
    if m isa AR1 && !m.cyclic && t.group === nothing
        # extra() for ar1: ρ by map_phi, log(1 - ρ²) by log1p, and the noise
        # precision θ₁ - log(1 - ρ²).
        n = Float64(nlatent(m) - t.rankdef)
        e = amath_exp(θ[2])
        ρ = 2.0 * (e / (1.0 + e)) - 1.0
        log1mρ² = amath_log1p(-(ρ * ρ))
        return fma(0.5, log1mρ², fma(LOG_NORMC_GAUSSIAN, n, n / 2.0 * (θ[1] - log1mρ²)))
    end
    if m isa Generic1 && t.group === nothing
        # extra() for generic1: β by map_probability and Σ log(1 - βλᵢ/λₘₐₓ)
        # over the eigenvalues in GSL's order.
        n = Float64(nlatent(m) - t.rankdef)
        e = amath_exp(θ[2])
        β = e / (1.0 + e)
        logdet = 0.0
        for λ in m.eigenvalues
            logdet += amath_log1p(-(β * λ / m.max_eigenvalue))
        end
        return fma(0.5, logdet, fma(LOG_NORMC_GAUSSIAN, n, n / 2.0 * θ[1]))
    end
    (m isa Union{IID, RandomWalk, Besag, Generic0, Seasonal, CRW2, RW2D} && !has_prior_mean(m) && nlatent(m) > 0) ||
        return nothing
    θm, θg = split_theta(t, θ)
    normc = t.group === nothing ? 0.0 : compat_group_constant(t.group, θg)
    normc === nothing && return nothing
    n = nlatent(m) - t.rankdef
    correction = 0.0
    if m isa IID && any(!=(1), m.scale)
        for s in m.scale
            correction += amath_log(s)
        end
        correction /= m.n
    end
    t.group === nothing && return fma(LOG_NORMC_GAUSSIAN, n, n / 2.0 * (θm[1] + correction))
    # _SET_GROUP_RHO: f_N - f_rankdef = ngroup (N - r), normc_g per unit of
    # N - r, and gcorr = 1 - r_g/ngroup.
    ng = Float64(ngroup(t.group))
    N = ng * n
    gcorr = 1.0 - group_rank_deficiency(t.group) / ng
    return fma(gcorr, fma(LOG_NORMC_GAUSSIAN, N, N / 2.0 * (θm[1] + correction)), normc * n)
end

# The models of two parts of n values each (R-INLA's f_n = n, f_N = 2n).
const TwoPartModel = Union{BYM, BYM2, RW2DIID, Generic2}

# extra()'s constant of one replicate of bym, bym2, rw2diid and generic2.
compat_replicate_constant(t::LatentTerm{<:TwoPartModel}, θ) = compat_two_part_constant(t, θ)

# normc_g + gcorr X of compat_replicate_constant, where X counts (2n - r)
# log(1/√(2π)) for bym2 and rw2diid, (n + (n - r)) log(1/√(2π)) for bym and
# generic2, with n and r R-INLA's f_n and f_rankdef, those of one group times
# ngroup; normc_g is the group model's constant per unit of the f_N -
# f_rankdef of one group, 2n - r, and gcorr = 1 - r_g/ngroup (_SET_GROUP_RHO);
# nothing for a group model whose constant is not ported.
function compat_two_part_constant(t::LatentTerm, θ)
    m = t.model
    θm, θg = split_theta(t, θ)
    normc = t.group === nothing ? 0.0 : compat_group_constant(t.group, θg)
    normc === nothing && return nothing
    ng = t.group === nothing ? 1.0 : Float64(ngroup(t.group))
    n, r = ng * nvalues(m), ng * t.rankdef
    X = if m isa BYM
        fma((n - r) / 2.0, θm[2], fma(LOG_NORMC_GAUSSIAN, n + (n - r), n / 2.0 * θm[1]))
    elseif m isa Generic2
        fma(n / 2.0, generic2_log_prec_unstruct(θm), fma(LOG_NORMC_GAUSSIAN, n + (n - r), (n - r) / 2.0 * θm[1]))
    else
        e = amath_exp(θm[2])
        φ = e / (1.0 + e)                        # map_probability
        fma(LOG_NORMC_GAUSSIAN, 2.0 * n - r, n / 2.0 * (θm[1] - amath_log1p(-φ)))
    end
    t.group === nothing && return X
    gcorr = 1.0 - group_rank_deficiency(t.group) / ng
    return fma(gcorr, X, normc * (2.0 * nvalues(m) - t.rankdef))
end

"""
    compat_constant_correction(model, numerics)

The constant part of `log π̃(θ | y)` that [`INLACompat`](@ref) leaves out
while it computes `log π̃`, to be added to the marginal likelihood
afterwards: none. (Official R-INLA leaves out part of the constants of
bym, bym2, rw2diid and generic2 and all of scopy's; R-INLA with the fixes
035 to 037 of the fork `ecorecipes/r-inla`, which `INLACompat` follows,
counts them in `log π̃`.)
"""
compat_constant_correction(::LatentGaussianModel, ::Numerics) = 0.0
