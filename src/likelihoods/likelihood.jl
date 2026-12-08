"""
    AbstractLikelihood

Observation model (an R-INLA "family") for one observation `y` given its
linear predictor `η`, which includes any offset.
"""
abstract type AbstractLikelihood end

"""
    family_type(d::Distribution)

The family of a distribution instance, as `Likelihood` expects it (`Poisson`
for `Poisson(2.0)`).
"""
family_type(d::Distribution) = Base.typename(typeof(d)).wrapper
family_type(F::Type) = F

# A tail prior with an interval (pc.gevtail) also sets the transform, as in R-INLA.
function with_prior_transform(h::Hyperparameter)
    t = prior_transform(h.prior, h.transform)
    t === h.transform && return h
    return Hyperparameter(h.name, t, h.prior, h.initial, h.fixed, h.user_name)
end

ncure(::AbstractLikelihood) = 0

"""
    inverse_link(ℓ, η, θ, aux)

The mean of the observation (or the family's natural parameter, such as a
rate or a median) for linear predictor `η`: `linkinv(ℓ.link, η)` for GLM.jl
links, or a link with hyperparameters, covariates or a quantile level (R-INLA's
`PREDICTOR_INVERSE_LINK`).
"""
function inverse_link end
inverse_link(link::Link, η, θ, aux) = linkinv(link, η)
inverse_link(::LogitLink, η, θ, aux) = logistic(η)

"""
    link_probabilities(ℓ, η, θ, aux)

`(p, 1 - p)` for a probability `p = inverse_link(ℓ, η, θ, aux)`, each with
full relative accuracy where the link allows.
"""
function link_probabilities end
link_probabilities(link::Link, η, θ, aux) = probabilities(link, η)

"""
    link_logit(ℓ, η, θ, aux)

`logit(p)` for `p = inverse_link(ℓ, η, θ, aux)`, computed stably.
"""
function link_logit end
link_logit(link::Link, η, θ, aux) = logit_probability(link, η)
function link_logit(link::ParameterisedLink, η, θ, aux)
    p, q = link_probabilities(link, η, θ, aux)
    return log(p) - log(q)
end

"""
    distribution(ℓ, η, θ, aux)

Distribution of one observation given its linear predictor `η` (offset
included), the family hyperparameters `θ` (internal scale) and auxiliary
data `aux`.
"""
function distribution end

"""
    distribution(ℓ, η, θ, aux, numerics)

The distribution of one observation as computed under `numerics`: with
R-INLA's approximations of a family's parameter map (the quantile links of
the Poisson and Gamma) under [`INLACompat`](@ref), and
`distribution(ℓ, η, θ, aux)` otherwise.
"""
distribution(ℓ::AbstractLikelihood, η, θ, aux, ::Union{Nothing, Numerics}) = distribution(ℓ, η, θ, aux)

"""
    loglik(ℓ, y, η, θ, aux)

`log π(y | η, θ)` for one observation, including all normalising constants.
"""
loglik(ℓ::AbstractLikelihood, y, η, θ, aux) = logpdf(distribution(ℓ, η, θ, aux), y)

"""
    loglik(ℓ, y, η, θ, aux, numerics)

The log-likelihood as R-INLA evaluates it under [`INLACompat`](@ref): its
own approximations where a family uses them (e.g. a fast normal CDF), and
the exact [`loglik`](@ref) otherwise.
"""
loglik(ℓ::AbstractLikelihood, y, η, θ, aux, ::Union{Nothing, Numerics}) = loglik(ℓ, y, η, θ, aux)

observation_aux(aux::NamedTuple, i) = map(v -> v isa AbstractVector ? v[i] : v, aux)

"""
    has_analytic_derivatives(ℓ)

Whether `ℓ` has hand-written [`analytic_derivatives`](@ref) (for numeric,
uncensored responses).
"""
has_analytic_derivatives(::AbstractLikelihood) = false

"""
    analytic_derivatives(ℓ, y, η, θ, aux)

Hand-written `(f, f′, f″)`: the log-likelihood of one observation and its
first two derivatives in `η`. The formulas are derived with Symbolics.jl
(`dev/derivatives`) and tested against automatic differentiation.
"""
function analytic_derivatives end

"""
    loglik_derivatives(ℓ, y, η, θ, aux, method)

Vectors `(f, f′, f″)` of `log π(yᵢ | ηᵢ, θ)` and its first two derivatives in
`ηᵢ`. `aux` is a `NamedTuple` of vectors or scalars, and `method` is a
[`DerivativeMethod`](@ref) or a [`Numerics`](@ref) strategy.
"""
loglik_derivatives(ℓ, y, η, θ, aux, numerics::Numerics) =
    loglik_derivatives(ℓ, y, η, θ, aux, derivative_method(numerics))

function loglik_derivatives(ℓ::AbstractLikelihood, y, η, θ, aux, method::AnalyticDerivatives)
    (has_analytic_derivatives(ℓ) && eltype(y) <: Real) ||
        return loglik_derivatives(ℓ, y, η, θ, aux, AutomaticDerivatives(method.fallback))
    return unzip3([analytic_derivatives(ℓ, y[i], η[i], θ, observation_aux(aux, i)) for i in eachindex(y, η)])
end

# Each term depends only on its own ηᵢ, so differentiating the vector of terms
# with respect to a common shift t of all ηᵢ gives every derivative in one pass.
function loglik_derivatives(ℓ::AbstractLikelihood, y, η, θ, aux, method::AutomaticDerivatives)
    shifted(t) = [loglik(ℓ, y[i], η[i] + t, θ, observation_aux(aux, i)) for i in eachindex(y, η)]
    return value_derivative_and_second_derivative(shifted, method.backend, 0.0)
end

function loglik_derivatives(ℓ::AbstractLikelihood, y, η, θ, aux, method::FiniteDifferenceDerivatives)
    return unzip3(map(eachindex(y, η)) do i
        auxi = observation_aux(aux, i)
        inla_stencil_derivatives(xs -> loglik_batch(ℓ, y[i], 0.0, xs, θ, auxi, method.numerics), η[i], method.step;
                                 batch = true, stencil = method.stencil)
    end)
end

"""
    expansion(ℓ, y, x0, offset, θ, aux, weights, method; cmin = -Inf, scale = nothing)

Vectors `(a, b, c)` such that `wᵢ log π(yᵢ | offsetᵢ + x) ≈ aᵢ + bᵢx - ½cᵢx²`
around `x0ᵢ`, in the offset-free predictor `x` of the latent field
(`GMRFLib_2order_approx`). The curvature is clamped to `f″ ≤ -cmin`. With
[`FiniteDifferenceDerivatives`](@ref) the stencil is taken in `x`, exactly
as R-INLA does. With the scales `scale` of R-INLA's `lp.scale`, the
likelihood is `π(yᵢ | offsetᵢ + scaleᵢ x)` (see [`scaled_predictor`](@ref)).
"""
expansion(ℓ, y, x0, offset, θ, aux, weights, numerics::Numerics; cmin::Real = -Inf, scale = nothing) =
    expansion(ℓ, y, x0, offset, θ, aux, weights, derivative_method(numerics); cmin = cmin, scale = scale)

function expansion(ℓ::AbstractLikelihood, y, x0, offset, θ, aux, weights, method::DerivativeMethod;
                   cmin::Real = -Inf, scale = nothing)
    if scale === nothing
        f, df, ddf = loglik_derivatives(ℓ, y, offset .+ x0, θ, aux, method)
    else
        f, df, ddf = loglik_derivatives(ℓ, y, scaled_predictor.(scale, x0, offset), θ, aux, method)
        df, ddf = df .* scale, ddf .* scale .^ 2
    end
    return unzip3(taylor_coefficients.(f, df, ddf, x0, weights; cmin = cmin))
end

function expansion(ℓ::AbstractLikelihood, y, x0, offset, θ, aux, weights, method::FiniteDifferenceDerivatives;
                   cmin::Real = -Inf, scale = nothing)
    coefficients = map(eachindex(y, x0)) do i
        auxi = observation_aux(aux, i)
        values(xs) = scaled_loglik_batch(ℓ, y[i], offset[i], scale === nothing ? 1.0 : scale[i], xs, θ, auxi,
                                         method.numerics)
        f0, df, ddf = inla_stencil_derivatives(values, x0[i], method.step; batch = true, stencil = method.stencil)
        return inla_taylor_coefficients(f0, df, ddf, x0[i], weights[i]; cmin = cmin)
    end
    return unzip3(coefficients)
end

"""
    loglik_batch(ℓ, y, offset, xs, θ, aux, numerics)

The log-likelihood of `y` at the predictors `offset + x` for the points `xs`
that R-INLA evaluates in one call: its finite-difference stencils,
Gauss–Hermite nodes and density grids. Some of its likelihoods take another
path for four points or more (`VEC_LIM`, see the binomial). By default
[`loglik`](@ref) at each point.
"""
loglik_batch(ℓ::AbstractLikelihood, y, offset, xs, θ, aux, numerics) =
    [loglik(ℓ, y, offset + x, θ, aux, numerics) for x in xs]

"""
    scaled_predictor(scale, x, offset)

The predictor `offset + scale·x` that a likelihood takes when R-INLA's
`lp.scale` scales its offset-free part `x` by `scale`, fused as R-INLA's
`PREDICTOR_INVERSE_LINK` computes it (`off_ + _lp_scale * (xx_)`); with
`scale = 1` it is `offset + x`.
"""
scaled_predictor(scale, x, offset) = fma(scale, x, offset)

"""
    scaled_loglik(ℓ, y, η, θ, aux, numerics)

The log-likelihood at a predictor `η` that R-INLA's `lp.scale` has scaled (by
a scale other than 1). Some of R-INLA's likelihoods then take another
formula than the unscaled one (the Gaussian's), which their
[`INLACompat`](@ref) methods reproduce; by default [`loglik`](@ref).
"""
scaled_loglik(ℓ, y, η, θ, aux, numerics) = loglik(ℓ, y, η, θ, aux, numerics)

# log π(y | offset + scale·x): R-INLA's unscaled evaluation when the scale is
# 1 (its `PREDICTOR_SCALE == 1.0` branches), else the scaled one.
lp_scaled_loglik(ℓ, y, offset, scale, x, θ, aux, numerics) =
    scale == 1 ? loglik(ℓ, y, offset + x, θ, aux, numerics) :
    scaled_loglik(ℓ, y, scaled_predictor(scale, x, offset), θ, aux, numerics)

# loglik_batch at the predictors `offset + scale·x`, as lp_scaled_loglik.
scaled_loglik_batch(ℓ, y, offset, scale, xs, θ, aux, numerics) =
    scale == 1 ? loglik_batch(ℓ, y, offset, xs, θ, aux, numerics) :
    scaled_loglik_batch_at(ℓ, y, scaled_predictor.(scale, xs, offset), θ, aux, numerics)

# The log-likelihood at the scaled predictors ηs: by default loglik_batch's
# (at offset 0), or scaled_loglik's for the families that override it.
scaled_loglik_batch_at(ℓ, y, ηs, θ, aux, numerics) = loglik_batch(ℓ, y, 0.0, ηs, θ, aux, numerics)

"""
    likelihood_cdf_at(ℓ, y, offset, x, θ, aux, numerics)

[`likelihood_cdf`](@ref) at the predictor `offset + x`, for the likelihoods
whose offset R-INLA combines with other terms before adding `x` (as
binomialmix's, under [`INLACompat`](@ref)).
"""
likelihood_cdf_at(ℓ::AbstractLikelihood, y, offset, x, θ, aux, numerics) = likelihood_cdf(ℓ, y, offset + x, θ, aux, numerics)

unzip3(v) = (first.(v), getindex.(v, 2), last.(v))
