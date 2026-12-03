# A likelihood given by user functions: R-INLA's cloglike (a log-likelihood in
# C, inla.cloglike.define) as Julia callbacks. Docs:
# docs/src/guide/family_parity.md.

"""
    UserLikelihood(loglik, initial = Float64[]; log_prior = θ -> 0.0, cdf = nothing, hyper = nothing)

A likelihood given by Julia functions, as R-INLA's `cloglike` is given by C
functions (`inla.cloglike.define`):

* `loglik(y, η, θ)`: `log π(y | η, θ)` of one observation with response `y`
  and linear predictor `η` (the identity link, offset included, as in
  R-INLA), for the internal hyperparameters `θ` (R-INLA's `log_like`
  command);
* `initial`: the initial values of `θ` (R-INLA's `initial` command). They
  are named "Theta1 for INLA.Data1", … on both scales, R-INLA's names for the
  first likelihood of a model, with the identity transform; `hyper`
  overrides them with a vector of specifications (see [`override`](@ref)),
  e.g. to fix one;
* `log_prior(θ)`: the joint log prior of `θ` (`log_prior`), evaluated
  whenever the first hyperparameter is free, as in R-INLA;
* `cdf(y, η, θ)`: `P(Y ≤ y | η, θ)`, for PIT values (`CDF`), or `nothing`.

The response is a number or an [`MData`](@ref) (R-INLA's `inla.mdata(Y)`),
as the functions expect it. Under [`ExactNumerics`](@ref) the derivatives
come from ForwardDiff, so the functions must accept dual numbers. R-INLA's
Gaussian demo (`cloglike-demo-gaussian.c`) is

    gaussian = UserLikelihood((y, η, θ) -> (θ[1] - log(2π) - (y - η)^2 * exp(θ[1])) / 2, [4.0];
                              log_prior = θ -> θ[1] - exp(θ[1]),
                              cdf = (y, η, θ) -> cdf(Normal(η, exp(-θ[1] / 2)), y))
    inla(@inlaformula(y ~ 1 + x), df; family = gaussian)

It is the likelihood of a family ([`AbstractFamily`](@ref)) written against
R-INLA's interface, the linear predictor and the internal θ vector, as the
C code of `cloglike` is. [`Family`](@ref) defines the same with named
hyperparameters, a link and auxiliary data.
"""
function UserLikelihood(loglik, initial::AbstractVector = Float64[]; log_prior = θ -> zero(eltype(θ)), cdf = nothing,
                        hyper = nothing)
    θ0 = Vector{Float64}(initial)
    nθ = length(θ0)
    defaults = [Hyperparameter("Theta$k for INLA.Data1", IdentityTransform(), k == 1 ? UserPrior(log_prior, nθ) : NoPrior(),
                               θ0[k]) for k in 1:nθ]
    specs = hyper === nothing ? fill(nothing, nθ) : hyper
    length(specs) == nθ || throw(DimensionMismatch("give $nθ hyperparameter specifications"))
    hyperparameters = NamedTuple{ntuple(k -> Symbol("theta$k"), nθ)}(Tuple(override(h, s) for (h, s) in zip(defaults, specs)))
    return Likelihood(CLogLikeFamily(loglik, cdf, hyperparameters))
end

# R-INLA's cloglike as a family: the user's functions of the response, the
# linear predictor (identity link) and the internal θ vector.
struct CLogLikeFamily{F, C, H <: NamedTuple} <: AbstractFamily
    loglik::F
    cdf::C
    hyperparameters::H
end

family_name(::CLogLikeFamily) = "UserLikelihood"
default_hyperparameters(f::CLogLikeFamily) = f.hyperparameters
has_family_cdf(f::CLogLikeFamily) = f.cdf !== nothing
family_check(::CLogLikeFamily, y, μ, θ, aux) = true
Base.show(io::IO, ::CLogLikeFamily) = print(io, "UserLikelihood")

loglik(ℓ::Likelihood{<:CLogLikeFamily}, y::Union{Real, MData}, η, θ, aux) = ℓ.family.loglik(y, η, internal_theta(θ))
likelihood_cdf(ℓ::Likelihood{<:CLogLikeFamily}, y::Union{Real, MData}, η, θ, aux, ::Numerics) =
    ℓ.family.cdf(y, η, internal_theta(θ))
