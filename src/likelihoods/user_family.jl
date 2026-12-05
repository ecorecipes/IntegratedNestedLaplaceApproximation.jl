# The generic family for users: a likelihood family given by
# functions, as R-INLA's cloglike is given by C code, with named
# hyperparameters, a link and auxiliary data.

"""
    Family(name; link, hyperparameters = (;), aux = (;), distribution = nothing, logpdf = nothing,
           cdf = nothing, ccdf = nothing, derivatives = nothing, fitted = nothing, check = nothing,
           compat = nothing, gaussian = false)

A likelihood family given by functions: any Distributions.jl distribution,
or a log-density for a distribution that Distributions.jl lacks. Pass it as
`family` to [`inla`](@ref) or [`observation`](@ref), alone or in a vector of
families, or build its [`Likelihood`](@ref) to change its link or priors.

* `name`: the family's name; the hyperparameters are named
  "`key` for the `name` observations" by R-INLA's convention.
* `link`: the link `g`, a GLM.jl link (`LogLink()`) or one of the package's;
  the family sees the mean `μ = g⁻¹(η)` of each observation, with any offset
  included in `η`.
* `hyperparameters`: a `NamedTuple` of [`Hyperparameter`](@ref)s, or of
  named tuples with a `prior`, and optionally `transform` (default
  `IdentityTransform()`), `initial` (internal scale, default 0) or `value`
  (user scale), `fixed`, `name` (internal scale) and `user_name`. The prior
  is a [`HyperPrior`](@ref) of the internal value, as in R-INLA, or a
  Distributions.jl distribution of the user-scale value (the Jacobian of the
  transform is then applied, see [`UserScalePrior`](@ref)).
* `aux`: the auxiliary data of each observation and their defaults, e.g.
  `(E = 1.0,)`, given to [`inla`](@ref) as `E = :E`, `Ntrials`, `scale`
  or `aux = (name = :column,)`.
* `distribution(μ, θ, aux)`: the distribution of one observation, where `θ`
  is a `NamedTuple` of the hyperparameters on the user scale and `aux` the
  observation's auxiliary data. Or:
* `logpdf(y, μ, θ, aux)`: its log-density, with all normalising constants,
  and optionally `cdf(y, μ, θ, aux)` (for PIT values and censored responses)
  and `ccdf(y, μ, θ, aux)` (`1 - cdf` by default). With `distribution` too,
  `logpdf` replaces the distribution's log-density.
* `derivatives(y, η, θ, aux)`: `(f′, f″)`, analytic derivatives of the
  log-likelihood in `η` for this link (ForwardDiff otherwise, and with other
  links).
* `fitted(μ, θ, aux)`: the fitted value, increasing in `μ` (default `μ`, as
  in R-INLA).
* `check(y, aux)`: whether `y` is a valid response (by default, whether it
  is in the distribution's support, or has a finite log-density).
* `compat`: R-INLA's arithmetic for [`INLACompat`](@ref), as a named tuple
  of `logpdf(y, η, θ, aux)`, `cdf(y, η, θ, aux)` and/or
  `logccdf(y, η, θ, aux)` in terms of the linear predictor `η` and the
  internal θ vector, as R-INLA's C code computes them (for this link).
  Survival responses build on them too: their censored and truncated terms
  on `logccdf`, the log survival function (R-INLA's
  `fix/126-survival-truncation-precision-loss`), or else on `log1p(-cdf)`.
  Without it, `INLACompat` uses R-INLA's algorithm with the exact
  log-likelihood above.
* `gaussian`: whether the observations are Gaussian with mean `μ` and a
  variance that does not depend on it, so that with the identity link the
  model takes R-INLA's shortcut for Gaussian data (see
  [`gaussian_identity`](@ref)).

Everything else is derived (see [`AbstractFamily`](@ref)): derivatives,
CPO, PIT, DIC, WAIC and the saturated deviance, censored, truncated and cure
survival responses ([`SurvivalTime`](@ref)) where a CDF exists, fitted
values, response checks and names. The functions must accept dual numbers
(ForwardDiff) for `μ`, `η` and `θ`.

```julia
# The negative binomial, as R-INLA's nbinomial: size n, mean E μ.
nb = Family("nbinomial"; link = LogLink(), aux = (E = 1.0,),
            hyperparameters = (size = (transform = LogTransform(), prior = PCMGamma(7), initial = log(10)),),
            distribution = (μ, θ, aux) -> NegativeBinomial(θ.size, θ.size / (θ.size + aux.E * μ)))
inla(@inlaformula(y ~ 1 + x + f(g, IID())), df; family = nb, E = :E)

# The Conway-Maxwell-Poisson, which Distributions.jl lacks: P(y) ∝ (μʸ/y!)^ν
# (loggamma from SpecialFunctions, logsumexp from LogExpFunctions).
com_logpdf(y, μ, ν) = ν * (y * log(μ) - loggamma(y + 1)) - logsumexp(ν * (k * log(μ) - loggamma(k + 1)) for k in 0:200)
com = Family("compoisson"; link = LogLink(),
             hyperparameters = (nu = (transform = LogTransform(), prior = GaussianPrior(0, 1)),),
             logpdf = (y, μ, θ, aux) -> com_logpdf(y, μ, θ.nu),
             check = (y, aux) -> isinteger(y) && y >= 0)
```
"""
struct Family{L <: Link, H <: NamedTuple, A <: NamedTuple, D, P, C, S, G, M, K, X} <: AbstractFamily
    name::String
    link::L
    hyperparameters::H
    aux::A
    distribution::D
    logpdf::P
    cdf::C
    ccdf::S
    derivatives::G
    fitted::M
    check::K
    compat::X
    gaussian::Bool
end

function Family(name::AbstractString; link::Link, hyperparameters::NamedTuple = (;), aux::NamedTuple = (;),
                distribution = nothing, logpdf = nothing, cdf = nothing, ccdf = nothing, derivatives = nothing,
                fitted = nothing, check = nothing, compat = nothing, gaussian::Bool = false)
    distribution === nothing && logpdf === nothing &&
        throw(ArgumentError("the family $name needs a `distribution` or a `logpdf`"))
    ccdf === nothing || cdf !== nothing || distribution !== nothing ||
        throw(ArgumentError("the family $name has a `ccdf` but no `cdf`"))
    if compat !== nothing
        compat isa NamedTuple && all(in((:logpdf, :cdf, :logccdf)), keys(compat)) ||
            throw(ArgumentError("`compat` is a named tuple of `logpdf`, `cdf` and `logccdf` functions, got $(repr(compat))"))
    end
    hyper = NamedTuple{keys(hyperparameters)}(map(k -> family_hyperparameter(name, k, hyperparameters[k]),
                                                   keys(hyperparameters)))
    return Family(String(name), link, hyper, aux, distribution, logpdf, cdf, ccdf, derivatives, fitted, check, compat,
                  gaussian)
end

# A hyperparameter of a Family from its specification, named by R-INLA's
# convention: "<key> for the <name> observations" on the user scale, with
# "log" (log transform) or "intern" (other transforms) on the internal scale.
function family_hyperparameter(family::AbstractString, key::Symbol, spec)
    spec isa Hyperparameter && return spec
    spec isa NamedTuple ||
        throw(ArgumentError("hyperparameter `$key` of $family: give a `Hyperparameter` or a named tuple with a `prior`"))
    allowed = (:prior, :transform, :initial, :value, :fixed, :name, :user_name)
    for k in keys(spec)
        k in allowed || throw(ArgumentError("hyperparameter `$key` of $family: unknown field `$k`; use one of $allowed"))
    end
    haskey(spec, :prior) || throw(ArgumentError("hyperparameter `$key` of $family needs a `prior`"))
    haskey(spec, :initial) && haskey(spec, :value) &&
        throw(ArgumentError("hyperparameter `$key` of $family: give `initial` (internal scale) or `value` (user scale)"))
    transform = get(spec, :transform, IdentityTransform())
    prior = user_prior(spec.prior, transform)
    initial = haskey(spec, :value) ? to_internal(transform, spec.value) : get(spec, :initial, 0.0)
    user_name = get(spec, :user_name, "$key for the $family observations")
    name = get(spec, :name, internal_name(transform, user_name))
    return Hyperparameter(name, transform, prior, initial; fixed = get(spec, :fixed, false), user_name = user_name)
end

internal_name(::IdentityTransform, user_name) = user_name
internal_name(::LogTransform, user_name) = "log " * user_name
internal_name(::HyperTransform, user_name) = "intern " * user_name

function Base.show(io::IO, f::Family)
    print(io, "Family(", repr(f.name), "; link = ", f.link)
    isempty(f.hyperparameters) || print(io, ", hyperparameters = ", keys(f.hyperparameters))
    isempty(f.aux) || print(io, ", aux = ", f.aux)
    print(io, ")")
end

family_name(f::Family) = f.name
default_hyperparameters(f::Family) = f.hyperparameters
aux_defaults(f::Family) = f.aux
default_link(f::Family) = f.link

# The family's own functions where it gives them, through a FamilyDistribution.
distribution(f::Family, μ, θ, aux) =
    f.logpdf === nothing && f.cdf === nothing && f.ccdf === nothing ? f.distribution(μ, θ, aux) :
    FamilyDistribution(f, μ, θ, aux)

family_logpdf(f::Family, y, μ, θ, aux) =
    f.logpdf === nothing ? logpdf(f.distribution(μ, θ, aux), y) : f.logpdf(y, μ, θ, aux)

function family_cdf(f::Family, y, μ, θ, aux)
    f.cdf === nothing || return f.cdf(y, μ, θ, aux)
    f.distribution === nothing && throw(ArgumentError("the family $(f.name) has no `cdf`"))
    return cdf(f.distribution(μ, θ, aux), y)
end

function family_ccdf(f::Family, y, μ, θ, aux)
    f.ccdf === nothing || return f.ccdf(y, μ, θ, aux)
    f.cdf === nothing && f.distribution !== nothing && return ccdf(f.distribution(μ, θ, aux), y)
    return 1 - family_cdf(f, y, μ, θ, aux)
end

has_family_cdf(f::Family) = f.cdf !== nothing || f.distribution !== nothing

has_family_derivatives(f::Family, link) = f.derivatives !== nothing && link == f.link
family_derivatives(f::Family, y, η, θ, aux) = f.derivatives(y, η, θ, aux)

gaussian_family(f::Family) = f.gaussian

has_family_fitted(f::Family) = f.fitted !== nothing
family_fitted(f::Family, μ, θ, aux) = f.fitted === nothing ? μ : f.fitted(μ, θ, aux)

family_check(f::Family, y, μ, θ, aux) =
    f.check === nothing ? insupport(distribution(f, μ, θ, aux), y) : f.check(y, aux)

compat_logpdf(f::Family, link, y, η, θ, aux) =
    (f.compat === nothing || !haskey(f.compat, :logpdf) || link != f.link) ? nothing :
    f.compat.logpdf(y, η, internal_theta(θ), aux)
compat_cdf(f::Family, link, y, η, θ, aux) =
    (f.compat === nothing || !haskey(f.compat, :cdf) || link != f.link) ? nothing :
    f.compat.cdf(y, η, internal_theta(θ), aux)

# Under INLACompat the `compat` functions also serve where the framework
# builds on the family's distribution: the densities and distribution
# functions of survival responses (censoring, truncation and cure fractions)
# and their PIT values.
struct CompatFamilyDistribution{S <: ValueSupport, D <: UnivariateDistribution{S}, F <: Family, E, T, A} <:
       UnivariateDistribution{S}
    base::D
    family::F
    η::E
    θ::T
    aux::A
end

Distributions.logpdf(d::CompatFamilyDistribution, y::Real) =
    haskey(d.family.compat, :logpdf) ? d.family.compat.logpdf(y, d.η, d.θ, d.aux) : logpdf(d.base, y)
Distributions.cdf(d::CompatFamilyDistribution, y::Real) =
    haskey(d.family.compat, :cdf) ? d.family.compat.cdf(y, d.η, d.θ, d.aux) : cdf(d.base, y)
function compat_logccdf(d::CompatFamilyDistribution, y::Real)
    haskey(d.family.compat, :logccdf) && return d.family.compat.logccdf(y, d.η, d.θ, d.aux)
    haskey(d.family.compat, :cdf) && return log1p(-d.family.compat.cdf(y, d.η, d.θ, d.aux))
    return survival_logccdf(d.base, y)
end
Base.minimum(d::CompatFamilyDistribution) = minimum(d.base)
Base.maximum(d::CompatFamilyDistribution) = maximum(d.base)
Distributions.insupport(d::CompatFamilyDistribution, y::Real) = insupport(d.base, y)
Base.rand(rng::AbstractRNG, d::CompatFamilyDistribution) = rand(rng, d.base)

function distribution(ℓ::Likelihood{<:Family}, η, θ, aux, ::INLACompat)
    base = distribution(ℓ, η, θ, aux)
    f = ℓ.family
    (f.compat === nothing || ℓ.link != f.link) && return base
    return CompatFamilyDistribution(base, f, η, internal_theta(θ), aux)
end

# A family's draws, for predictive samples: from its distribution.
Base.rand(rng::AbstractRNG, d::FamilyDistribution) =
    d.family isa Family && d.family.distribution !== nothing ? rand(rng, d.family.distribution(d.μ, d.θ, d.aux)) :
    throw(ArgumentError("the family $(family_name(d.family)) is given by its log-density and cannot be sampled"))
