# Modular likelihood families: a family is one object, from which
# the likelihood's derivatives, model criteria, censored and truncated
# responses, fitted values and names are derived. Users build families with
# `Family(...)` (user_family.jl); package code subtypes `AbstractFamily`.
# Docs: docs/src/guide/likelihoods.md.

"""
    AbstractFamily

A likelihood family: the distribution of one observation `y` given its mean
`μ = g⁻¹(η)` (offset included), its hyperparameters `θ` and auxiliary data
`aux`. [`Family`](@ref) is the generic family for users; package code
defines a struct `F <: AbstractFamily` (with any options as fields) and two
methods:

* [`family_name`](@ref)`(f)`, R-INLA's name of the family (`"nbinomial"`),
  used in the names of its hyperparameters and in messages;
* [`distribution`](@ref)`(f, μ, θ, aux)`, any Distributions.jl
  distribution, or [`family_logpdf`](@ref)`(f, y, μ, θ, aux)` (with
  [`family_cdf`](@ref)) for a distribution that Distributions.jl lacks.

`θ` is a `NamedTuple` of the family's hyperparameters on the user scale
(a size, not its logarithm), computed once per θ, and `aux` a `NamedTuple`
of the observation's auxiliary data. Everything else is optional and has a
default:

| method | default | purpose |
|:--|:--|:--|
| [`default_hyperparameters`](@ref)`(f)` | `(;)` | `NamedTuple` of [`Hyperparameter`](@ref)s: R-INLA's names, transform, prior and initial value |
| [`aux_defaults`](@ref)`(f)` | `(;)` | the auxiliary data and their defaults, e.g. `(E = 1.0,)` |
| [`default_link`](@ref)`(f)` | `IdentityLink()` | the link |
| [`family_cdf`](@ref), [`family_ccdf`](@ref), [`has_family_cdf`](@ref) | from `distribution` | PIT values, censoring |
| [`family_derivatives`](@ref), [`has_family_derivatives`](@ref) | none (ForwardDiff) | analytic η-derivatives |
| [`family_fitted`](@ref), [`has_family_fitted`](@ref) | `μ` | fitted values |
| [`family_check`](@ref) | `insupport` | response checks |
| [`cure_defaults`](@ref)`(f)` | `("<name>-Cure", -7, -4)` | cure fractions of survival responses |
| [`family_for_data`](@ref)`(f, y, names)` | `f` | options taken from the data |
| [`gaussian_family`](@ref)`(f)` | `false` | R-INLA's Gaussian-data shortcut, with the identity link |
| [`clamped_curvature`](@ref)`(f)` | `true` | whether `cmin` clamps the curvature of the expansions |
| [`check_link`](@ref)`(f, link)` | all but the quantile links | the links the family takes |

[`Likelihood`](@ref)`(f; link, cure, hyperparameters...)` is the likelihood
of the family, which the model uses. From these methods
it derives the log-likelihood and its η-derivatives (ForwardDiff unless
analytic ones are given; R-INLA's finite differences under
[`INLACompat`](@ref)), PIT values, CPO, DIC, WAIC and the saturated
deviance, censored, truncated and cure survival responses
([`SurvivalTime`](@ref)) wherever a CDF exists, fitted values, response
checks and R-INLA's names in the summaries.

A family keeps R-INLA's arithmetic under [`INLACompat`](@ref), or uses a link
in a way only the family knows (the stable `logit p` of a binomial), by
methods of the likelihood itself, which take the linear predictor `η` and
the internal θ vector as R-INLA's C code does: `distribution(ℓ::Likelihood{F},
η, θ, aux[, ::INLACompat])`, `loglik(ℓ::Likelihood{F}, y::Real, η, θ,
aux[, ::INLACompat])` (a faster log-likelihood, or R-INLA's),
`likelihood_cdf(ℓ::Likelihood{F}, y::Real, η, θ, aux, numerics)`,
`loglik_batch` (see [`loglik_batch`](@ref)) and `analytic_derivatives`. The
log-likelihood is that of the likelihood's distribution unless the family
defines one of these. Inside the likelihood's loops θ is then a vector that
also holds the user-scale values ([`family_theta`](@ref)). R-INLA's families
are written this way ([`BuiltinFamily`](@ref)).

```julia
struct GeneralisedPoisson <: AbstractFamily end
family_name(::GeneralisedPoisson) = "gpoisson"
aux_defaults(::GeneralisedPoisson) = (E = 1.0,)
default_link(::GeneralisedPoisson) = LogLink()
default_hyperparameters(::GeneralisedPoisson) =
    (phi = Hyperparameter("Log overdispersion for gpoisson", LogTransform(), LogGamma(1, 1), 0.0;
                          user_name = "Overdispersion for gpoisson"),)
distribution(::GeneralisedPoisson, μ, θ, aux) = GeneralizedPoisson(aux.E * μ, θ.phi, 1.0)
```
"""
abstract type AbstractFamily end

"""
    family_name(f::AbstractFamily)

The name of a family, R-INLA's where it has one (`"poisson"`): it names the
family's hyperparameters ("size for the nbinomial observations") and appears
in messages.
"""
function family_name end

"""
    default_hyperparameters(f::AbstractFamily)

The hyperparameters of family `f` as a `NamedTuple` of
[`Hyperparameter`](@ref)s, in R-INLA's order: their names on the internal
and user scales, transforms, priors and initial values. The keys are the
names of the user-scale values in `θ` and of the keywords of
[`Likelihood`](@ref) that override them. None by default.
"""
default_hyperparameters(::AbstractFamily) = (;)

"""
    aux_defaults(f::AbstractFamily)

The per-observation auxiliary data of family `f` with their defaults, e.g.
`(E = 1.0,)` or `(Ntrials = 1,)`; the front end fills them from its keywords
(`E = :E`, `Ntrials`, `scale`, `aux = (name = :column,)`). None by default.
"""
aux_defaults(::AbstractFamily) = (;)

"""
    default_link(f::AbstractFamily)

The link of family `f` unless [`Likelihood`](@ref) is given another one:
`IdentityLink()` by default.
"""
default_link(::AbstractFamily) = IdentityLink()

"""
    distribution(f::AbstractFamily, μ, θ, aux)

The Distributions.jl distribution of one observation of family `f` with mean
`μ = g⁻¹(η)`, user-scale hyperparameters `θ` (a `NamedTuple`) and auxiliary
data `aux`. For a family given by [`family_logpdf`](@ref) it is a wrapper of
the family's functions.
"""
distribution(f::AbstractFamily, μ, θ, aux) = FamilyDistribution(f, μ, θ, aux)

"""
    family_logpdf(f, y, μ, θ, aux)

`log π(y | μ, θ)` for one observation of family `f`, with all normalising
constants, for a family given by its log-density rather than by a
Distributions.jl distribution: the [`distribution`](@ref) of such a family
is a [`FamilyDistribution`](@ref), whose `logpdf` it is. (A family with a
distribution writes a faster log-likelihood as a method of the likelihood,
see [`AbstractFamily`](@ref).)
"""
function family_logpdf(f::AbstractFamily, y, μ, θ, aux)
    d = distribution(f, μ, θ, aux)
    d isa FamilyDistribution &&
        throw(ArgumentError("the family $(family_name(f)) defines neither `distribution` nor `family_logpdf`"))
    return logpdf(d, y)
end

"""
    family_cdf(f, y, μ, θ, aux)

`P(Y ≤ y | μ, θ)` for a family given by its log-density
([`family_logpdf`](@ref)), for PIT values and censored responses. (The CDF of
a family with a distribution is the distribution's.)
"""
function family_cdf(f::AbstractFamily, y, μ, θ, aux)
    d = distribution(f, μ, θ, aux)
    d isa FamilyDistribution && throw(ArgumentError("the family $(family_name(f)) has no CDF"))
    return cdf(d, y)
end

"""
    family_ccdf(f, y, μ, θ, aux)

`P(Y > y | μ, θ)` for a family given by its log-density, for right-censored
survival responses: `1 - `[`family_cdf`](@ref) unless the family defines it
(where the upper tail needs full precision).
"""
function family_ccdf(f::AbstractFamily, y, μ, θ, aux)
    d = distribution(f, μ, θ, aux)
    d isa FamilyDistribution && return 1 - family_cdf(f, y, μ, θ, aux)
    return ccdf(d, y)
end

"""
    has_family_cdf(f::AbstractFamily)

Whether family `f` has a CDF ([`family_cdf`](@ref)). Without one, PIT values
are 0, as in R-INLA, and censored responses are not available. True by
default.
"""
has_family_cdf(::AbstractFamily) = true

"""
    has_family_derivatives(f::AbstractFamily, link)

Whether family `f` has analytic η-derivatives ([`family_derivatives`](@ref))
for `link`. False by default: the derivatives come from ForwardDiff.
"""
has_family_derivatives(::AbstractFamily, link) = false

"""
    family_derivatives(f, y, η, θ, aux)

`(f′, f″)`, the first two derivatives of `log π(y | η, θ)` in the linear
predictor `η` (offset included) for the family's link, where
[`has_family_derivatives`](@ref) says the family has them.
"""
function family_derivatives end

"""
    has_family_fitted(f::AbstractFamily)

Whether the fitted values of family `f` are other than the mean parameter
`μ` (see [`family_fitted`](@ref)). False by default.
"""
has_family_fitted(::AbstractFamily) = false

"""
    family_fitted(f, μ, θ, aux)

The fitted value of an observation with mean parameter `μ`, e.g. the mean of
a family whose `μ` is a location: `μ` by default, R-INLA's fitted value (the
inverse link of the linear predictor). It must increase with `μ`.
"""
family_fitted(::AbstractFamily, μ, θ, aux) = μ

"""
    family_check(f, y, μ, θ, aux)

Whether `y` is a valid response of family `f` with mean `μ` (at `η = 0`),
initial hyperparameters `θ` and auxiliary data `aux`, or `nothing` (the
default) to check that it is in the support of the observation's
distribution.
"""
family_check(::AbstractFamily, y, μ, θ, aux) = nothing

"""
    cure_defaults(f::AbstractFamily)

The label, initial value and prior mean of the first coefficient of a cure
fraction of family `f` (see [`SurvivalTime`](@ref)): `("<name>-Cure", -7.0,
-4.0)` by default, as R-INLA's Weibull and gamma survival families.
"""
cure_defaults(f::AbstractFamily) = ("$(family_name(f))-Cure", -7.0, -4.0)

"""
    cure_hyperparameters(f, k)

The coefficients `beta1`, …, `betak` of a cure fraction for survival
responses of family `f`, named, initialised and with priors as in R-INLA:
normal priors (precision 100) with mean and initial value from
[`cure_defaults`](@ref)`(f)` for the first coefficient and 0 for the others.
"""
function cure_hyperparameters(f::AbstractFamily, k::Integer)
    k == 0 && return (;)
    0 < k <= 10 || throw(ArgumentError("R-INLA allows 1 to 10 cure coefficients, got $k"))
    label, initial, mean = cure_defaults(f)
    hyper = ntuple(k) do i
        Hyperparameter("beta$i for $label", IdentityTransform(), GaussianPrior(i == 1 ? mean : 0.0, 100.0),
                       i == 1 ? initial : 0.0)
    end
    return NamedTuple{ntuple(i -> Symbol("beta$i"), k)}(hyper)
end

"""
    family_for_data(f, y, names)

Family `f` set up for the responses `y` of its observations and the `names`
of the auxiliary data given (e.g. the number of classes of an ordinal family
from its responses): `f` by default. The front end calls it before making the
likelihood.
"""
family_for_data(f::AbstractFamily, y, names) = f

# A likelihood set up for its responses `y` as family_for_data sets up its
# family, where the family takes options from the data although made before
# them, keeping its hyperparameters: `ℓ` by default.
likelihood_for_data(ℓ::AbstractLikelihood, y, names) = ℓ

"""
    gaussian_family(f::AbstractFamily)

Whether observations of family `f` are Gaussian with a mean `μ` and a
variance that does not depend on it, so that with the identity link the
log-likelihood is quadratic in `η` (see [`gaussian_identity`](@ref)). False
by default.
"""
gaussian_family(::AbstractFamily) = false

"""
    check_link(f::AbstractFamily, link)

Throw an `ArgumentError` if family `f` cannot take `link`, when its
[`Likelihood`](@ref) is made rather than during a fit. By default a family
takes every link but the quantile links ([`QuantileLink`](@ref),
[`PopulationQuantileLink`](@ref)), whose map to the family's parameter only
the families that have one define, and, if its default link gives a
probability, the [`LogOffsetLink`](@ref), which gives a mean
(`default_check_link`). A family that takes other links, or fewer, defines
`check_link(f::F, link::Link)`.
"""
check_link(f::AbstractFamily, link::Link) = default_check_link(f, link)

function default_check_link(f::AbstractFamily, link::Link)
    link isa Union{QuantileLink, PopulationQuantileLink} && unsupported_link(f, link)
    link isa LogOffsetLink && default_link(f) isa Union{GLM.Link01, ProbabilityLink} && unsupported_link(f, link)
    return nothing
end

unsupported_link(f::AbstractFamily, link::Link) =
    throw(ArgumentError("the $(family_name(f)) family does not take $(nameof(typeof(link)))"))

"""
    FamilyDistribution(f, μ, θ, aux)

The distribution of one observation of a family given by its functions
([`family_logpdf`](@ref), [`family_cdf`](@ref), [`family_ccdf`](@ref))
rather than by a Distributions.jl distribution, so that every part of the
package that works with distributions (censored responses, PIT values,
response checks) works with it. Its support is the values with a finite
log-density.
"""
struct FamilyDistribution{F <: AbstractFamily, M, P, A} <: ContinuousUnivariateDistribution
    family::F
    μ::M
    θ::P
    aux::A
end

Distributions.logpdf(d::FamilyDistribution, y::Real) = family_logpdf(d.family, y, d.μ, d.θ, d.aux)
Distributions.pdf(d::FamilyDistribution, y::Real) = exp(logpdf(d, y))
Distributions.cdf(d::FamilyDistribution, y::Real) = family_cdf(d.family, y, d.μ, d.θ, d.aux)
Distributions.ccdf(d::FamilyDistribution, y::Real) = family_ccdf(d.family, y, d.μ, d.θ, d.aux)
Distributions.logcdf(d::FamilyDistribution, y::Real) = log_probability(cdf(d, y))
Distributions.logccdf(d::FamilyDistribution, y::Real) = log_probability(ccdf(d, y))
Base.minimum(::FamilyDistribution) = -Inf
Base.maximum(::FamilyDistribution) = Inf
Distributions.insupport(d::FamilyDistribution, y::Real) = logpdf(d, y) > -Inf

# log p, with log 0 = -Inf free of NaN derivatives (the CDF at the lower end
# of the support, for censored responses).
log_probability(p) = iszero(p) ? zero(p) - Inf : log(p)

"""
    Likelihood{F, L}

The likelihood of a family `F` ([`AbstractFamily`](@ref)) with link `L`, the
observation model of a block of observations: the family, its link, and the
hyperparameters with any overrides (the family's, then the coefficients of a
cure fraction, then the link's, as in R-INLA). It derives everything the
model needs from the family's methods; R-INLA's families
([`BuiltinFamily`](@ref)) add methods of the likelihood where they need the
link or R-INLA's arithmetic.
"""
struct Likelihood{F <: AbstractFamily, L <: Link, N, T <: Tuple} <: AbstractLikelihood
    family::F
    link::L
    hyperparameters::Vector{Hyperparameter}
    transforms::T
    ncure::Int
end

"""
    Likelihood(f::AbstractFamily; link = default_link(f), cure = 0, hyperparameters...)

The likelihood of family `f` (a [`Family`](@ref) or any
[`AbstractFamily`](@ref)), with its link, `cure` coefficients of a cure
fraction for survival responses, and the family's hyperparameters overridden
by name as for the built-in families: anything [`override`](@ref) takes,
including a Distributions.jl distribution as the prior of the user-scale
value, e.g. `Likelihood(fam; size = PCMGamma(5))`.
"""
function Likelihood(f::AbstractFamily; link::Link = default_link(f), cure::Integer = 0, kwargs...)
    check_link(f, link)
    defaults = default_hyperparameters(f)
    all(h -> h isa Hyperparameter, values(defaults)) ||
        throw(ArgumentError("the hyperparameters of the family $(family_name(f)) must be `Hyperparameter`s"))
    specs = merge(defaults, cure_hyperparameters(f, cure))
    for name in keys(kwargs)
        haskey(specs, name) ||
            throw(ArgumentError("the family $(family_name(f)) has no hyperparameter `$name`; it has $(keys(specs))"))
    end
    hyper = Hyperparameter[with_prior_transform(override(specs[k], get(kwargs, k, nothing))) for k in keys(specs)]
    append!(hyper, link_hyperparameters(link))
    N = keys(defaults)
    transforms = ntuple(k -> hyper[k].transform, length(N))
    return Likelihood{typeof(f), typeof(link), N, typeof(transforms)}(f, link, hyper, transforms, Int(cure))
end

"""
    BuiltinFamily

The supertype of R-INLA's families as the package defines them, each a
struct of the type-based interface ([`AbstractFamily`](@ref)) with the
family's variant and options as fields. [`builtin_family`](@ref) makes one
from a Distributions.jl type, so that `Likelihood(Poisson)`, `family =
Poisson()` and `family = Poisson` give R-INLA's `poisson`. R-INLA has cure
models for a few of its survival families only.
"""
abstract type BuiltinFamily <: AbstractFamily end

cure_defaults(f::BuiltinFamily) = throw(ArgumentError("R-INLA has no cure model for $(family_name(f))"))

"""
    builtin_family(F; options...)

R-INLA's family for the Distributions.jl type `F` (`Poisson`, `Weibull`,
`ZeroInflated{Poisson}`, ...), with its variant and options taken from the
keywords; returns the family and the remaining keywords (the hyperparameters
to override). `variant` and `survival` (R-INLA's defaults for the survival
version) are taken by the families that have them.
"""
function builtin_family end

# A family's variant, one of R-INLA's.
function checked_variant(F, variant::Integer, allowed)
    variant in allowed || throw(ArgumentError("$F has variants $allowed, not $variant"))
    return Int(variant)
end

builtin_family(F::Type; kwargs...) =
    throw(ArgumentError("$F is not one of R-INLA's families here; define it with `Family` or an `AbstractFamily`"))

"""
    Likelihood(F; link, variant = 0, survival = false, cure = 0, options..., hyperparameters...)

R-INLA's family named by a Distributions.jl type `F` (`Poisson`) or one of
the package's (`ZeroInflated{Poisson}`, [`ThinnedPoisson`](@ref)), or by an
instance (`Poisson()`, `ZeroInflated(Poisson())`), with a GLM.jl link
(R-INLA's default link unless given). `variant` selects one of R-INLA's
parameterisations where a family has several (`control.family\$variant`).
`survival = true` gives R-INLA's defaults for the family's survival version
(`weibullsurv`, `gammasurv`, ...), for [`SurvivalTime`](@ref) responses, and
`cure = k` adds the `k` coefficients of a cure fraction (see
[`SurvivalTime`](@ref)). Family hyperparameters are named keyword arguments,
each accepting anything [`override`](@ref) does, e.g.
`Likelihood(Normal; precision = PCPrecision(1, 0.01))`. Some families take
options as further keywords, e.g. `Likelihood(Beta; censor = 0.05)` (see
[`builtin_family`](@ref)).

The hyperparameters `θ` are those of the family, then the cure coefficients,
then those of the link (e.g. [`LogOffsetLink`](@ref)), as in R-INLA. Other
families are given by [`Family`](@ref) or the type-based interface of
[`AbstractFamily`](@ref).
"""
function Likelihood(F::Type{<:Distribution}; link::Union{Nothing, Link} = nothing, cure::Integer = 0, kwargs...)
    family, rest = builtin_family(F; kwargs...)
    variant = get(rest, :variant, 0)
    variant == 0 || throw(ArgumentError("$F has variants 0:0, not $variant"))
    overrides = (; (k => v for (k, v) in pairs(rest) if !(k in (:variant, :survival)))...)
    return Likelihood(family; link = something(link, default_link(family)), cure = cure, overrides...)
end

Likelihood(d::Distribution; kwargs...) = Likelihood(family_type(d); kwargs...)

# The family the front end makes a likelihood of: a family, or R-INLA's
# family of a Distributions.jl type or instance (with R-INLA's survival
# defaults if the responses are survival times).
front_end_family(f::AbstractFamily; survival::Bool = false) = f
front_end_family(f; survival::Bool = false) = first(builtin_family(family_type(f); survival = survival))

"""
    with_family(ℓ, family)

The likelihood of `family` (the base of a wrapping family, such as the count
of a zero-inflated one) with the link and hyperparameters of `ℓ`, whose θ
it shares: the wrapper's first hyperparameters are the base's (the size of
a zero-inflated negative binomial before its zero probability), so that the
base's methods read them by name or position.
"""
with_family(ℓ::Likelihood{F, L, N, T}, family::AbstractFamily) where {F, L, N, T} =
    Likelihood{typeof(family), L, N, T}(family, ℓ.link, ℓ.hyperparameters, ℓ.transforms, ℓ.ncure)

function Base.show(io::IO, ℓ::Likelihood)
    print(io, "Likelihood(", ℓ.family, "; link = ", ℓ.link)
    ℓ.ncure > 0 && print(io, ", cure = ", ℓ.ncure)
    print(io, ")")
end

family(ℓ::Likelihood) = ℓ.family
hyperparameters(ℓ::Likelihood) = ℓ.hyperparameters
aux_defaults(ℓ::Likelihood) = merge(aux_defaults(ℓ.family), link_aux_defaults(ℓ.link))
likelihood_family_name(ℓ::Likelihood) = family_name(ℓ.family)

"""
    gaussian_identity(ℓ)

Whether the log-likelihood `ℓ` is Gaussian in `η`: R-INLA's "Gaussian data",
the gaussian, stdgaussian, agaussian and ggaussian families with the identity
link, or a [`Likelihood`](@ref) of a [`gaussian_family`](@ref) with
the identity link. A model whose likelihoods all are takes R-INLA's shortcut:
one Newton step, finite differences with step 1 under [`INLACompat`](@ref),
and no VB correction.
"""
gaussian_identity(::AbstractLikelihood) = false
gaussian_identity(ℓ::Likelihood) = ℓ.link isa IdentityLink && gaussian_family(ℓ.family)

# The layout of θ: the family's hyperparameters, the cure coefficients, the link's.
ncure(ℓ::Likelihood) = ℓ.ncure
nfamily_hyperparameters(::Likelihood{F, L, N}) where {F, L, N} = length(N)
nlink_hyperparameters(ℓ::Likelihood) = link_hyperparameter_count(ℓ.link)
# Views of the internal vector itself, also inside the loops, so that the
# arithmetic on them (the BLAS dot product of the cure covariates) is a plain
# vector's.
link_theta(ℓ::Likelihood, θ) =
    (v = internal_theta(θ); view(v, (lastindex(v) - nlink_hyperparameters(ℓ) + 1):lastindex(v)))
cure_theta(ℓ::Likelihood, θ) = view(internal_theta(θ), nfamily_hyperparameters(ℓ) .+ (1:ncure(ℓ)))

"""
    FamilyTheta(internal, user)

The internal hyperparameters `θ` of a [`Likelihood`](@ref) (a vector:
`θ[k]` is the internal value) together with the family's user-scale values,
computed once per θ: the likelihood's loops over observations pass it in
place of `θ`, so that methods of the likelihood see the same vector and
[`family_theta`](@ref) does not recompute the user scale.
"""
struct FamilyTheta{T, V <: AbstractVector{T}, P <: NamedTuple} <: AbstractVector{T}
    internal::V
    user::P
end

Base.size(θ::FamilyTheta) = size(θ.internal)
Base.getindex(θ::FamilyTheta, i::Int) = θ.internal[i]
Base.IndexStyle(::Type{<:FamilyTheta}) = IndexLinear()

"""
    family_theta(ℓ::Likelihood, θ)

The family's hyperparameters on the user scale, as a `NamedTuple`, from the
likelihood's internal θ vector (by the transforms of its hyperparameters).
"""
function family_theta(ℓ::Likelihood{F, L, N}, θ::AbstractVector) where {F, L, N}
    internal = ntuple(k -> θ[k], Val(length(N)))
    return NamedTuple{N}(map(to_user, ℓ.transforms, internal))
end
family_theta(::Likelihood, θ::FamilyTheta) = θ.user

bind_theta(ℓ::Likelihood, θ::AbstractVector) = FamilyTheta(θ, family_theta(ℓ, θ))
bind_theta(::Likelihood, θ::FamilyTheta) = θ

# The internal θ vector as the engine gives it, also inside the loops.
internal_theta(θ::FamilyTheta) = θ.internal
internal_theta(θ) = θ

inverse_link(ℓ::Likelihood, η, θ, aux) = inverse_link(ℓ.link, η, link_theta(ℓ, θ), aux)
link_probabilities(ℓ::Likelihood, η, θ, aux) = link_probabilities(ℓ.link, η, link_theta(ℓ, θ), aux)
link_logit(ℓ::Likelihood, η, θ, aux) = link_logit(ℓ.link, η, link_theta(ℓ, θ), aux)

distribution(ℓ::Likelihood, η, θ, aux) =
    distribution(ℓ.family, inverse_link(ℓ, η, θ, aux), family_theta(ℓ, θ), aux)

# Through the likelihood's distribution, which is the family's at the mean
# unless the family defines it in terms of η (a FamilyDistribution for a
# family given by its log-density).
loglik(ℓ::Likelihood, y, η, θ, aux) = logpdf(distribution(ℓ, η, θ, aux), y)

# Under INLACompat, R-INLA's arithmetic where the family gives it (in terms of
# η and the internal θ), otherwise the exact log-likelihood. The numerics are
# not dispatched on, so that a family's methods for `::INLACompat` or
# `::Numerics` are more specific than these.
function loglik(ℓ::Likelihood, y, η, θ, aux, numerics::Union{Nothing, Numerics})
    numerics isa INLACompat || return loglik(ℓ, y, η, θ, aux)
    value = compat_logpdf(ℓ.family, ℓ.link, y, η, θ, aux)
    return value === nothing ? loglik(ℓ, y, η, θ, aux) : value
end

"""
    compat_logpdf(f, link, y, η, θ, aux)

The log-likelihood of family `f` as R-INLA computes it, for
[`INLACompat`](@ref), from the linear predictor `η` and the internal θ
vector, or `nothing` (the default) to use the exact one.
"""
compat_logpdf(::AbstractFamily, link, y, η, θ, aux) = nothing

"""
    compat_cdf(f, link, y, η, θ, aux)

The CDF of family `f` as R-INLA computes it, for PIT values under
[`INLACompat`](@ref), or `nothing` (the default) to use the exact one.
"""
compat_cdf(::AbstractFamily, link, y, η, θ, aux) = nothing

has_cdf(ℓ::Likelihood) = has_family_cdf(ℓ.family)

function likelihood_cdf(ℓ::Likelihood, y, η, θ, aux, numerics::Numerics)
    value = numerics isa INLACompat ? compat_cdf(ℓ.family, ℓ.link, y, η, θ, aux) : nothing
    return value === nothing ? cdf(distribution(ℓ, η, θ, aux, numerics), y) : value
end

check_response(ℓ::Likelihood, y, θ, aux, i) = check_family_response(ℓ, y, θ, aux, i)

function check_family_response(ℓ::Likelihood, y, θ, aux, i)
    θb = bind_theta(ℓ, θ)
    valid = family_check(ℓ.family, y, inverse_link(ℓ, 0.0, θb, aux), θb.user, aux)
    if valid === nothing
        d = distribution(ℓ, 0.0, θb, aux)
        insupport(d, y) || throw(DomainError(y, "observation $i is outside the support of $(typeof(d))"))
    else
        valid || throw(DomainError(y, "observation $i is not a valid response of the $(family_name(ℓ.family)) family"))
    end
    return nothing
end

has_analytic_derivatives(ℓ::Likelihood) = has_family_derivatives(ℓ.family, ℓ.link)
analytic_derivatives(ℓ::Likelihood, y, η, θ, aux) =
    (loglik(ℓ, y, η, θ, aux), family_derivatives(ℓ.family, y, η, family_theta(ℓ, θ), aux)...)

# The derivatives of a block of observations, one observation at a time, with
# the user-scale θ computed once (bind_theta): the hot loop of the Newton
# iterations. The arithmetic is that of the generic methods (likelihood.jl).
function loglik_derivatives(ℓ::Likelihood, y, η, θ, aux, method::AnalyticDerivatives)
    (has_analytic_derivatives(ℓ) && eltype(y) <: Real) ||
        return loglik_derivatives(ℓ, y, η, θ, aux, AutomaticDerivatives(method.fallback))
    θb = bind_theta(ℓ, θ)
    return unzip3([analytic_derivatives(ℓ, y[i], η[i], θb, observation_aux(aux, i)) for i in eachindex(y, η)])
end

function loglik_derivatives(ℓ::Likelihood, y, η, θ, aux, method::AutomaticDerivatives)
    θb = bind_theta(ℓ, θ)
    return unzip3([automatic_derivatives(ℓ, y[i], η[i], θb, observation_aux(aux, i), method.backend)
                   for i in eachindex(y, η)])
end

function loglik_derivatives(ℓ::Likelihood, y, η, θ, aux, method::FiniteDifferenceDerivatives)
    θb = bind_theta(ℓ, θ)
    return unzip3(map(eachindex(y, η)) do i
        auxi = observation_aux(aux, i)
        inla_stencil_derivatives(xs -> loglik_batch(ℓ, y[i], 0.0, xs, θb, auxi, method.numerics), η[i], method.step;
                                 batch = true, stencil = method.stencil)
    end)
end

# (f, f′, f″) of one observation by automatic differentiation: one evaluation
# at nested dual numbers, as DifferentiationInterface takes it.
automatic_derivatives(ℓ, y, η, θ, aux, backend) =
    value_derivative_and_second_derivative(e -> loglik(ℓ, y, e, θ, aux), backend, η)

"""
    clamped_curvature(f::AbstractFamily)

Whether the curvature of the log-likelihood's expansions is clamped by the
engine's `cmin` (R-INLA's `cmin`, see [`expansion`](@ref)): true for all
but terms that are not a likelihood of data, such as R-INLA's `fl`.
"""
clamped_curvature(::AbstractFamily) = true

function expansion(ℓ::Likelihood, y, x0, offset, θ, aux, weights, method::DerivativeMethod;
                   cmin::Real = -Inf, scale = nothing)
    analytic = method isa AnalyticDerivatives && has_analytic_derivatives(ℓ) && eltype(y) <: Real
    backend = method isa AnalyticDerivatives ? method.fallback : method.backend
    cmin = clamped_curvature(ℓ.family) ? cmin : -Inf
    return analytic ? expansion_loop(ℓ, y, x0, offset, θ, aux, weights, cmin, analytic_derivatives, scale) :
           expansion_loop(ℓ, y, x0, offset, θ, aux, weights, cmin,
                          (ℓ, y, η, θ, aux) -> automatic_derivatives(ℓ, y, η, θ, aux, backend), scale)
end

# With R-INLA's lp.scale (`scale`), the derivatives in x of log π(y | offset + scale·x).
function expansion_loop(ℓ, y, x0, offset, θ, aux, weights, cmin, derivatives, scale = nothing)
    θb = bind_theta(ℓ, θ)
    n = length(y)
    a, b, c = Vector{Float64}(undef, n), Vector{Float64}(undef, n), Vector{Float64}(undef, n)
    for i in eachindex(y, x0)
        if scale === nothing
            f0, df, ddf = derivatives(ℓ, y[i], offset[i] + x0[i], θb, observation_aux(aux, i))
        else
            f0, df, ddf = derivatives(ℓ, y[i], scaled_predictor(scale[i], x0[i], offset[i]), θb, observation_aux(aux, i))
            df, ddf = scale[i] * df, scale[i]^2 * ddf
        end
        a[i], b[i], c[i] = taylor_coefficients(f0, df, ddf, x0[i], weights[i]; cmin = cmin)
    end
    return a, b, c
end

function expansion(ℓ::Likelihood, y, x0, offset, θ, aux, weights, method::FiniteDifferenceDerivatives;
                   cmin::Real = -Inf, scale = nothing)
    cmin = clamped_curvature(ℓ.family) ? cmin : -Inf
    θb = bind_theta(ℓ, θ)
    n = length(y)
    a, b, c = Vector{Float64}(undef, n), Vector{Float64}(undef, n), Vector{Float64}(undef, n)
    for i in eachindex(y, x0)
        auxi = observation_aux(aux, i)
        values = xs -> scaled_loglik_batch(ℓ, y[i], offset[i], scale === nothing ? 1.0 : scale[i], xs, θb, auxi,
                                           method.numerics)
        f0, df, ddf = inla_stencil_derivatives(values, x0[i], method.step; batch = true, stencil = method.stencil)
        a[i], b[i], c[i] = inla_taylor_coefficients(f0, df, ddf, x0[i], weights[i]; cmin = cmin)
    end
    return a, b, c
end

"""
    FamilyFittedMap(likelihood, θ, aux)

The map from an observation's linear predictor to its fitted value for a
[`Likelihood`](@ref) whose family defines [`family_fitted`](@ref): the
fitted value at the hyperparameters `θ` (the mode) and the observation's
auxiliary data.
"""
struct FamilyFittedMap{L <: Likelihood, T, A}
    likelihood::L
    θ::T
    aux::A
end

function map_value(m::FamilyFittedMap, η)
    ℓ = m.likelihood
    return family_fitted(ℓ.family, inverse_link(ℓ, η, m.θ, m.aux), family_theta(ℓ, m.θ), m.aux)
end
map_log_derivative(m::FamilyFittedMap, η) = log(abs(ForwardDiff.derivative(e -> map_value(m, e), η)))
map_increasing(m::FamilyFittedMap) = link_increasing(m.likelihood)

function fitted_map(ℓ::Likelihood, θ, aux)
    has_family_fitted(ℓ.family) && return FamilyFittedMap(ℓ, θ, aux)
    return ℓ.link isa ParameterisedLink ? LikelihoodInverseLink(ℓ, θ, aux) : InverseLink(ℓ.link)
end
