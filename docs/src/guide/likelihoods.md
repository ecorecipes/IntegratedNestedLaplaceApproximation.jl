```@meta
CurrentModule = IntegratedNestedLaplaceApproximation
```

# Adding a likelihood

A likelihood family is one object, from which the package derives
everything else it needs: the log-likelihood and its derivatives in the
linear predictor, PIT values, CPO, DIC, WAIC and the saturated deviance,
censored, truncated and cure survival responses, fitted values, response
checks and the names in the summaries. There are two ways to define one:

* [`Family`](@ref)`(name; ...)`, for users: a link, named hyperparameters,
  auxiliary data and either a Distributions.jl distribution or a
  log-density, as Julia functions;
* the type-based interface, for package code: a struct `F <:`
  [`AbstractFamily`](@ref) and two methods. `Family` is one implementation
  of it.

R-INLA, by contrast, adds a family by editing its R tables of models, its
parser and its C code; users write `cloglike` C code, compile it and
register it with `inla.cloglike.define` (see the vignette
`77_custom_likelihood`, which defines the same distribution both ways).

## A family from a distribution

A family maps the mean `μ = g⁻¹(η)` of an observation (with any offset in
`η`), its hyperparameters `θ` and its auxiliary data `aux` to a
Distributions.jl distribution. R-INLA's negative binomial, with a size
hyperparameter and an exposure `E`, is

```julia
nb = Family("nbinomial"; link = LogLink(), aux = (E = 1.0,),
            hyperparameters = (size = (transform = LogTransform(), prior = PCMGamma(7), initial = log(10)),),
            distribution = (μ, θ, aux) -> NegativeBinomial(θ.size, θ.size / (θ.size + aux.E * μ)))

fit = inla(@inlaformula(y ~ 1 + x + f(g, IID())), df; family = nb, E = :E)
```

`θ` is a named tuple of the hyperparameters on their own scale (`θ.size` is
the size, not its logarithm), computed once for each θ the inference visits.
The hyperparameter is named "size for the nbinomial observations" by
R-INLA's convention ("log size for the nbinomial observations" on the
internal scale).

A family is used wherever a built-in family is: as `family` in
[`inla`](@ref) and [`observation`](@ref), in a vector of families with
`family_index`, or through [`Likelihood`](@ref), which overrides its link
and priors as for the built-in families:

```julia
inla(formula, df; family = Likelihood(nb; size = PCMGamma(5)), E = :E)
inla(formula, df; family = [Normal(), nb], family_index = :k, E = :E)
observation(@inlaformula(y ~ Intercept + field), df; family = nb, E = :E)
```

## A family from a log-density

For a distribution that Distributions.jl lacks, give its log-density
`logpdf(y, μ, θ, aux)`, with all normalising constants, and optionally its
CDF `cdf(y, μ, θ, aux)` (for PIT values and censored responses) and upper
tail `ccdf` (`1 - cdf` by default). The Conway–Maxwell–Poisson, whose
normalising constant is a series:

```julia
using SpecialFunctions: loggamma

function compoisson_logpdf(y, logμ, ν)
    terms = [ν * (j * logμ - loggamma(j + 1.0)) for j in 0:100]
    m = maximum(terms)
    return ν * (y * logμ - loggamma(y + 1.0)) - (m + log(sum(exp.(terms .- m))))
end

compoisson = Family("compoisson"; link = LogLink(),
                    hyperparameters = (nu = (transform = LogTransform(), prior = GaussianPrior(0, 1)),),
                    logpdf = (y, μ, θ, aux) -> compoisson_logpdf(y, log(μ), θ.nu),
                    cdf = (y, μ, θ, aux) -> sum(k -> exp(compoisson_logpdf(k, log(μ), θ.nu)), 0:Int(y)),
                    check = (y, aux) -> isinteger(y) && y >= 0)
```

`check(y, aux)` says whether a response is valid; by default a response is
valid if it is in the distribution's support (or has a finite log-density).
The functions must accept ForwardDiff's dual numbers for `μ`, `η` and `θ`.
Where the density is smooth at a point at which a quantity can be exactly
zero, such as a residual, branch on its sign with a comparison,
`z >= 0 ? f(z) : g(z)`, rather than through `abs` or `sign`: at an exact
zero, nested dual numbers can take `abs`'s two branches at different levels,
and the curvature there then has the wrong sign. R-INLA's `exppower`
(`PGeneralizedGaussian`) is not smooth at a zero residual unless its power is
2, and its curvature there jumps as the power crosses 2, so its
θ-derivatives at an exactly zero residual are undefined.

## Hyperparameters

Each hyperparameter is a [`Hyperparameter`](@ref) (with its names), or a
named tuple with

* `prior`: a [`HyperPrior`](@ref) of the internal value, as in R-INLA
  (`LogGamma(1, 5e-5)`, `PCPrecision(1, 0.01)`, …), or a Distributions.jl
  distribution of the value on its own scale (`Gamma(1, 1)` for a
  precision), to which the transform's Jacobian is applied
  ([`UserScalePrior`](@ref));
* `transform`: the map from the internal scale, on which the inference
  works, to the user scale: `LogTransform()`, `LogitTransform()`, … (the
  identity by default);
* `initial` (internal scale, 0 by default) or `value` (user scale), `fixed`,
  and the names `name` (internal scale) and `user_name`.

`Likelihood(f; name = spec)` overrides a hyperparameter as
[`override`](@ref) does, and `Likelihood(f; cure = k)` adds the `k`
coefficients of a cure fraction for survival responses.

## Auxiliary data

`aux` declares the data each observation carries, with defaults:
`(E = 1.0,)`, `(Ntrials = 1,)`, `(scale = 1.0,)` or any other name. The front
end fills them from its keywords, `E = :E`, `Ntrials`, `scale`, or
`aux = (name = :column,)`, and passes each observation's values as `aux`.

## What is derived

* **Derivatives.** The log-likelihood's first two derivatives in `η` come
  from ForwardDiff under exact numerics. `derivatives = (y, η, θ, aux) ->
  (f′, f″)` gives analytic ones, used with the family's own link. Under
  [`INLACompat`](@ref) they are R-INLA's finite differences, as for every
  family.
* **Model criteria.** CPO, PIT, DIC (with the saturated deviance), WAIC and
  deviance residuals ([`model_criteria`](@ref)). Without a CDF the PIT
  values are 0, as in R-INLA.
* **Survival responses.** A response column of [`SurvivalTime`](@ref)s,
  right-, left- and interval-censored or truncated, and cure fractions,
  for any family with a CDF.
* **Fitted values.** The inverse link of the linear predictor, as in R-INLA,
  or `fitted(μ, θ, aux)` if given (increasing in `μ`).
* **Draws.** A family given by a distribution can be sampled
  (`rand(distribution(likelihood, η, θ, aux))`).

A family whose observations are Gaussian with mean `μ` and a variance that
does not depend on it declares so with `gaussian = true`: with the identity
link the model then takes R-INLA's shortcut for Gaussian data (one Newton
step, no VB correction; see [`gaussian_identity`](@ref)).

## R-INLA's arithmetic

Under `INLACompat()` the package follows R-INLA's algorithm. Several
built-in families also compute their log-likelihoods with R-INLA's
arithmetic (its fast `exp` and `log`, its tables of log-factorials, its
fused multiply-adds), so that their fits reproduce R-INLA's to the last bit.
A family defined from Distributions.jl evaluates the same function in
Julia's arithmetic, which differs in the last bits; R-INLA's finite
differences (step 10⁻³) and its optimiser amplify such differences to
about 10⁻⁴ of a posterior standard deviation, well within the tolerances of
the comparisons with R-INLA. A family opts in to R-INLA's arithmetic with
`compat`: functions of the linear predictor `η` and the internal θ vector,
as R-INLA's C code computes them, used under `INLACompat()` only:

```julia
const M = IntegratedNestedLaplaceApproximation

# loglikelihood_poisson of R-INLA's inla-likelihood.c: its exp, log and log-factorials
function rinla_poisson(y, η, θ, aux)
    normc = fma(y, aux.E > 0 ? M.amath_log(aux.E) : 0.0, -M.inla_lnfact(y))
    return fma(-aux.E, M.amath_exp(η), y > 0 ? fma(y, η, normc) : normc)
end

poisson = Family("poisson"; link = LogLink(), aux = (E = 1.0,), distribution = (μ, θ, aux) -> Poisson(aux.E * μ),
                 compat = (logpdf = rinla_poisson,))
```

With R-INLA's own Poisson arithmetic and CDF, such a family reproduces
R-INLA's fit of a Poisson model bit for bit
(`test/frontend/test_family_parity.jl`). For survival responses `compat` can
also give `logccdf(y, η, θ, aux)`, the log survival function, from which
R-INLA with its fork's `fix/126-survival-truncation-precision-loss` computes
the censored and truncated observations (without it, `log1p(-cdf)`). Under
exact numerics, families re-expressed from R-INLA's give the built-in
families' fits bit for bit when their arithmetic is the same (with the
built-ins' analytic derivatives where they have them), and otherwise to
machine precision.

## The type-based interface

Package code defines a struct, a subtype of [`AbstractFamily`](@ref), and
two methods: [`family_name`](@ref) and [`distribution`](@ref)`(f, μ, θ,
aux)` (or [`family_logpdf`](@ref) for a distribution that Distributions.jl
lacks). R-INLA's variants and a family's options (a censoring value, a
parameterisation, a number of strata) are fields of the struct, checked by
its constructor, so that the methods dispatch on them or read them. A
family whose responses are [`MData`](@ref) defines its log-density (and
check) for `y::MData`. The other methods are optional:

```julia
struct GeneralisedPoisson <: AbstractFamily end

IntegratedNestedLaplaceApproximation.family_name(::GeneralisedPoisson) = "gpoisson"
IntegratedNestedLaplaceApproximation.aux_defaults(::GeneralisedPoisson) = (E = 1.0,)
IntegratedNestedLaplaceApproximation.default_link(::GeneralisedPoisson) = LogLink()
IntegratedNestedLaplaceApproximation.default_hyperparameters(::GeneralisedPoisson) =
    (phi = Hyperparameter("Log overdispersion for gpoisson", LogTransform(), LogGamma(1, 1), 0.0;
                          user_name = "Overdispersion for gpoisson"),)
IntegratedNestedLaplaceApproximation.distribution(::GeneralisedPoisson, μ, θ, aux) =
    IntegratedNestedLaplaceApproximation.GeneralizedPoisson(aux.E * μ, θ.phi, 1.0)
```

| Method | Default | Purpose |
|:--|:--|:--|
| [`family_name`](@ref) | required | names of hyperparameters, messages |
| [`distribution`](@ref) or [`family_logpdf`](@ref) | required | the observation model |
| [`default_hyperparameters`](@ref) | none | names, transforms, priors, initial values |
| [`aux_defaults`](@ref) | none | auxiliary data |
| [`default_link`](@ref) | identity | the link |
| [`family_cdf`](@ref), [`family_ccdf`](@ref), [`has_family_cdf`](@ref) | from the distribution | PIT values, censoring |
| [`family_derivatives`](@ref), [`has_family_derivatives`](@ref) | ForwardDiff | analytic η-derivatives |
| [`family_fitted`](@ref), [`has_family_fitted`](@ref) | `μ` | fitted values |
| [`family_check`](@ref) | support | response checks |
| [`cure_defaults`](@ref) | `("<name>-Cure", -7, -4)` | cure fractions |
| [`family_for_data`](@ref) | the family | options taken from the data |
| [`gaussian_family`](@ref) | false | R-INLA's Gaussian-data shortcut with the identity link ([`gaussian_identity`](@ref)) |
| [`clamped_curvature`](@ref) | true | whether `cmin` clamps the expansions' curvature |
| [`check_link`](@ref) | all but the quantile links | the links the family takes, checked when its likelihood is made |
| [`compat_logpdf`](@ref), [`compat_cdf`](@ref) | none | R-INLA's arithmetic under `INLACompat()` |

[`Likelihood`](@ref)`(f; ...)` makes the likelihood of a family, a
`Likelihood{F}`. A family that needs more than the mean, such as a binomial
that takes the logit of its probability from the link without rounding, or
that computes from the internal θ as R-INLA's C code does, adds methods of
the likelihood itself, in terms of `η` and the internal θ vector:
`distribution(ℓ::Likelihood{F}, η, θ, aux)` (with `distribution(ℓ, η, θ,
aux, ::INLACompat)` for R-INLA's approximations), `loglik(ℓ::Likelihood{F},
y::Real, η, θ, aux[, ::INLACompat])` (a faster or R-INLA's log-likelihood),
`likelihood_cdf`, `loglik_batch` (R-INLA's evaluation of several points in
one call) and `analytic_derivatives`. Within the likelihood's loops θ is
then a [`FamilyTheta`](@ref), the internal vector together with its
user-scale values ([`family_theta`](@ref)). The log-likelihood is that of
the likelihood's distribution unless the family defines it: a family with a
distribution writes a faster log-density as a method of the likelihood, and
[`family_logpdf`](@ref) gives the log-density of a family without one.

[`UserLikelihood`](@ref), R-INLA's `cloglike`, is such a family: its
functions take the response, the linear predictor and the internal θ
vector, as R-INLA's C interface does.

## R-INLA's families

Every family of R-INLA that the package has is a family of this interface,
a subtype of [`BuiltinFamily`](@ref). The Distributions.jl types and the
package's own (`Poisson`, `Weibull`, `ZeroInflated{Poisson}`,
[`ThinnedPoisson`](@ref), …) name them, so that `family = Poisson()`,
`family = Poisson` and `Likelihood(Weibull; survival = true, variant = 1)`
give R-INLA's families: [`builtin_family`](@ref) maps the type and the
keywords (the variant, `survival`, the family's options) to the family.
Adding one of R-INLA's families to the package involves

1. a struct `XFamily <: BuiltinFamily`, with the variant and options as
   fields, and `builtin_family(::Type{X}; options..., kwargs...)`, which
   checks them and returns the family and the remaining keywords (the
   hyperparameters to override), with `X` a Distributions.jl type or a new
   abstract type for the family's name;
2. [`family_name`](@ref) (R-INLA's), [`default_hyperparameters`](@ref)
   (R-INLA's names, priors and initial values), [`aux_defaults`](@ref) and
   [`default_link`](@ref);
3. [`distribution`](@ref)`(f, μ, θ, aux)` from the mean and the user-scale
   θ, or `distribution(ℓ::Likelihood{XFamily}, η, θ, aux)` from the linear
   predictor and the internal θ where the family needs the link or R-INLA's
   own expressions;

R-INLA's `bell` (`src/likelihoods/poisson_families.jl`), whose distribution
`Bell` the package defines, is the whole pattern:

```julia
struct BellFamily <: BuiltinFamily end

builtin_family(::Type{Bell}; kwargs...) = (BellFamily(), kwargs)
family_name(::BellFamily) = "bell"
aux_defaults(::BellFamily) = (E = 1.0,)
default_link(::BellFamily) = LogLink()
distribution(::BellFamily, μ, θ, aux) = Bell(lambert_w0(aux.E * μ))
```

after which `Likelihood(Bell)`, `family = Bell` and `family = Bell()` are
R-INLA's `bell`. A family with options takes them as keywords of
`builtin_family`, as the negative binomial its variant:

```julia
struct NegativeBinomialFamily <: BuiltinFamily
    variant::Int
end

builtin_family(::Type{NegativeBinomial}; variant::Integer = 0, kwargs...) =
    (NegativeBinomialFamily(checked_variant(NegativeBinomial, variant, 0:2)), kwargs)
```

and, where they apply, analytic derivatives
([`has_family_derivatives`](@ref), [`family_derivatives`](@ref)), a cure
model ([`cure_defaults`](@ref)), options from the data
([`family_for_data`](@ref)), the links it takes ([`check_link`](@ref): a
quantile link needs the family's map from the quantile to its parameter),
and R-INLA's arithmetic as methods of the
likelihood for `::INLACompat`. Everything else, from the model criteria to
survival responses and the front end's handling of auxiliary data, follows.
A wrapping family (zero-inflated, hurdle, mixtures) holds its base family,
whose likelihood with the wrapper's link and hyperparameters is
[`with_family`](@ref)`(ℓ, base)`.
