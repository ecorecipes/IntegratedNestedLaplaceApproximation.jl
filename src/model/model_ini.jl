# The inputs of a model as R-INLA reads them back from its Model.ini file:
# R writes initial values (and so fixed hyperparameters), the priors of
# fixed effects and some models' arguments with `cat`, to 7 significant
# digits, and prior parameters with `as.character`, to 15. Docs: docs/src/guide/numerics.md.

"""
    ini_digits(x, digits)

`x` written with `digits` significant digits (rounded to nearest, ties to
even, as C's `printf` rounds) and read back, as R-INLA's Model.ini passes
numbers from R to its C program.
"""
function ini_digits(x::Real, digits::Integer)
    (isfinite(x) && !iszero(x)) || return Float64(x)
    e = floor(Int, log10(abs(Float64(x))))
    while true
        m = round(BigInt, big(Float64(x)) * big(10.0)^(digits - 1 - e), RoundNearest)
        abs(m) >= big(10)^digits && (e += 1; continue)
        abs(m) < big(10)^(digits - 1) && (e -= 1; continue)
        return parse(Float64, string(m, "e", e - digits + 1))
    end
end

"""
    ini_prior(prior)

A hyperparameter prior with its parameters rounded to 15 significant digits,
as R-INLA's C program reads them. Priors that R-INLA passes as tables or
files (or that have no parameters) are unchanged.
"""
ini_prior(prior::HyperPrior) = prior
ini_prior(p::LogGamma) = LogGamma(ini_digits(p.shape, 15), ini_digits(p.rate, 15))
ini_prior(p::GaussianPrior) = GaussianPrior(ini_digits(p.mean, 15), ini_digits(p.precision, 15))
ini_prior(p::PCPrecision) = PCPrecision(ini_digits(p.u, 15), ini_digits(p.α, 15))
ini_prior(p::PCCorrelation0) = PCCorrelation0(ini_digits(p.u, 15), ini_digits(p.α, 15))
ini_prior(p::PCRange) = PCRange(p.range0, p.α, p.dim, ini_digits(p.λ, 15))     # pc.matern's λ₁ and λ₂
ini_prior(p::PCStdev) = PCStdev(p.σ0, p.α, ini_digits(p.λ, 15))

"""
    model_ini(model, numerics)

The model as R-INLA sees it after writing and reading its Model.ini file:
under [`INLACompat`](@ref) the hyperparameters' initial (or fixed) values
([`ini_initial`](@ref)), the fixed effects' prior means and precisions and
the models' arguments that R writes with `cat` ([`ini_latent`](@ref)) are
rounded to 7 significant digits and the parameters of the usual priors to 15
([`ini_prior`](@ref)).
Unchanged under other numerics.
"""
model_ini(model::LatentGaussianModel, ::Numerics) = model

"""
    ini_initial(likelihood, k, h)

The initial value of the `k`th hyperparameter `h` of an observation block's
`likelihood` as R-INLA's C program takes it: as R writes it to Model.ini, to
7 significant digits, unless R passes `NA` and the program computes it (as
for the default cut-points of [`CumulativeOrdinal`](@ref)).
"""
ini_initial(::AbstractLikelihood, k::Integer, h::Hyperparameter) = ini_digits(h.initial, 7)

function model_ini(m::LatentGaussianModel, ::INLACompat)
    nobs = length(m.observations)
    initial(c, k, h) = c <= nobs ? ini_initial(m.observations[c].likelihood, k, h) : ini_digits(h.initial, 7)
    hyper = [[Hyperparameter(h.name, h.transform, ini_prior(h.prior), initial(c, k, h), h.fixed, h.user_name)
              for (k, h) in enumerate(hs)] for (c, hs) in enumerate(m.hyper)]
    fixed = FixedEffects(m.fixed.names, ini_digits.(m.fixed.mean, 7), ini_digits.(m.fixed.precision, 7))
    terms = [LatentTerm(t.name, ini_latent(t.model), t.group, t.nrep, t.constraints, t.diagonal, t.rankdef, t.sumzero,
                        t.vb_correct) for t in m.terms]
    return LatentGaussianModel(terms, fixed, m.ranges, m.A, m.offset, m.observations, m.constraints, hyper, m.free,
                               m.structure, m.n_apredictor, m.theta_prior, m.gaussian_check)
end

"""
    ini_latent(model)

A latent model with the arguments that R writes to Model.ini with `cat`, to 7
significant digits, as R-INLA's C program reads them: [`SLM`](@ref)'s
`rho_min` and `rho_max`. Other models are unchanged.
"""
ini_latent(model::AbstractLatentModel) = model
