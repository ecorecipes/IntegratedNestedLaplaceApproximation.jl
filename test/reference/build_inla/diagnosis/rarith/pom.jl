# R-INLA's arithmetic for pom (4 classes, logit), redefining package
# internals in this session only (a reference for the port, not a fix in
# place): the initial values, which inla-parse.c computes in C when R passes
# NA (_Q(x) = log(x/(1 - x)), libamath's log, not rounded to Model.ini's 7
# digits), the log-likelihood (loglikelihood_pom) and the Dirichlet prior
# (priorfunc_dirichlet with GSL's gsl_ran_dirichlet_lnpdf). With all three,
# INLACompat's fit of family_pom is the deterministic golden's bit for bit.
# POM_FIX_INITIAL, POM_FIX_LOGLIK, POM_FIX_PRIOR = "0" leave one out.
using IntegratedNestedLaplaceApproximation: amath_log, amath_exp, Hyperparameter, FixedEffects, LatentGaussianModel,
    ini_prior, ini_digits, Likelihood, CumulativeOrdinalFamily, DirichletCutpoints
const POM_K = 4
Qc(x) = amath_log(x / (1.0 - x))
pom_initial(k) = k == 1 ? Qc(1.0 / (POM_K + 1.0)) : amath_log(Qc(k / (POM_K + 1.0)) - Qc((k - 1) / (POM_K + 1.0)))
if get(ENV, "POM_FIX_INITIAL", "1") == "1"
    @eval IntegratedNestedLaplaceApproximation function model_ini(m::LatentGaussianModel, ::INLACompat)
        init(h) = (mm = match(r"^theta(\d+) for POM$", h.name)) === nothing ? ini_digits(h.initial, 7) : Main.pom_initial(parse(Int, mm[1]))
        hyper = [[Hyperparameter(h.name, h.transform, ini_prior(h.prior), init(h), h.fixed, h.user_name) for h in hs] for hs in m.hyper]
        fixed = FixedEffects(m.fixed.names, ini_digits.(m.fixed.mean, 7), ini_digits.(m.fixed.precision, 7))
        return LatentGaussianModel(m.terms, fixed, m.ranges, m.A, m.offset, m.observations, m.constraints, hyper, m.free,
                                   m.structure, m.n_apredictor)
    end
end
if get(ENV, "POM_FIX_LOGLIK", "1") == "1"
    @eval IntegratedNestedLaplaceApproximation function loglik(ℓ::Likelihood{CumulativeOrdinalFamily}, y::Real, η::Float64, θ, aux, ::INLACompat)
        K = ℓ.family.classes
        α = Vector{Float64}(undef, K)
        for k in 1:(K - 1)
            α[k] = k == 1 ? Float64(θ[1]) : α[k - 1] + amath_exp(Float64(θ[k]))
        end
        F(x) = 1.0 / (1.0 + amath_exp(-x))
        k = Int(y)
        P = k == 1 ? F(α[1] - η) : k == K ? 1.0 - F(α[K - 1] - η) : F(α[k] - η) - F(α[k - 1] - η)
        return amath_log(P)
    end
end
function rinla_dirichlet(x::AbstractVector, a::Float64, K::Int)
    xx, qs, v = zeros(K), zeros(K), zeros(K)
    xx[1] = x[1]
    for k in 2:(K - 1)
        xx[k] = xx[k - 1] + amath_exp(x[k])
    end
    F(t) = 1.0 / (1.0 + amath_exp(-t))
    for k in 1:(K - 1)
        qs[k] = F(xx[k])
    end
    v[1] = qs[1]
    for k in 2:(K - 1)
        v[k] = qs[k] - qs[k - 1]
    end
    v[K] = 1.0 - qs[K - 1]
    ld = GSL.ran_dirichlet_lnpdf(K, fill(a, K), v)
    f(t) = (e = amath_exp(-t); amath_exp(-t) / ((1.0 + e) * (1.0 + e)))
    ld += amath_log(f(xx[1]))
    for k in 2:(K - 1)
        ld += amath_log(f(xx[k])) + x[k]
    end
    return ld
end
if get(ENV, "POM_FIX_PRIOR", "1") == "1"
    @eval IntegratedNestedLaplaceApproximation logdensity(p::DirichletCutpoints, θ::AbstractVector{Float64}, ::INLACompat) =
        p.cdf == :logit ? Main.rinla_dirichlet(θ, p.a, p.classes) : logdensity(p, θ)
end
