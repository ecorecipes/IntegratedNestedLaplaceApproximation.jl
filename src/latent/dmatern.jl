# A dense Matérn Gaussian field at given points (R-INLA's `dmatern`).
# Docs: docs/src/guide/spatial.md.

"""
    DMatern(locations; precision = nothing, range = nothing, nu = nothing)

A Gaussian field with Matérn covariance at `n` points (R-INLA's `dmatern`),
`locations` being an `n × dim` matrix (or a vector of 1-D positions):
`Q = τ C⁻¹` with the Matérn correlation

    Cᵢⱼ = 2^{1-ν}/Γ(ν) (κdᵢⱼ)^ν K_ν(κdᵢⱼ),   κ = √(8ν)/ρ,

`dᵢⱼ` the Euclidean distance (`Cᵢⱼ = 1` for `dᵢⱼ ≤ 1e-12`), range `ρ` and
smoothness `ν`. `Q` is dense, so the model suits small `n`. The term's values
are `1, …, n`. The normalising constant is the exact
`(n - r) (log(1/√(2π)) + ½ (log τ - log|C|/n))`.

Hyperparameters: `log τ` (`PCPrecision(1, 0.01)`, initial 3), `log ρ`
(`PCRange(1, 0.5; dim)`, initial 0) and `log ν` (`LogGamma(0.5, 1)`,
initial `log 0.5`, fixed).

R-INLA's `extra()` for dmatern overwrites its running total with `1/τ` while
it computes `log|C|` (inlaprog/src/inla.c, `case F_DMATERN`): its log
posterior loses every term added before it (the likelihoods' hyperpriors,
the fixed effects' constants and the earlier `f()` terms) and gains `1/τ`.
That bug is not reproduced.
"""
struct DMatern <: AbstractLatentModel
    locations::Matrix{Float64}
    distances::Matrix{Float64}
    precision::Hyperparameter
    range::Hyperparameter
    nu::Hyperparameter
end

function DMatern(locations::AbstractVecOrMat; precision = nothing, range = nothing, nu = nothing,
                 numerics::Numerics = ExactNumerics())
    loc = locations isa AbstractVector ? reshape(Float64.(locations), :, 1) : Matrix{Float64}(locations)
    n, dim = size(loc)
    n >= 2 || throw(ArgumentError("dmatern needs at least two locations"))
    τ = Hyperparameter("Log precision", LogTransform(), PCPrecision(1.0, 0.01), 3.0; user_name = "Precision")
    ρ = Hyperparameter("log range", LogTransform(), PCRange(1.0, 0.5; dim = dim), 0.0; user_name = "Range")
    ν = Hyperparameter("log nu", LogTransform(), LogGamma(0.5, 1.0), log(0.5); fixed = true, user_name = "Nu")
    return DMatern(loc, dmatern_distances(loc, numerics), override(τ, precision), override(ρ, range), override(ν, nu))
end

dmatern_distances(loc, ::Numerics) =
    [sqrt(sum((loc[i, k] - loc[j, k])^2 for k in axes(loc, 2))) for i in axes(loc, 1), j in axes(loc, 1)]

# R-INLA's (inla-parse.c): the squared differences summed fused.
function dmatern_distances(loc, ::INLACompat)
    n = size(loc, 1)
    D = zeros(n, n)
    for i in 1:n, j in (i + 1):n
        s = 0.0
        for k in axes(loc, 2)
            t = loc[i, k] - loc[j, k]
            s = fma(t, t, s)
        end
        D[i, j] = D[j, i] = sqrt(s)
    end
    return D
end

nlatent(m::DMatern) = size(m.locations, 1)
nvalues(m::DMatern) = nlatent(m)
hyperparameters(m::DMatern) = [m.precision, m.range, m.nu]
function bind_values(m::DMatern, values; numerics = ExactNumerics())
    check_nvalues(m, values)
    numerics isa INLACompat || return m
    return DMatern(m.locations, dmatern_distances(m.locations, numerics), m.precision, m.range, m.nu)
end

"""
    matern_correlation(d, range, ν)

The Matérn correlation at distance `d` with R-INLA's range
parameterisation, `κ = √(8ν)/range` (1 for `d ≤ 1e-12`).
"""
function matern_correlation(d, range, ν)
    d <= 1e-12 && return one(range * ν)
    x = sqrt(8ν) / range * d
    return 1 / 2^(ν - 1) / gamma(ν) * x^ν * besselk(ν, x)
end

# Automatic derivatives of besselk in its order are not available: the
# derivative in ν is a central difference.
function matern_correlation(d, range, ν::ForwardDiff.Dual{T}) where {T}
    v = ForwardDiff.value(ν)
    h = cbrt(eps()) * max(1.0, v)
    slope = ForwardDiff.value((matern_correlation(d, range, v + h) - matern_correlation(d, range, v - h)) / 2h)
    return matern_correlation(d, range, v) + slope * (ν - v)
end

function matern_correlations(m::DMatern, θ)
    ρ, ν = exp(θ[2]), exp(θ[3])
    return [matern_correlation(d, ρ, ν) for d in m.distances]
end

function precision(m::DMatern, θ)
    n = nlatent(m)
    Qd = exp(θ[1]) .* inv(cholesky(Symmetric(matern_correlations(m, θ))))
    return sparse(repeat(1:n, n), repeat(1:n; inner = n), vec(Qd), n, n)
end

function log_normalizing_constant(m::DMatern, θ, r)
    n = nlatent(m)
    logdetC = logdet(cholesky(Symmetric(matern_correlations(m, θ))))
    return (n - r) * LOG_NORMC_GAUSSIAN + (n - r) / 2 * (θ[1] - logdetC / n)
end

# R-INLA's inla_dmatern_cf: libamath's pow and Rmath's gammafn and bessel_k.
function inla_dmatern_cf(d::Float64, range::Float64, ν::Float64)
    d <= 1e-12 && return 1.0
    x = sqrt(8.0 * ν) / range * d
    return 1.0 / amath_pow(2.0, ν - 1.0) / rmath_gammafn(ν) * amath_pow(x, ν) * rmath_bessel_k(x, ν)
end

# Qfunc_dmatern: τ, ρ and ν by libamath's exp, and τ C⁻¹ with C⁻¹ from GSL's
# Cholesky factor (GMRFLib_gsl_spd_inverse).
function precision(m::DMatern, θ::AbstractVector{Float64}, ::INLACompat)
    n = nlatent(m)
    τ, ρ, ν = amath_exp(θ[1]), amath_exp(θ[2]), amath_exp(θ[3])
    C = gmrflib_gsl_spd_inverse([inla_dmatern_cf(d, ρ, ν) for d in m.distances])
    return sparse(repeat(1:n, n), repeat(1:n; inner = n), vec(τ .* C), n, n)
end

"""
    compat_dmatern_constant(value, m, θ, nrep, rankdef)

extra()'s value after a dmatern term, from `value`: the covariance
`S = C/τ`, `log|Q| = -log|S|/n` from GSL's Cholesky factor, and
`nrep ((n - r) log(1/√(2π)) + (n - r)/2 log|Q|)` fused as compiled.
"""
function compat_dmatern_constant(value, m::DMatern, θ, nrep, rankdef)
    n = nlatent(m)
    v = 1.0 / amath_exp(θ[1])
    ρ, ν = amath_exp(θ[2]), amath_exp(θ[3])
    logdet = -gmrflib_gsl_spd_logdet([v * inla_dmatern_cf(d, ρ, ν) for d in m.distances]) / n
    N = Float64(n) - rankdef
    return fma(Float64(nrep), fma(LOG_NORMC_GAUSSIAN, N, N / 2.0 * logdet), value)
end

compat_add_constant(value, t::LatentTerm{DMatern, Nothing}, θ, symbolic) =
    compat_dmatern_constant(value, t.model, θ, t.nrep, t.rankdef)

# Its priors after the constant: pc.range in R-INLA's arithmetic, with
# λ = -U^{d/2} log α computed by the inla program from (U, α).
compat_joint_prior(::DMatern) = true

function compat_add_joint_prior(value, m::DMatern, hyper::AbstractVector{Hyperparameter}, free::AbstractVector, θ)
    for (j, h) in enumerate(hyper)
        isnan(free[j]) && continue
        value += h.prior isa PCRange ? inla_pc_range(h.prior, free[j]) : logdensity(h.prior, free[j], INLACompat())
    end
    return value
end

function inla_pc_range(p::PCRange, θ::Float64)
    h = p.dim * 0.5
    λ = -amath_pow(ini_digits(p.range0, 15), p.dim / 2.0) * amath_log(ini_digits(p.α, 15))
    t = θ * h
    return fma(-amath_exp(-t), λ, amath_log(λ * h) - t)
end
