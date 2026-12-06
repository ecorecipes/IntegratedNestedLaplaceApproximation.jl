# R-INLA's intslope model: random intercepts and slopes per subject, with a
# Wishart prior, entering the predictor as γ_strata (a + b z).
# Docs: docs/src/guide/inla.md.

"""
    IntSlope(subject, strata, covariate; precision = 1e8, prior = WishartPrior(2), hyper = nothing)

R-INLA's `intslope` model, `f(idx, model = "intslope", args.intslope =
list(subject, strata, covariates))`. Each subject `k` has an intercept and
slope `(aₖ, bₖ)`, iid bivariate normal with a Wishart prior (as
[`IID2D`](@ref)). Row `i` of the definition enters the predictor as

    vᵢ ≈ γ_{sᵢ} (a_{kᵢ} + b_{kᵢ} zᵢ),

for its `subject` `kᵢ`, `strata` `sᵢ` and `covariate` `zᵢ`. The term's
values (`idx`) pick rows `1, …, n`.

* Subjects and strata are coded `1, 2, …` in sorted order of their values
  (R's `as.numeric(as.factor(...))`); missing covariates are 0.
* Nodes are `(v₁, …, vₙ, a₁, …, a_K, b₁, …, b_K)`. The `vᵢ` carry the
  tiny noise `1/precision` (default `1e8`, R's `f()` default; R-INLA's
  documentation says `exp(14)`, the inla program's own default), so that
  `Q = precision·[I, -Γ; -Γᵀ, ΓᵀΓ] + diag(0, Σ⁻¹ ⊗ I_K)`, with `Γ` mapping
  `(a, b)` to `γ(a + bz)`.
* Hyperparameters: as [`IID2D`](@ref) (two log precisions and a correlation,
  initial 4, joint Wishart prior), then the scalings `γ₁, …, γ_S` ("Gamma1",
  …), one per stratum: fixed at 1 by default, with `N(1, 1/36)` priors.
  `hyper` overrides them (see [`override`](@ref)).
* The normalising constant is `N log(1/√(2π)) + (K log|Σ⁻¹| + n log(precision))/2`,
  with `N = n + 2K`.
"""
struct IntSlope <: AbstractLatentModel
    subject::Vector{Int}
    strata::Vector{Int}
    covariate::Vector{Float64}
    nsubject::Int
    precision::Float64
    hyper::Vector{Hyperparameter}
end

function IntSlope(subject::AbstractVector, strata::AbstractVector, covariate::AbstractVector;
                  precision::Real = 1e8, prior::WishartPrior = WishartPrior(2), hyper = nothing)
    n = length(subject)
    (length(strata) == n && length(covariate) == n) ||
        throw(DimensionMismatch("subject, strata and covariate need one value per row"))
    codes(v) = (levels = sort(unique(v)); [searchsortedfirst(levels, x) for x in v])
    s, k = codes(strata), codes(subject)
    maximum(s; init = 0) <= 50 || throw(ArgumentError("intslope allows at most 50 strata"))
    wishart = IIDWishart(2; prior).hyper
    gammas = [Hyperparameter("Gamma$j", IdentityTransform(), GaussianPrior(1.0, 36.0), 1.0; fixed = true,
                             user_name = "Gamma$j") for j in 1:maximum(s; init = 0)]
    defaults = [wishart; gammas]
    specs = hyper === nothing ? fill(nothing, length(defaults)) : hyper
    length(specs) <= length(defaults) || throw(DimensionMismatch("give at most $(length(defaults)) hyperparameter specifications"))
    specs = [specs; fill(nothing, length(defaults) - length(specs))]
    return IntSlope(k, s, Float64[coalesce(z, 0.0) for z in covariate], maximum(k; init = 0), Float64(precision),
                    [override(h, spec) for (h, spec) in zip(defaults, specs)])
end

nlatent(m::IntSlope) = length(m.subject) + 2 * m.nsubject
nvalues(m::IntSlope) = length(m.subject)
hyperparameters(m::IntSlope) = m.hyper

function bind_values(m::IntSlope, values; numerics = ExactNumerics())
    check_nvalues(m, values)
    return m
end

# The bivariate Wishart block Σ⁻¹ of (a, b).
intslope_block(θ) = inv(cholesky(Symmetric(first(wishart_covariance(θ[1:3], 2)))))

precision(m::IntSlope, θ) = intslope_precision(m, θ, intslope_block(θ))

# Under INLACompat the block is iid2d's (Qfunc_iid_wishart) in R-INLA's arithmetic.
function precision(m::IntSlope, θ::AbstractVector{Float64}, ::INLACompat)
    x = [k <= 2 ? amath_exp(θ[k]) : 2.0 / (1.0 + amath_exp(-θ[k])) - 1.0 for k in 1:3]
    return intslope_precision(m, θ, rinla_wishart_precision(2, inla_iid_wishart_adjust!(2, x)))
end

function intslope_precision(m::IntSlope, θ, W)
    n, K, P = length(m.subject), m.nsubject, m.precision
    T = eltype(W)
    γ = [θ[3 + s] for s in m.strata]
    rows, cols, vals = Int[], Int[], T[]
    entry!(i, j, v) = (push!(rows, i); push!(cols, j); push!(vals, v))
    for i in 1:n
        a, b = n + m.subject[i], n + K + m.subject[i]
        entry!(i, i, T(P))
        for (j, v) in ((a, P * -γ[i]), (b, P * -(γ[i] * m.covariate[i])))
            entry!(i, j, v)
            entry!(j, i, v)
        end
    end
    # The subjects' blocks, accumulated over their rows in order (R-INLA's
    # Qfunc_intslope, with the multiply-adds its compiled code fuses).
    aa, bb, ab = zeros(T, K), zeros(T, K), zeros(T, K)
    for i in 1:n
        k, g, z = m.subject[i], γ[i], m.covariate[i]
        aa[k] = fma(g, g, aa[k])
        bb[k] = fma(g * z, g * z, bb[k])
        ab[k] = fma(g * g, z, ab[k])
    end
    for k in 1:K
        a, b = n + k, n + K + k
        entry!(a, a, fma(P, aa[k], W[1, 1]))
        entry!(b, b, fma(P, bb[k], W[2, 2]))
        entry!(a, b, fma(P, ab[k], W[1, 2]))
        entry!(b, a, fma(P, ab[k], W[1, 2]))
    end
    return sparse(rows, cols, vals, n + 2K, n + 2K)
end

function log_normalizing_constant(m::IntSlope, θ, r)
    n, K = length(m.subject), m.nsubject
    W = intslope_block(θ)
    return (n + 2K) * LOG_NORMC_GAUSSIAN + (K * logdet(cholesky(Symmetric(W))) + n * log(m.precision)) / 2
end

# extra() for intslope: iid2d's Wishart prior with the Jacobian of
# θ ↦ (τ, ρ) (if one of them is free), the priors of the free scalings γ,
# then the constant N log(1/√(2π)) + (K log|Σ⁻¹| + n log(precision))/2, as
# compiled. Under control_update's prior, the constant alone (R-INLA with
# the fixes, fix/129-update-prior-keeps-wishart-jacobian, adds the Jacobian
# only with the prior).
compat_joint_prior(::IntSlope) = true
compat_add_joint_prior(value, ::IntSlope, hyper, free, θ) = value

function compat_add_constant(value, t::LatentTerm{IntSlope, Nothing}, θ, symbolic, priors::Bool = true)
    m = t.model
    x, logjac = compat_wishart_user(θ[1:3], 2)
    if priors && !all(h -> h.fixed, m.hyper[1:3])
        p = m.hyper[1].prior
        value += rinla_wishart_logprior(2, x, p.r, p.R) + logjac
    end
    for j in 4:length(m.hyper)
        priors && !m.hyper[j].fixed && (value += logdensity(m.hyper[j].prior, θ[j], INLACompat()))
    end
    n, K = length(m.subject), m.nsubject
    logdet = fma(amath_log(m.precision), Float64(n), gmrflib_gsl_spd_logdet(rinla_wishart_precision(2, x)) * K)
    return fma(Float64(t.nrep), fma(LOG_NORMC_GAUSSIAN, Float64(n + 2K), 0.5 * logdet), value)
end

function Base.show(io::IO, m::IntSlope)
    print(io, "IntSlope($(length(m.subject)) rows, $(m.nsubject) subjects, $(length(m.hyper) - 3) strata)")
end
