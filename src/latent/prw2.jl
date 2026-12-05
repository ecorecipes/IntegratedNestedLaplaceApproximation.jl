# The proper second-order random walk (R-INLA's `prw2`, inlaprog/src/prw2.c)
# and the PC prior of its range. Docs: docs/src/guide/inla.md.

"""
    PCPRW2Range(r0, α, h, λ)

R-INLA's PC prior for the range `r` of [`PRW2`](@ref) (`pc.prw2.range`), on
`θ = log r`, with `P(r < r0) = α`. For step size `h`, the lag-one
correlation is `ρ = exp(-√12 h/r)` and its distance from the base model
`ρ = 1` (an RW2) is

    d(ρ) = √((3 + ρ)(1 - ρ)³/(1 + ρ²)) ∈ [0, √3),

which has an exponential prior with rate `λ`, truncated to `[0, √3]`, so
`P(r < s) = (exp(-λ d(ρ(s))) - exp(-λ√3))/(1 - exp(-λ√3))`. Its density in
`θ` is exact (the derivative in closed form) under [`ExactNumerics`](@ref),
and R-INLA's central difference in `θ` with step `10⁻⁴` under
[`INLACompat`](@ref).

Use [`pc_prw2_range`](@ref) to calibrate `λ` from `(r0, α)`.
"""
struct PCPRW2Range <: HyperPrior
    r0::Float64
    α::Float64
    h::Float64
    λ::Float64
end

const SQRT12 = 3.464101615137755

# inla_prw2_pcprior_cdf_range: P(range < r).
function prw2_range_cdf(r, λ, h)
    ρ = exp(-SQRT12 * h / r)
    d = sqrt(-(3 + ρ) * expm1(log1p(ρ - 1))^3 / (1 + ρ^2))
    v = exp(-λ * sqrt(3.0))
    return (exp(-λ * d) - v) / (1 - v)
end

# The exact density of θ = log r: with log ρ = L = -√12 h e^{-θ},
# dρ/dθ = -ρL and d′(ρ) = -√(1 - ρ)(4 + 5ρ + 2ρ² + ρ³)/((1 + ρ²)^{3/2} √(3 + ρ)).
function logdensity(p::PCPRW2Range, θ)
    L = -SQRT12 * p.h * exp(-θ)
    ρ = exp(L)
    d = sqrt((3 + ρ) * (-expm1(L))^3 / (1 + ρ^2))
    return log(p.λ) - p.λ * d - log(-expm1(-p.λ * sqrt(3.0))) + log(-expm1(L)) / 2 + log(4 + ρ * (5 + ρ * (2 + ρ))) -
           1.5 * log1p(ρ^2) - log(3 + ρ) / 2 + L + log(-L)
end

# inla_prw2_pcprior_cdf_range in its compiled arithmetic: libamath's exp,
# log1p and expm1, and 1 + ρ² fused.
function inla_prw2_range_cdf(r::Float64, λ::Float64, h::Float64)
    ρ = amath_exp((h * -SQRT12) / r)
    e = amath_expm1(amath_log1p(ρ - 1.0))
    d = sqrt(-((ρ + 3.0) * ((e * e) * e)) / fma(ρ, ρ, 1.0))
    v = amath_exp(-λ * 1.7320508075688772)
    return (amath_exp(-λ * d) - v) / (1.0 - v)
end

# priorfunc_prw2_pcprior_range: the central difference of the CDF at
# r e^{±10⁻⁴} (constants folded by the compiler).
function logdensity(p::PCPRW2Range, θ::Float64, ::INLACompat)
    r = amath_exp(θ)
    c0 = inla_prw2_range_cdf(r * 0.9999000049998333, p.λ, p.h)
    c1 = inla_prw2_range_cdf(r * 1.0001000050001667, p.λ, p.h)
    return θ + amath_log(((c1 - c0) / 2.0e-4) / r)
end

"""
    pc_prw2_range(r0, α, h; numerics = ExactNumerics())

The [`PCPRW2Range`](@ref) prior with `P(r < r0) = α` for step size `h`: `λ`
solves `logit P(r < r0) = logit α`, exactly (bisection in `log λ`) or, under
[`INLACompat`](@ref), by R-INLA's bracketing and log-scale secant iterations
(`priorfunc_prw2_pcprior_range_calibrate`), which stop when the logit is
within `10⁻⁵`.
"""
function pc_prw2_range(r0::Real, α::Real, h::Real; numerics::Numerics = ExactNumerics())
    r0 > 0 && 0 < α < 1 && h > 0 || throw(ArgumentError("pc.prw2.range needs r0 > 0, 0 < α < 1 and h > 0"))
    return PCPRW2Range(Float64(r0), Float64(α), Float64(h), prw2_calibrate(prw2_logit_error(r0, α, h, numerics), numerics))
end

# logit P(r < r0) - logit α as a function of λ.
prw2_logit_error(r0, α, h, ::Numerics) = λ -> (c = prw2_range_cdf(r0, λ, h); log(c / (1 - c)) - log(α / (1 - α)))
prw2_logit_error(r0, α, h, ::INLACompat) =
    λ -> (c = inla_prw2_range_cdf(Float64(r0), λ, Float64(h)); amath_log(c / (1.0 - c)) - amath_log(α / (1.0 - α)))

# Exact: bracket the root of the decreasing f in log λ, then bisect to the last bit.
function prw2_calibrate(f, ::ExactNumerics)
    lo, hi = 0.0, 1.0
    while f(exp(hi)) > 0
        lo, hi = hi, hi + 1
    end
    while f(exp(lo)) < 0
        lo, hi = lo - 1, lo
    end
    while true
        mid = (lo + hi) / 2
        (mid == lo || mid == hi) && return exp(mid)
        f(exp(mid)) > 0 ? (lo = mid) : (hi = mid)
    end
end

# R-INLA's search (prw2.c): a bracket from λ = 1 and 2 by factors of 2, then
# secant steps in log λ until |f| < 1e-5.
function prw2_calibrate(f, ::INLACompat)
    lam0, lam1 = 1.0, 2.0
    f0, f1 = f(lam0), f(lam1)
    if f0 * f1 > 0
        increasing = (f1 - f0) / (lam1 - lam0) > 0
        lam1 = lam0
        if f0 > 0
            while f1 > 0
                lam1 *= increasing ? 1 / 2.0 : 2.0
                f1 = f(lam1)
                f1 > 0 && ((f0, lam0) = (f1, lam1))
            end
        else
            while f1 < 0
                lam1 *= increasing ? 2.0 : 1 / 2.0
                f1 = f(lam1)
                f1 < 0 && ((f0, lam0) = (f1, lam1))
            end
        end
    end
    f0 > f1 && ((f0, f1, lam0, lam1) = (f1, f0, lam1, lam0))
    for _ in 1:1000
        lam = amath_exp(fma(amath_log(lam1), f0, -(amath_log(lam0) * f1)) / (f0 - f1))
        fm = f(lam)
        abs(fm) < 1e-5 && return lam
        fm < 0 ? ((f0, lam0) = (fm, lam)) : ((f1, lam1) = (fm, lam))
    end
    error("pc.prw2.range: the calibration of λ did not converge")
end

"""
    PRW2(positions = Float64[]; precision = nothing, range = nothing, prior_range = (;))

R-INLA's proper second-order random walk (`prw2`): a stationary Gaussian
process with marginal precision `τ` and Matérn correlation of smoothness
3/2, `(1 + κ|d|) exp(-κ|d|)` with `κ = √12/r` for the range `r`, observed at
strictly increasing `positions` (by default the term's values). Its
precision is the finite-element discretisation of `(κ² - ∂²)²`, R-INLA's
`inla_prw2_build_Q`: with the mass matrix `C`, its lumped inverse `C̃`, the
stiffness matrix `G` and the advection matrix `M` of the linear elements,
`H = -G + 2κM + κ²C` and

    Q = τ/(4κ³) Hᵀ C̃ H,

a pentadiagonal matrix whose two 2 × 2 corner blocks are then replaced so
that the four end nodes have their exact joint correlation `S`:
`Q_AA = Q_AB Q_BB⁻¹ Q_BA + S⁻¹` within each corner (`A` the end nodes, `B`
the others). It needs at least 5 positions. The normalising constant is
numerical, as in R-INLA (see [`numerical_log_normalizing_constant`](@ref)).

Hyperparameters: `log τ` (`PCPrecision(1, 0.01)`, initial 4) and `log r`
("Log range"/"Range", initial 3) with the [`PCPRW2Range`](@ref) prior.
`prior_range` holds R's `param = c(r0, alpha, h, lambda)` by name:
`r0` (default a quarter of the positions' span), `alpha` (0.5), `h` (the
average spacing) and `lambda` (calibrated from the others if not given).
"""
struct PRW2 <: AbstractLatentModel
    positions::Vector{Float64}
    prior_range::NamedTuple
    precision::Hyperparameter
    range::Hyperparameter
end

function PRW2(positions::AbstractVector = Float64[]; precision = nothing, range = nothing, prior_range::NamedTuple = (;))
    for k in keys(prior_range)
        k in (:r0, :alpha, :h, :lambda) || throw(ArgumentError("unknown prior_range field `$k`"))
    end
    τ = Hyperparameter("Log precision", LogTransform(), PCPrecision(1.0, 0.01), 4.0; user_name = "Precision")
    r = Hyperparameter("Log range", LogTransform(), NoPrior(), 3.0; user_name = "Range")
    m = PRW2(Float64[], prior_range, override(τ, precision), override(r, range))
    return isempty(positions) ? m : bind_values(m, positions)
end

function bind_values(m::PRW2, values; numerics = ExactNumerics())
    s = Float64.(collect(values))
    length(s) >= 5 && all(diff(s) .> 0) || throw(ArgumentError("prw2 needs at least 5 strictly increasing positions"))
    span = s[end] - s[1]
    p = m.prior_range
    r0, α, h = get(p, :r0, span / 4), get(p, :alpha, 0.5), get(p, :h, span / (length(s) - 1))
    prior = haskey(p, :lambda) ? PCPRW2Range(r0, α, h, p.lambda) : pc_prw2_range(r0, α, h; numerics = numerics)
    range = m.range.prior isa PCPRW2Range || m.range.prior isa NoPrior ? override(m.range, prior) : m.range
    return PRW2(s, p, m.precision, range)
end
bound_locations(m::PRW2) = isempty(m.positions) ? nothing : m.positions

nlatent(m::PRW2) = length(m.positions)
hyperparameters(m::PRW2) = [m.precision, m.range]

log_normalizing_constant(m::PRW2, θ, r) =
    numerical_log_normalizing_constant(precision(m, θ), LinearConstraints(nlatent(m)))
block_log_normalizing_constant(t::LatentTerm{<:PRW2}, θ) =
    numerical_log_normalizing_constant(precision(t.model, θ), block_constraints(t); diagonal = t.diagonal)

# Banded matrices as dense ones, with R-INLA's products over the bands
# (inla_bm_mm, sums over k in increasing order from 0.0).
function band_product(A, la, ua, B, lb, ub)
    n = size(A, 1)
    l, u = min(n - 1, la + lb), min(n - 1, ua + ub)
    T = promote_type(eltype(A), eltype(B))
    P = zeros(T, n, n)
    for i in 1:n, j in max(1, i - l):min(n, i + u)
        s = zero(T)
        for k in max(1, i - la):min(n, i + ua)
            -lb <= j - k <= ub && (s += A[i, k] * B[k, j])
        end
        P[i, j] = s
    end
    return P
end

# LAPACK's dpbtf2 (lower, bandwidth kd), with BLAS's dtbsv for L and Lᵀ.
function band_cholesky(A, kd)
    n = size(A, 1)
    L = zeros(eltype(A), n, n)
    for j in 1:n, i in j:min(n, j + kd)
        L[i, j] = A[i, j]
    end
    for j in 1:n
        ajj = sqrt(L[j, j])
        L[j, j] = ajj
        kn = min(kd, n - j)
        r = 1 / ajj
        for i in 1:kn
            L[j + i, j] *= r
        end
        for c in 1:kn, i in c:kn
            L[j + i, j + c] -= L[j + i, j] * L[j + c, j]
        end
    end
    return L
end

function band_solve!(L, kd, x)
    n = length(x)
    for j in 1:n
        if x[j] != 0
            x[j] /= L[j, j]
            t = x[j]
            for i in (j + 1):min(n, j + kd)
                x[i] -= t * L[i, j]
            end
        end
    end
    for j in n:-1:1
        t = x[j]
        for i in min(n, j + kd):-1:(j + 1)
            t -= L[i, j] * x[i]
        end
        x[j] = t / L[j, j]
    end
    return x
end

# inla_bm_partial_inv: the inverse from the Cholesky factor (here full).
function band_inverse(L)
    n = size(L, 1)
    V = zeros(eltype(L), n, n)
    sym(i, j) = i >= j ? V[i, j] : V[j, i]
    for i in n:-1:1
        iL = 1 / L[i, i]
        for j in n:-1:i
            s = zero(eltype(L))
            for k in (i + 1):n
                s += L[k, i] * sym(k, j)
            end
            V[j, i] = (i == j ? iL^2 : zero(iL)) - s * iL
        end
    end
    return V
end

"""
    prw2_structure(positions, range)

The precision of [`PRW2`](@ref) for `τ = 1` as R-INLA's `inla_prw2_build_Q`
computes it, as a dense matrix (its lower triangle is R-INLA's values).
"""
function prw2_structure(s::AbstractVector, range)
    n = length(s)
    h = diff(s)
    T = typeof(range)
    C, G, M = zeros(n, n), zeros(n, n), zeros(n, n)
    for i in 1:n
        C[i, i] = i == 1 ? h[1] / 3 : i == n ? h[n - 1] / 3 : (h[i] + h[i - 1]) / 3
        G[i, i] = i == 1 ? 1 / h[1] : i == n ? 1 / h[n - 1] : 1 / h[i] + 1 / h[i - 1]
        if i < n
            C[i, i + 1] = C[i + 1, i] = h[i] / 6
            G[i, i + 1] = G[i + 1, i] = -1 / h[i]
            M[i, i + 1], M[i + 1, i] = 0.5, -0.5
        end
    end
    M[1, 1], M[n, n] = -0.5, 0.5
    Ctilde = zeros(n, n)
    for i in 1:n
        total = 0.0
        for j in max(1, i - 1):min(n, i + 1)
            total += C[i, j]
        end
        Ctilde[i, i] = 1 / total
    end
    κ = sqrt(12.0) / range                      # not SQRT12, as in prw2.c
    τ = 1 / (4 * (κ * κ * κ))
    a, b, c = -1.0, 2κ, κ^2
    H = zeros(T, n, n)
    for i in 1:n, j in max(1, i - 1):min(n, i + 1)
        H[i, j] = zero(T) + a * G[i, j] + b * M[i, j] + c * C[i, j]
    end
    Q = band_product(band_product(permutedims(H), 1, 1, Ctilde, 0, 0), 1, 1, H, 1, 1) .* τ
    # The end nodes A = (1, 2, n - 1, n): their exact correlation S, and
    # Q_AB Q_BB⁻¹ Q_BA through the interior nodes B = 3, …, n - 2.
    m = n - 4
    X = zeros(T, m, 4)
    X[1, 1], X[1, 2], X[2, 2] = Q[1, 3], Q[2, 3], Q[2, 4]
    X[m - 1, 3], X[m, 3], X[m, 4] = Q[n - 1, n - 3], Q[n - 1, n - 2], Q[n, n - 2]
    Y = copy(X)
    L = band_cholesky(Q[3:(n - 2), 3:(n - 2)], 2)
    for k in 1:4
        band_solve!(L, 2, view(X, :, k))
    end
    ends = (1, 2, n - 1, n)
    S = [i == j ? one(κ) : (x = κ * abs(s[ends[i]] - s[ends[j]]); (1 + x) * exp(-x)) for i in 1:4, j in 1:4]
    Sinv = band_inverse(band_cholesky(S, 3))
    sinv(i, j) = i >= j ? Sinv[i, j] : Sinv[j, i]
    correction = zeros(T, 4, 4)
    for i in 1:4, j in i:4
        total = zero(T)
        for k in 1:m
            total += Y[k, i] * X[k, j]
        end
        correction[i, j] = correction[j, i] = total + sinv(i, j)
    end
    for (a, b) in ((1, 2), (3, 4)), i in a:b, j in a:b
        Q[ends[i], ends[j]] = correction[i, j]
    end
    return Q
end

"""
    inla_prw2_structure(positions, range)

[`prw2_structure`](@ref) in the arithmetic of R-INLA's binary
(`inla_prw2_build_Q`): `H`'s entries and the band products fused in order,
ArmPL's band Cholesky factors and solves (`armpl_dpbtrf_lower`,
`armpl_dpbsolve!`), the end nodes' correlation with libamath's exp,
and `inla_bm_partial_inv`'s sums fused, with `1/L_ii²` fused into its
diagonal.
"""
function inla_prw2_structure(s::AbstractVector{Float64}, range::Float64)
    n = length(s)
    h = diff(s)
    C, G, Mt = zeros(n, n), zeros(n, n), zeros(n, n)
    for i in 1:n
        C[i, i] = i == 1 ? h[1] / 3.0 : i == n ? h[n - 1] / 3.0 : (h[i] + h[i - 1]) / 3.0
        G[i, i] = i == 1 ? 1.0 / h[1] : i == n ? 1.0 / h[n - 1] : 1.0 / h[i] + 1.0 / h[i - 1]
        if i < n
            C[i, i + 1] = C[i + 1, i] = h[i] / 6.0
            G[i, i + 1] = G[i + 1, i] = -1.0 / h[i]
            Mt[i, i + 1], Mt[i + 1, i] = 0.5, -0.5
        end
    end
    Mt[1, 1], Mt[n, n] = -0.5, 0.5
    Ctilde = zeros(n)
    for i in 1:n
        total = 0.0
        for j in max(1, i - 1):min(n, i + 1)
            total += C[i, j]
        end
        Ctilde[i] = 1.0 / total
    end
    κ = sqrt(12.0) / range
    κ² = κ * κ
    τ = 1.0 / ((κ * κ²) * 4.0)
    b = κ + κ
    H = zeros(n, n)
    for i in 1:n, j in max(1, i - 1):min(n, i + 1)
        H[i, j] = fma(C[i, j], κ², fma(Mt[i, j], b, -G[i, j]))
    end
    # Q = τ (Hᵀ C̃) H
    Q = zeros(n, n)
    for i in 1:n, j in max(1, i - 2):min(n, i + 2)
        t = 0.0
        for k in max(1, i - 1, j - 1):min(n, i + 1, j + 1)
            t = fma(H[k, i] * Ctilde[k], H[k, j], t)
        end
        Q[i, j] = t * τ
    end
    m = n - 4
    X = zeros(m, 4)
    X[1, 1], X[1, 2], X[2, 2] = Q[1, 3], Q[2, 3], Q[2, 4]
    X[m - 1, 3], X[m, 3], X[m, 4] = Q[n - 1, n - 3], Q[n - 1, n - 2], Q[n, n - 2]
    Y = copy(X)
    L = armpl_dpbtrf_lower(Q[3:(n - 2), 3:(n - 2)], 2)
    for k in 1:4
        armpl_dpbsolve!(L, 2, view(X, :, k))
    end
    ends = (1, 2, n - 1, n)
    S = [i == j ? 1.0 : (d = abs(s[ends[i]] - s[ends[j]]) * κ; (d + 1.0) * amath_exp(-d)) for i in 1:4, j in 1:4]
    Sinv = inla_bm_partial_inverse(armpl_dpbtrf_lower(S, 3))
    for i in 1:4, j in i:4
        t = 0.0
        for k in 1:m
            t = fma(Y[k, i], X[k, j], t)
        end
        i <= 2 < j && continue
        Q[ends[i], ends[j]] = Q[ends[j], ends[i]] = t + Sinv[j, i]
    end
    return Q
end

# inla_bm_partial_inv on a dense lower factor: the lower triangle of L⁻ᵀL⁻¹.
function inla_bm_partial_inverse(L::Matrix{Float64})
    n = size(L, 1)
    V = zeros(n, n)
    for i in n:-1:1
        iL = 1.0 / L[i, i]
        for j in n:-1:i
            s = 0.0
            for k in (i + 1):n
                s = fma(L[k, i], V[max(k, j), min(k, j)], s)
            end
            V[j, i] = i == j ? fma(iL, iL, -(s * iL)) : 0.0 - s * iL
        end
    end
    return V
end

function precision(m::PRW2, θ)
    n = nlatent(m)
    return prw2_precision(n, exp(θ[1]), prw2_structure(m.positions, exp(θ[2])))
end

# inla_Qfunc_prw2: prec = exp(θ₁) and the range exp(θ₂) by libamath's exp.
precision(m::PRW2, θ::AbstractVector{Float64}, ::INLACompat) =
    prw2_precision(nlatent(m), amath_exp(θ[1]), inla_prw2_structure(m.positions, amath_exp(θ[2])))

function prw2_precision(n, prec, Q)
    rows, cols = Int[], Int[]
    for j in 1:n, i in max(1, j - 2):min(n, j + 2)
        push!(rows, i); push!(cols, j)
    end
    return sparse(rows, cols, [prec * Q[max(i, j), min(i, j)] for (i, j) in zip(rows, cols)], n, n)
end

# extra() for prw2: the log density at zero of the term's GMRFLib problem
# (TAUCS), the ridge raised to √ε, then ten times larger, while the
# precision is not positive definite; its priors follow.
compat_symbolic(t::LatentTerm{<:PRW2}) = compat_term_symbolic(t, precision(t.model, [0.0, 0.0], INLACompat()))

function compat_add_constant(value, t::LatentTerm{<:PRW2}, θ, symbolic::TaucsSymbolic)
    θm, θg = split_theta(t, θ)
    Q = triu(precision(t.model, θm, INLACompat()))
    ridge!(d) = (d .= ifelse.(iszero.(d), GSL_SQRT_DBL_EPSILON, 10.0 .* d))
    logdens = compat_block_log_density(t, Q, symbolic, fill(t.diagonal, size(Q, 1)); ridge! = ridge!)
    return compat_add_block_constant(value, t, θg, logdens)
end

Base.show(io::IO, m::PRW2) = print(io, "PRW2($(nlatent(m)) positions)")
