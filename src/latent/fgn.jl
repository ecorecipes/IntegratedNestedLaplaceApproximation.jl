# Fractional Gaussian noise approximated by a weighted sum of AR(1) processes
# (R-INLA's `fgn` and `fgn2`; Sørbye, Myrvoll-Nilsen and Rue 2019), and the
# PC prior of its Hurst parameter (Sørbye and Rue 2018).
# Docs: docs/src/guide/inla.md.

# R-INLA's tables, copied verbatim into data/ (see the files' headers).
function read_fgn_table(name)
    path = joinpath(@__DIR__, "..", "..", "data", name)
    include_dependency(path)
    rows = [parse.(Float64, split(line)) for line in eachline(path) if !isempty(strip(line)) && !startswith(line, '#')]
    return permutedims(reduce(hcat, rows))
end

# Rows at H_intern = -8, -7.99, …, 6 (inlaprog/src/fgn-tables-3.h, fgn-tables-4.h).
const FGN_TABLES = Dict(3 => read_fgn_table("fgn-table-3.txt"), 4 => read_fgn_table("fgn-table-4.txt"))
const FGN_TABLE_START, FGN_TABLE_STEP, FGN_TABLE_END = -8.0, 0.01, 6.0
# (H_intern, distance) for the PC prior of H (inlaprog/src/fgn-prior-tables.h).
const FGN_PRIOR_TABLE = read_fgn_table("fgn-prior-table.txt")

"""
    HurstTransform()

R-INLA's `map_H`: the Hurst parameter `H = 1/2 + 1/2 · exp(θ)/(1 + exp(θ)) ∈ (1/2, 1)`,
i.e. `θ = log((2H - 1)/(2(1 - H)))`.
"""
struct HurstTransform <: HyperTransform end
function to_user(::HurstTransform, θ)
    e = exp(θ)
    isinf(e) && return one(θ)                 # the limit, where the quotient would be NaN
    return 0.5 + 0.5 * e / (1 + e)
end
to_internal(::HurstTransform, H) = log((2H - 1) / (2 * (1 - H)))
log_jacobian(::HurstTransform, θ) = θ - log(2) - 2 * log1pexp(θ)

"""
    fgn_coefficients(θ, K)

The lag-one correlations `φ₁ > … > φ_K` and weights `w₁, …, w_K` (summing to
one) of R-INLA's approximation of fractional Gaussian noise with Hurst
parameter `H(θ)` (see [`HurstTransform`](@ref)) by `Σₖ √wₖ` times unit-variance
AR(1) processes, for `K = 3` or 4 components (`inla_fgn_get`, R's
`inla.fgn`). The `2K - 1` fitted parameters `p` are interpolated linearly in
R-INLA's table at `θ` (clamped to `[-7.99, 5.99]`), and then

    φₖ = 1/(1 + Σⱼ≤ₖ exp(-pⱼ)),   wₖ ∝ exp(p_{K+k-1}) (w₁ ∝ 1).
"""
function fgn_coefficients(θ, K::Integer)
    haskey(FGN_TABLES, K) || throw(ArgumentError("the FGN approximation has order 3 or 4, not $K"))
    table = FGN_TABLES[K]
    start, step = FGN_TABLE_START, FGN_TABLE_STEP
    h = min(max(θ, start + step), FGN_TABLE_END - step)
    block = floor(Int, (ForwardDiff.value(h) - start) / step)
    weight = (h - (start + block * step)) / step
    p = [(1 - weight) * table[block + 1, i] + weight * table[block + 2, i] for i in 1:(2K - 1)]
    φ = similar(p, K)
    total = zero(eltype(p))
    for k in 1:K
        total += exp(-p[k])
        φ[k] = 1 / (1 + total)
    end
    a = [one(eltype(p)); [exp(p[K + k - 1]) for k in 2:K]]
    return φ, a ./ sum(a)
end

# inla_fgn_get as R-INLA's binary computes it: the interpolation weight and
# the interpolated parameters fused, libamath's exp and the weights' sum in order.
function fgn_coefficients(θ::Float64, K::Integer, ::INLACompat)
    table = FGN_TABLES[K]
    start, step = FGN_TABLE_START, FGN_TABLE_STEP
    h = c_fmin(c_fmax(θ, start + step), FGN_TABLE_END - step)
    block = unsafe_trunc(Int, (h - start) / step)
    weight = (h - fma(Float64(block), step, start)) / step
    p = [fma(1.0 - weight, table[block + 1, i], weight * table[block + 2, i]) for i in 1:(2K - 1)]
    φ = zeros(K)
    total = 0.0
    for k in 1:K
        total += amath_exp(-p[k])
        φ[k] = 1.0 / (1.0 + total)
    end
    a = [1.0; [amath_exp(p[K + k - 1]) for k in 2:K]]
    psum = 0.0
    for v in a
        psum += v
    end
    return φ, a ./ psum
end

"""
    PCHurst(U = 0.9, α = 0.1)

R-INLA's PC prior for the Hurst parameter `H` of fractional Gaussian noise
(`pcfgnh`, Sørbye and Rue 2018), on `θ = log((2H - 1)/(2(1 - H)))`, with
`P(H > U) = α`. The distance `d(θ)` from the base model `H = 1/2` (white
noise) is R-INLA's tabulated function, interpolated by GMRFLib's natural
cubic spline (and extrapolated linearly), `d` has an exponential prior with
rate `λ = -log(α)/d(θ_U)`, and

    log π(θ) = log λ - λ d(θ) + log |d′(θ)|,

with `d′` the spline's derivative (constant outside the table).
"""
struct PCHurst{S, C} <: HyperPrior
    U::Float64
    α::Float64
    λ::Float64
    distance::S
    compat::C
end

function PCHurst(U::Real = 0.9, α::Real = 0.1)
    0.5 < U < 1 && 0 < α < 1 || throw(ArgumentError("the PC prior for H needs 1/2 < U < 1 and 0 < α < 1"))
    d = GMRFLibSpline(FGN_PRIOR_TABLE[:, 1], FGN_PRIOR_TABLE[:, 2], ExactNumerics())
    λ = -log(α) / d(to_internal(HurstTransform(), U))
    return PCHurst(Float64(U), Float64(α), λ, d, CompatSplines(FGN_PRIOR_TABLE[:, 1], FGN_PRIOR_TABLE[:, 2]))
end

function logdensity(p::PCHurst, θ)
    s = p.distance
    t = clamp(ForwardDiff.value(θ), s.xmin, s.xmax)
    d = s.xmin < θ < s.xmax ? evaluate(s.spline, θ) : s(t) + (θ - t) * (t == s.xmax ? s(t + 1) - s(t) : s(t) - s(t - 1))
    return log(p.λ) - p.λ * d + log(abs(derivative(s.spline, clamp(θ, s.xmin, s.xmax))))
end

# priorfunc_fgn_priorH: λ from U and α as Model.ini gives them (map_H's
# inverse and libamath's log), GMRFLib's spline and its extrapolation.
function logdensity(p::PCHurst, θ::Float64, ::INLACompat)
    s = p.compat()
    U, α = ini_digits(p.U, 15), ini_digits(p.α, 15)
    λ = -amath_log(α) / s(amath_log(fma(U, 2.0, -1.0) / ((1.0 - U) + (1.0 - U))))
    return fma(-λ, s(θ), amath_log(λ)) + amath_log(abs(derivative(s, θ)))
end

"""
    AbstractFGN

R-INLA's approximations of fractional Gaussian noise, [`FGN`](@ref) and
[`FGN2`](@ref): `K` (the `order`, 3 or 4) independent AR(1) processes `yₖ`
on `n` equally spaced positions with lag-one correlations `φₖ` and variances
`wₖ/τ` (see [`fgn_coefficients`](@ref)), whose sum approximates FGN with
marginal precision `τ` and Hurst parameter `H`.
"""
abstract type AbstractFGN <: AbstractLatentModel end

fgn_log_precision() =
    Hyperparameter("Log precision", LogTransform(), PCPrecision(3.0, 0.01), 1.0; user_name = "Precision")
fgn_hurst() = Hyperparameter("H_intern", HurstTransform(), PCHurst(0.9, 0.1), 2.0; user_name = "H")

hyperparameters(m::AbstractFGN) = [m.precision, m.H]
nvalues(::AbstractFGN) = nothing
sum_to_zero_constraints(m::AbstractFGN) = LinearConstraints([ones(1, m.n) zeros(1, nlatent(m) - m.n)], [0.0])

# R-INLA's IDs: the term's locations, then consecutive integers after the largest.
function node_ids(m::AbstractFGN, locations)
    start = floor(Int, maximum(locations)) + 1
    return [collect(locations); start .+ (0:(nlatent(m) - m.n - 1))]
end

# The model's precision on its fixed pattern, entry by entry as R-INLA's
# Qfunc computes it (`entry(i, j)` with 0-based nodes, as in the C code).
function fgn_precision(pattern, N, entry)
    rows, cols = first.(pattern), last.(pattern)
    vals = [entry(i - 1, j - 1) for (i, j) in pattern]
    return sparse(rows, cols, vals, N, N)
end

# The pattern of `blocks` blocks of size `n`, block (a, b) (from 0) being
# `structure(a, b)`: `:tridiagonal`, `:diagonal` or `:none`.
function fgn_pattern(n, blocks, structure)
    pattern = Tuple{Int, Int}[]
    for a in 0:(blocks - 1), b in 0:(blocks - 1), i in 1:n
        c = structure(a, b)
        c === :none && continue
        push!(pattern, (a * n + i, b * n + i))
        if c === :tridiagonal
            i > 1 && push!(pattern, (a * n + i, b * n + i - 1))
            i < n && push!(pattern, (a * n + i, b * n + i + 1))
        end
    end
    return pattern
end

log_normalizing_constant(m::AbstractFGN, θ, r) =
    numerical_log_normalizing_constant(precision(m, θ), LinearConstraints(nlatent(m)))
block_log_normalizing_constant(t::LatentTerm{<:AbstractFGN}, θ) =
    numerical_log_normalizing_constant(precision(t.model, θ), block_constraints(t); diagonal = t.diagonal)

# extra() for fgn and fgn2: the log density at zero of the term's GMRFLib
# problem (TAUCS), the ridge of its first n nodes raised to √ε, then ten times
# larger, while the precision is not positive definite; its priors follow.
compat_symbolic(t::LatentTerm{<:AbstractFGN}) = compat_term_symbolic(t, precision(t.model, [0.0, 0.0], INLACompat()))

function compat_add_constant(value, t::LatentTerm{<:AbstractFGN}, θ, symbolic::TaucsSymbolic)
    θm, θg = split_theta(t, θ)
    Q = triu(precision(t.model, θm, INLACompat()))
    n = t.model.n
    ridge!(d) = (d[1:n] .= ifelse.(iszero.(d[1:n]), GSL_SQRT_DBL_EPSILON, 10.0 .* d[1:n]))
    logdens = compat_block_log_density(t, Q, symbolic, fill(t.diagonal, size(Q, 1)); ridge! = ridge!)
    return compat_add_block_constant(value, t, θg, logdens)
end

"""
    FGN(n = 0; order = 4, kappa = 1e8, precision = nothing, H = nothing)

R-INLA's `fgn` model, `f(idx, model = "fgn", order = 4)`: fractional Gaussian
noise `z` at positions `1, …, n` (the term's values, sorted) with marginal
precision `τ` and Hurst parameter `H ∈ (1/2, 1)`, approximated as in
[`AbstractFGN`](@ref). The latent vector is `(z, y₁, …, y_K)` of length
`(K + 1)n`, with `z | y ~ N(Σₖ yₖ, I/(κτ))` (`κ = kappa`, R's `f()` argument
`precision`):

    Q = κτ [1 -1ᵀ; -1 11ᵀ] ⊗ Iₙ + blockdiag(0, τ/w₁ R(φ₁), …, τ/w_K R(φ_K)),

`R(φ)` the precision of a unit-variance AR(1) process. The data index `z`
(the first `n` nodes); `constr = true` is one sum-to-zero constraint on
`z`. The normalising constant is numerical, as in R-INLA (see
[`numerical_log_normalizing_constant`](@ref)).

Hyperparameters: `log τ` (`PCPrecision(3, 0.01)`, initial 1) and
`θ = log((2H - 1)/(2(1 - H)))` (`"H_intern"`/`"H"`, [`PCHurst`](@ref)`(0.9, 0.1)`,
initial 2).
"""
struct FGN <: AbstractFGN
    n::Int
    order::Int
    kappa::Float64
    precision::Hyperparameter
    H::Hyperparameter
end

function FGN(n::Integer = 0; order::Integer = 4, kappa::Real = 1e8, precision = nothing, H = nothing)
    order in (3, 4) || throw(ArgumentError("fgn has order 3 or 4, not $order"))
    return FGN(n, order, Float64(kappa), override(fgn_log_precision(), precision), override(fgn_hurst(), H))
end

nlatent(m::FGN) = (m.order + 1) * m.n
bind_values(m::FGN, values; numerics = ExactNumerics()) = FGN(length(values), m.order, m.kappa, m.precision, m.H)

# Qfunc_fgn: the coupling κτ on every pair of blocks, the components on the
# diagonal; under INLACompat with libamath's exp and inla_fgn_get's arithmetic.
precision(m::FGN, θ) = fgn_precision(m, exp(θ[1]), fgn_coefficients(θ[2], m.order)...)
precision(m::FGN, θ::AbstractVector{Float64}, numerics::INLACompat) =
    fgn_precision(m, amath_exp(θ[1]), fgn_coefficients(θ[2], m.order, numerics)...)

function fgn_precision(m::FGN, prec, φ, w)
    n, K = m.n, m.order
    n >= 2 || throw(ArgumentError("fgn needs at least two positions"))
    κ = m.kappa * prec
    function entry(i, j)
        (qi, ri), (qj, rj) = divrem(min(i, j), n), divrem(max(i, j), n)
        qi == 0 && return qj == 0 ? κ : -κ
        qi == qj || return κ
        prec_cond = 1 / (1 - φ[qi]^2)
        scale = prec / w[qi]
        ri == rj || return -scale * prec_cond * φ[qi]
        return scale * prec_cond * (ri == 0 || ri == n - 1 ? 1.0 : 1 + φ[qi]^2) + κ
    end
    structure(a, b) = a == b && a > 0 ? :tridiagonal : :diagonal
    return fgn_precision(fgn_pattern(n, K + 1, structure), (K + 1) * n, entry)
end

"""
    FGN2(n = 0; order = 4, precision = nothing, H = nothing)

R-INLA's `fgn2` model: the approximation of [`AbstractFGN`](@ref) with the
latent vector of length `Kn` holding the cumulative sums of the components,
slowest last, `xⱼ = Σₖ≤K₋ⱼ₊₁ yₖ` for `j = 1, …, K` (`φ₁ > … > φ_K`), so that
`x₁` is the FGN (indexed by the data) and `x_K = y₁`:

    Qⱼⱼ = Pₖ + Pₖ₊₁,   Qⱼ,ⱼ₊₁ = -Pₖ   (k = K - j + 1, P_{K+1} = 0),

with `Pₖ = τ/wₖ R(φₖ)`. `constr = true` constrains `x₁`. The normalising
constant is numerical, and the hyperparameters are those of [`FGN`](@ref).
"""
struct FGN2 <: AbstractFGN
    n::Int
    order::Int
    precision::Hyperparameter
    H::Hyperparameter
end

function FGN2(n::Integer = 0; order::Integer = 4, precision = nothing, H = nothing)
    order in (3, 4) || throw(ArgumentError("fgn2 has order 3 or 4, not $order"))
    return FGN2(n, order, override(fgn_log_precision(), precision), override(fgn_hurst(), H))
end

nlatent(m::FGN2) = m.order * m.n
bind_values(m::FGN2, values; numerics = ExactNumerics()) = FGN2(length(values), m.order, m.precision, m.H)

# inla_fgn2_helper: the unit-variance AR(1) precision at (i, j).
fgn2_helper(i, j, n, φ) = (i != j ? -φ : (i == 0 || i == n - 1) ? one(φ) : 1 + φ^2) / (1 - φ^2)

# Qfunc_fgn2: block q (from 0) holds component K - q and, for q > 0, the one
# before it; consecutive blocks are coupled by minus the first block's
# component. Under INLACompat with libamath's exp, inla_fgn_get's arithmetic,
# and the second component's 1 - φ² fused off the diagonal, as compiled.
precision(m::FGN2, θ) = fgn2_precision(m, exp(θ[1]), fgn_coefficients(θ[2], m.order)..., false)
precision(m::FGN2, θ::AbstractVector{Float64}, numerics::INLACompat) =
    fgn2_precision(m, amath_exp(θ[1]), fgn_coefficients(θ[2], m.order, numerics)..., true)

function fgn2_precision(m::FGN2, prec, φ, w, compiled::Bool)
    n, K = m.n, m.order
    n >= 2 || throw(ArgumentError("fgn2 needs at least two positions"))
    function entry(i, j)
        (qi, ri), (qj, rj) = divrem(min(i, j), n), divrem(max(i, j), n)
        k = K - qi                                              # 1-based component
        qval = fgn2_helper(ri, rj, n, φ[k]) / w[k]
        qqval = if qi == 0
            zero(qval)
        elseif compiled && ri != rj
            -φ[k + 1] / fma(-φ[k + 1], φ[k + 1], 1.0) / w[k + 1]
        else
            fgn2_helper(ri, rj, n, φ[k + 1]) / w[k + 1]
        end
        return prec * (qi == qj ? qval + qqval : -qval)
    end
    structure(a, b) = abs(a - b) <= 1 ? :tridiagonal : :none
    return fgn_precision(fgn_pattern(n, K, structure), K * n, entry)
end

function Base.show(io::IO, m::AbstractFGN)
    print(io, "$(nameof(typeof(m)))($(m.n) positions, order $(m.order))")
end
