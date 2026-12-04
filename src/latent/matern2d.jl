# A Matérn field on a regular lattice (R-INLA's `matern2d`, GMRFLib's
# matern.c). Docs: docs/src/guide/spatial.md.

"""
    Matern2D(nrow, ncol; nu = 1, precision = nothing, range = nothing)

R-INLA's `matern2d`: a Gaussian field on the cells of a regular
`nrow × ncol` lattice (unit spacing) approximating a Matérn field with
smoothness `ν = nu ∈ {1, 2, 3}`, marginal precision `τ` and range `r`
(`κ = √(8ν)/r`). Node `k = i + (j - 1) nrow` is the cell in row `i` and
column `j`, as for [`RW2D`](@ref), and the term's values are
`1, …, nrow·ncol`. The precision is the discretised operator
`(κ² - Δ)^(ν+1)`, the `(ν + 1)`th power of the five-point stencil
`a = 4 + κ²` at the centre and `-1` at the axis neighbours, scaled to the
continuous field's marginal variance:

    Q = τ κ^{-2ν}/(4πν) · (a I - W)^{ν+1},

with the interior stencil used everywhere, i.e. zeros outside the lattice
(GMRFLib's `GMRFLib_matern2d`). The normalising constant is numerical, as
in R-INLA (see [`numerical_log_normalizing_constant`](@ref)). Under
[`INLACompat`](@ref) the precision is stored on R-INLA's graph, GMRFLib's
lattice neighbourhood of `ν + 1` cells in each direction, zeros included.

Hyperparameters: `log τ` (`LogGamma(1, 5e-5)`, initial 4) and `log r`
(`"Range_intern"`/`"Range"`, `LogGamma(1, 0.01)`, initial 2).
"""
struct Matern2D <: AbstractLatentModel
    nrow::Int
    ncol::Int
    nu::Int
    pattern::Vector{Tuple{Int, Int}}
    precision::Hyperparameter
    range::Hyperparameter
end

function Matern2D(nrow::Integer, ncol::Integer; nu::Integer = 1, precision = nothing, range = nothing,
                  numerics::Numerics = ExactNumerics())
    nrow >= 1 && ncol >= 1 || throw(ArgumentError("matern2d needs a positive number of rows and columns"))
    nu in 1:3 || throw(ArgumentError("matern2d has ν = 1, 2 or 3, not $nu"))
    pattern = Tuple{Int, Int}[]
    for j in 1:ncol, i in 1:nrow, dj in -(nu + 1):(nu + 1), di in -(nu + 1):(nu + 1)
        (1 <= i + di <= nrow && 1 <= j + dj <= ncol) || continue
        # No entry vanishes at a = 1. R-INLA's graph is GMRFLib's lattice
        # neighbourhood, zeros included.
        numerics isa INLACompat || matern2d_stencil(nu, 1.0, abs(di), abs(dj)) != 0 || continue
        push!(pattern, (i + (j - 1) * nrow, i + di + (j + dj - 1) * nrow))
    end
    range_h = Hyperparameter("Range_intern", LogTransform(), LogGamma(1.0, 0.01), 2.0; user_name = "Range")
    return Matern2D(nrow, ncol, nu, pattern, override(default_log_precision(), precision), override(range_h, range))
end

nlatent(m::Matern2D) = m.nrow * m.ncol
nvalues(m::Matern2D) = nlatent(m)
hyperparameters(m::Matern2D) = [m.precision, m.range]
function bind_values(m::Matern2D, values; numerics = ExactNumerics())
    check_nvalues(m, values)
    numerics isa INLACompat || return m
    return Matern2D(m.nrow, m.ncol; nu = m.nu, precision = m.precision, range = m.range, numerics = numerics)
end

"""
    matern2d_stencil(nu, a, drow, dcol)

GMRFLib's coefficient of `(a I - W)^(ν+1)` between two cells `drow` rows and
`dcol` columns apart (the diagonal for `0, 0`).
"""
function matern2d_stencil(nu, a, drow, dcol)
    dmin, dmax = minmax(drow, dcol)
    a2 = a * a
    if dmax == 0
        return nu == 1 ? 4 + a2 : nu == 2 ? a * (a2 + 12) : (a2 + 6)^2 + 12 * a2
    end
    zero_ = zero(a)
    if nu == 1
        dmin == 0 && return dmax == 1 ? -2a : dmax == 2 ? one(a) : zero_
        return dmin == 1 && dmax == 1 ? 2one(a) : zero_
    elseif nu == 2
        dmin == 0 && return dmax == 1 ? -3 * (a2 + 3) : dmax == 2 ? 3a : dmax == 3 ? -one(a) : zero_
        dmin == 1 && return dmax == 1 ? 6a : dmax == 2 ? -3one(a) : zero_
        return zero_
    end
    dmin == 0 && return dmax == 1 ? -4a * (a2 + 9) : dmax == 2 ? 2 * (3a2 + 8) : dmax == 3 ? -4a : dmax == 4 ? one(a) : zero_
    dmin == 1 && return dmax == 1 ? 12 * (a2 + 2) : dmax == 2 ? -12a : dmax == 3 ? 4one(a) : zero_
    return dmin == 2 && dmax == 2 ? 6one(a) : zero_
end

function precision(m::Matern2D, θ)
    prec, range = exp(θ[1]), exp(θ[2])
    κ = 2 * sqrt(2.0 * m.nu) / range
    a = 4 + κ^2
    std_variance = κ^(-2.0 * m.nu) / (4π * m.nu)
    node(k) = ((k - 1) % m.nrow, (k - 1) ÷ m.nrow)
    vals = map(m.pattern) do (k, l)
        (ik, jk), (il, jl) = node(k), node(l)
        matern2d_stencil(m.nu, a, abs(ik - il), abs(jk - jl)) * prec * std_variance
    end
    N = nlatent(m)
    return sparse(first.(m.pattern), last.(m.pattern), vals, N, N)
end

# GMRFLib_matern2d as R-INLA's binary computes it: τ and r by libamath's exp,
# a = 4 + κ² and the products with a² fused (but for a² shared), the
# variance's κ^(-2ν) by libamath's pow, and each entry (c τ) σ².
function precision(m::Matern2D, θ::AbstractVector{Float64}, ::INLACompat)
    prec, range = amath_exp(θ[1]), amath_exp(θ[2])
    κ = 2.0 * sqrt(2.0 * m.nu) / range
    a = fma(κ, κ, 4.0)
    std_variance = amath_pow(κ, -2.0 * m.nu) / (4.0 * π * m.nu)
    node(k) = ((k - 1) % m.nrow, (k - 1) ÷ m.nrow)
    vals = map(m.pattern) do (k, l)
        (ik, jk), (il, jl) = node(k), node(l)
        compat_matern2d_stencil(m.nu, a, abs(ik - il), abs(jk - jl)) * prec * std_variance
    end
    N = nlatent(m)
    return sparse(first.(m.pattern), last.(m.pattern), vals, N, N)
end

function compat_matern2d_stencil(nu, a, drow, dcol)
    dmin, dmax = minmax(drow, dcol)
    if dmax == 0
        nu == 1 && return fma(a, a, 4.0)
        nu == 2 && return fma(a, a, 12.0) * a
        a2 = a * a
        return fma(a2 + 6.0, a2 + 6.0, a2 * 12.0)
    end
    if nu == 1
        dmin == 0 && return dmax == 1 ? a * -2.0 : dmax == 2 ? 1.0 : 0.0
        return dmin == 1 && dmax == 1 ? 2.0 : 0.0
    elseif nu == 2
        dmin == 0 && return dmax == 1 ? fma(a, a, 3.0) * -3.0 : dmax == 2 ? a * 3.0 : dmax == 3 ? -1.0 : 0.0
        dmin == 1 && return dmax == 1 ? a * 6.0 : dmax == 2 ? -3.0 : 0.0
        return 0.0
    end
    if dmin == 0
        dmax == 1 && return fma(a, a, 9.0) * (a * -4.0)
        dmax == 2 && return 2.0 * fma(a * a, 3.0, 8.0)
        return dmax == 3 ? a * -4.0 : dmax == 4 ? 1.0 : 0.0
    end
    dmin == 1 && return dmax == 1 ? fma(a, a, 2.0) * 12.0 : dmax == 2 ? a * -12.0 : dmax == 3 ? 4.0 : 0.0
    return dmin == 2 && dmax == 2 ? 6.0 : 0.0
end

log_normalizing_constant(m::Matern2D, θ, r) =
    numerical_log_normalizing_constant(precision(m, θ), LinearConstraints(nlatent(m)))

# extra() for matern2d evaluates the priors as it reads τ and r, then the
# log density at zero of the term's GMRFLib problem with the precision at
# log(exp(θ)) (its own copy of the hyperparameters), factorised by TAUCS.
compat_priors_first(::Matern2D) = true
compat_symbolic(t::LatentTerm{Matern2D}) = compat_term_symbolic(t, precision(t.model, [0.0, 0.0], INLACompat()))

function compat_add_constant(value, t::LatentTerm{Matern2D}, θ, symbolic::TaucsSymbolic)
    θm, θg = split_theta(t, θ)
    θc = [amath_log(amath_exp(θm[1])), amath_log(amath_exp(θm[2]))]
    Q = triu(precision(t.model, θc, INLACompat()))
    logdens = compat_block_log_density(t, Q, symbolic, fill(t.diagonal, size(Q, 1)))
    return compat_add_block_constant(value, t, θg, logdens)
end
block_log_normalizing_constant(t::LatentTerm{<:Matern2D}, θ) =
    numerical_log_normalizing_constant(precision(t.model, θ), block_constraints(t); diagonal = t.diagonal)

Base.show(io::IO, m::Matern2D) = print(io, "Matern2D($(m.nrow) × $(m.ncol), ν = $(m.nu))")
