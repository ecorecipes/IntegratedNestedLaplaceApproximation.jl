"""
    IntegrationDesign

Points at which `π(θ | y)` is explored, and their integration weights.

* [`GridDesign`](@ref), R-INLA's default.
* [`CCDDesign`](@ref).
* [`EmpiricalBayes`](@ref).
* [`UserDesign`](@ref), points and weights given by the user.
"""
abstract type IntegrationDesign end

"""
    GridDesign(; f0 = 1.1)

R-INLA's default integration design (`int.strategy = "auto"` or `"grid"`). For
one or two hyperparameters it uses fixed tables of 11 and 45 points with
tabulated weights. For three or more it uses the [`CCDDesign`](@ref). Points
in table units `x` become `zₖ = f xₖ σₖ^sign(xₖ)` with `f = f0 √m`.
"""
Base.@kwdef struct GridDesign <: IntegrationDesign
    f0::Float64 = 1.1
end

"""
    CCDDesign(; f0 = 1.1)

Central composite design: the mode, `2m` axial points and a (fractional)
factorial on a sphere of radius `f = f0 √m`, with weights that integrate a
Gaussian exactly. The factorials are R-INLA's: full for `m ≤ 4`, and
resolution-V fractions from Walsh indices beyond (Sanchez & Sanchez).

R-INLA's explicit `int.strategy = "ccd"` instead places the points at radius
1 with equal weights, which is a bug; this design is what R-INLA uses by
default for `m ≥ 3`.
"""
Base.@kwdef struct CCDDesign <: IntegrationDesign
    f0::Float64 = 1.1
end

"""
    EmpiricalBayes()

Plug-in inference at the mode `θ*` only (`int.strategy = "eb"`).
"""
struct EmpiricalBayes <: IntegrationDesign end

"""
    UserDesign(points, weights; std = false, expert = false)
    UserDesign(design; std = false, expert = false)

Integration points given by the user, R-INLA's `int.strategy = "user"` with
`int.design` (`design`: one column per hyperparameter, then the weights).
Each row of `points` is a value of θ on the internal scale, weighted by
`π̃(θ | y)` times its weight. With `std = true` (R-INLA's `"user.std"`) the
rows are in standardised units `x`, as the grid's are, with `zₖ = xₖ σₖ^±`
(the skewness corrections) and `θ = θ(z)`. With `expert = true` (R-INLA's
`"user.expert"`) the weights are the points' whole weights, the density
included, as for draws of θ. The weights are non-negative and normalised to
sum to one, as R-INLA does. Configurations far below the mode are
early-stopped (zero mixing weight) for `"user"` only, as in R-INLA.

The hyperparameters' marginals do not use the points (they come from the
mode, the Hessian and the skewness corrections). Under
[`INLACompat`](@ref) the marginal likelihood's integration estimate is
R-INLA's sum over the points' weights; under [`ExactNumerics`](@ref) it is
the quadrature of [`log_marginal_likelihood`](@ref) with the points'
weights, and `NaN` for `expert` designs, whose weights leave the integral
undefined. The CPO values of an `expert` design are mixed as for the other
designs, reweighted to `π(θ | y₋ᵢ)`; R-INLA takes their plain average
instead, a bug.
"""
struct UserDesign <: IntegrationDesign
    points::Matrix{Float64}
    weights::Vector{Float64}
    std::Bool
    expert::Bool
    function UserDesign(points::AbstractMatrix, weights::AbstractVector; std::Bool = false, expert::Bool = false)
        size(points, 1) == length(weights) ||
            throw(DimensionMismatch("a user design needs one weight per point: $(size(points, 1)) points, $(length(weights)) weights"))
        isempty(weights) && throw(ArgumentError("a user design needs at least one point"))
        all(w -> w >= 0, weights) || throw(ArgumentError("the weights of a user design must be non-negative"))
        (std && expert) && throw(ArgumentError("a user design's points are standardised (`std`) or its weights whole (`expert`), not both"))
        total = 0.0
        for w in weights                        # GMRFLib_design_read
            total += w
        end
        total > 0 || throw(ArgumentError("the weights of a user design must not all be zero"))
        return new(Matrix{Float64}(points), Float64[w / total for w in weights], std, expert)
    end
end

UserDesign(design::AbstractMatrix; kwargs...) = UserDesign(design[:, 1:(end - 1)], design[:, end]; kwargs...)

include("grid_tables.jl")

"""
Walsh indices of the factorial generators of R-INLA's CCD designs
(`gmrflib/designP.h`).
"""
const WALSH_INDICES = (1, 2, 4, 8, 15, 16, 32, 51, 64, 85, 106, 128, 150, 171, 219, 237, 247, 256, 279,
    297, 455, 512, 537, 557, 594, 643, 803, 863, 998, 1024, 1051, 1070, 1112, 1169, 1333, 1345, 1620,
    1866, 2048, 2076, 2085, 2185, 2372, 2456, 2618, 2800, 2873, 3127, 3284, 3483, 3557, 3763)

"""
    ccd_points(m)

R-INLA's CCD design for `m` factors as an `N × m` matrix of unit-length rows
(the centre row is zero). The rows are the centre, the axial points
`+e₁, -e₁, …, +eₘ, -eₘ` (for `m = 1`: `-1, +1`), and then the factorial sign
vectors sorted lexicographically with `-1 < +1`. Their order matters for warm
starts.
"""
function ccd_points(m::Integer)
    1 <= m <= length(WALSH_INDICES) || throw(ArgumentError("CCD designs need 1 ≤ m ≤ $(length(WALSH_INDICES))"))
    rows = [zeros(m)]
    if m == 1
        push!(rows, [-1.0], [1.0])
    else
        for i in 1:m, s in (1.0, -1.0)
            e = zeros(m)
            e[i] = s
            push!(rows, e)
        end
        k = ndigits(maximum(WALSH_INDICES[1:m]); base = 2)
        signs = [[isodd(count_ones(r & WALSH_INDICES[j])) ? -1.0 : 1.0 for j in 1:m] for r in 0:(2^k - 1)]
        append!(rows, sort(signs))
    end
    X = permutedims(reduce(hcat, rows))
    norms = sqrt.(sum(abs2, X; dims = 2))
    return X ./ ifelse.(norms .== 0, 1.0, norms)
end

"""
    ccd_log_weights(N, m, f, numerics = ExactNumerics())

Log integration weights of a CCD with `N` points on radius `f`: the centre
gets `w₀ = 1 - (N - 1)w`, and every other point gets
`w = 1/((N - 1)(1 + exp(-f²/2)(f²/m - 1)))`. This makes the design exact for
a Gaussian log-density. Under [`INLACompat`](@ref) they are computed as
`GMRFLib_ai_INLA` does, with libamath's `exp` and `log` and the products fused.
"""
function ccd_log_weights(N::Integer, m::Integer, f::Real, ::Numerics = ExactNumerics())
    w = 1 / ((N - 1) * (1 + exp(-f^2 / 2) * (f^2 / m - 1)))
    w0 = 1 - (N - 1) * w
    return [i == 1 ? (w0 > 0 ? log(w0) : -Inf) : log(w) for i in 1:N]
end

function ccd_log_weights(N::Integer, m::Integer, f::Real, ::INLACompat)
    f2 = Float64(f) * Float64(f)
    w = 1.0 / ((N - 1.0) * fma(amath_exp(-0.5 * f2), f2 / m - 1.0, 1.0))
    w0 = fma(-(N - 1.0), w, 1.0)
    return [i == 1 ? (w0 > 0 ? amath_log(w0) : -Inf) : amath_log(w) for i in 1:N]
end

"""
    design_table(design, m, numerics = ExactNumerics())

`(X, logw, f)`: design points in table units (rows), their log weights, and
the radius factor `f`.
"""
function design_table(d::GridDesign, m::Integer, numerics::Numerics = ExactNumerics())
    f = max(d.f0, 1) * sqrt(m)
    log_weight(w) = numerics isa INLACompat ? amath_log(w) : log(w)
    m == 1 && return (reshape(GRID1_POINTS, :, 1), log_weight.(GRID1_WEIGHTS), f)
    m == 2 && return (GRID2_POINTS, log_weight.(GRID2_WEIGHTS), f)
    return design_table(CCDDesign(d.f0), m, numerics)
end

function design_table(d::CCDDesign, m::Integer, numerics::Numerics = ExactNumerics())
    X = ccd_points(m)
    f = max(d.f0, 1) * sqrt(m)
    return (X, ccd_log_weights(size(X, 1), m, f, numerics), f)
end

design_table(::EmpiricalBayes, m::Integer, ::Numerics = ExactNumerics()) = (zeros(1, m), [0.0], 1.0)

"""
    design_points(design, mode::ThetaMode, numerics = ExactNumerics())

The design's points as `(θ, z, logw)` vectors. In table units `x`, each point
is `zₖ = f xₖ σₖ^sign(xₖ)` with the skewness scales of `mode`, and
`θ = θ(z)`.
"""
function design_points(design::IntegrationDesign, mode::ThetaMode, numerics::Numerics = ExactNumerics())
    m = length(mode)
    m == 0 && return ([Float64[]], [Float64[]], [0.0])
    X, logw, f = design_table(design, m, numerics)
    z = [[f * X[j, k] * skewness_scale(mode, k, X[j, k]) for k in 1:m] for j in axes(X, 1)]
    θ = [theta_from_z(mode, zj) for zj in z]
    return (θ, z, logw)
end

function design_points(d::UserDesign, mode::ThetaMode, numerics::Numerics = ExactNumerics())
    m = length(mode)
    m == 0 && return ([Float64[]], [Float64[]], [0.0])
    size(d.points, 2) == m ||
        throw(DimensionMismatch("the user design has $(size(d.points, 2)) columns of points for $m hyperparameters"))
    logw = numerics isa INLACompat ? amath_log.(d.weights) : log.(d.weights)
    rows = [d.points[j, :] for j in axes(d.points, 1)]
    d.std || return (rows, [z_from_theta(mode, θ) for θ in rows], logw)
    z = [[x[k] * skewness_scale(mode, k, x[k]) for k in 1:m] for x in rows]
    return ([theta_from_z(mode, zj) for zj in z], z, logw)
end

# Whether configurations far below the mode are early-stopped (all designs
# but R-INLA's "user.std" and "user.expert").
early_stops(::IntegrationDesign) = true
early_stops(d::UserDesign) = !(d.std || d.expert)

# The configurations' log masses Lⱼ before normalisation: log π̃(θⱼ | y) +
# log wⱼ, or for a "user.expert" design its weights alone.
log_masses(::IntegrationDesign, configurations) = [c.log_posterior + c.log_weight for c in configurations]
log_masses(d::UserDesign, configurations) =
    d.expert ? [c.log_weight for c in configurations] : [c.log_posterior + c.log_weight for c in configurations]

"""
    INLA_EARLY_STOP

Configurations with `log π̃(θⱼ | y) - log π̃(θ* | y)` below `log(0.001/0.999)`
(≈ -6.907) are kept for the marginal likelihood and the hyperparameter
marginals, but get zero mixing weight, as in R-INLA.
"""
const INLA_EARLY_STOP = log(0.001 / 0.999)

"""
    prune_weights(w, p)

R-INLA's pruning of mixing weights. Points are taken in decreasing order of
weight until their normalised cumulative sum reaches `p` (the point that
crosses `p` is kept); the rest are set to zero and the kept weights are
renormalised. R-INLA uses `p = 0.999` for latent marginals and criteria, and
`p = 0.975` for predictors and linear combinations.
"""
function prune_weights(w::AbstractVector, p::Real)
    total = sum(w)
    kept = zeros(length(w))
    cumulative = 0.0
    for i in sortperm(w; rev = true)
        w[i] > 0 || break
        kept[i] = w[i]
        cumulative += w[i] / total
        cumulative >= p && break
    end
    return kept ./ sum(kept)
end

# GMRFLib_density_prune_weights, in R-INLA's arithmetic: the weights scaled by
# 1/Σw (GMRFLib_dsum), taken from the largest in GSL's heapsort order while
# their sum is below p, and scaled again.
function gmrflib_prune_weights(w::AbstractVector, p::Real)
    normalise!(v) = (v .*= 1.0 / gmrflib_dsum(v); v)
    ww = normalise!(Vector{Float64}(w))
    order = gsl_sort_index(ww)
    total = 0.0
    for i in reverse(order)
        if total < p
            total += ww[i]
        else
            ww[i] = 0.0
        end
    end
    return normalise!(ww)
end

"""
    gsl_sort_index(x)

The ascending order of `x` as GSL's `gsl_sort_index` gives it, by heapsort,
which decides the order of equal values: under [`INLACompat`](@ref) (for
R-INLA's pruning of weights, and its sort of a spline's unsorted knots, which
orders as `gsl_sort2` does), GSL's from INLACompatGPL; without the companion,
`sortperm` (equal values in the order of their indices).
"""
gsl_sort_index(x::AbstractVector) = gsl_sort_index(gpl_backend(), x)
gsl_sort_index(::MITBackend, x::AbstractVector) = sortperm(x)
