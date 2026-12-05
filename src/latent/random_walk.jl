"""
    RandomWalk

First- or second-order random walk at given positions (R-INLA's `rw1` and
`rw2`); construct with [`RW1`](@ref) or [`RW2`](@ref). The precision is
`Q = τ c R` with structure matrix `R`. For positions `s₁ < … < sₙ` and
spacings `δₖ = sₖ₊₁ - sₖ`:

* order 1: `R = Σₖ δₖ⁻¹ (eₖ₊₁ - eₖ)(eₖ₊₁ - eₖ)ᵀ`;
* order 2 (Lindgren & Rue 2008): `R = Σₖ 2/(δₖ₋₁ + δₖ) · dₖdₖᵀ` with
  `dₖ = eₖ₋₁/δₖ₋₁ - (1/δₖ₋₁ + 1/δₖ) eₖ + eₖ₊₁/δₖ`;
* cyclic: the circulant stencils `(2, -1)` and `(6, -4, 1)` on unit spacing.

`c` is 1, or the `scale.model` constant when `scale_model = true`.
"""
struct RandomWalk <: AbstractLatentModel
    order::Int
    positions::Vector{Float64}
    cyclic::Bool
    scale_model::Bool
    structure::SparseMatrixCSC{Float64, Int}
    scale_constant::Float64
    precision::Hyperparameter
end

"""
    RW1(positions = Float64[]; cyclic = false, scale_model = false, precision = nothing, numerics = ExactNumerics())

First-order random walk at `positions`. Positions must increase strictly; an
empty vector gives an unbound model whose positions come from the data. A
term's values index the positions, as with `f(x, RW1(); values = positions)`.
"""
RW1(positions::AbstractVector = Float64[]; kwargs...) = RandomWalk(1, positions; kwargs...)

"""
    RW2(positions = Float64[]; cyclic = false, scale_model = false, precision = nothing, numerics = ExactNumerics())

Second-order random walk at `positions`. See [`RW1`](@ref) and
[`RandomWalk`](@ref).
"""
RW2(positions::AbstractVector = Float64[]; kwargs...) = RandomWalk(2, positions; kwargs...)

function RandomWalk(order::Integer, positions::AbstractVector; cyclic::Bool = false,
                    scale_model::Bool = false, precision = nothing,
                    numerics::Numerics = ExactNumerics())
    order in (1, 2) || throw(ArgumentError("random-walk order must be 1 or 2"))
    s = Vector{Float64}(positions)
    hyper = override(default_log_precision(), precision)
    isempty(s) && return RandomWalk(order, s, cyclic, scale_model, spzeros(0, 0), 1.0, hyper)
    all(diff(s) .> 0) || throw(ArgumentError("random-walk positions must increase strictly"))
    R = cyclic ? cyclic_rw_structure(order, length(s)) : rw_structure(order, s)
    c = scale_model ? rw_scale_constant(order, s, R, cyclic, numerics) : 1.0
    return RandomWalk(order, s, cyclic, scale_model, R, c, hyper)
end

bind(m::RandomWalk, positions::AbstractVector; numerics::Numerics = ExactNumerics()) =
    RandomWalk(m.order, positions; cyclic = m.cyclic, scale_model = m.scale_model,
               precision = m.precision, numerics = numerics)
bound_locations(m::RandomWalk) = isempty(m.positions) ? nothing : m.positions

nlatent(m::RandomWalk) = length(m.positions)
hyperparameters(m::RandomWalk) = [m.precision]
precision(m::RandomWalk, θ) = (exp(θ[1]) * m.scale_constant) .* m.structure
function precision(m::RandomWalk, θ::AbstractVector{Float64}, ::INLACompat)
    p = amath_exp(θ[1]) * m.scale_constant
    m.cyclic && return p .* m.structure
    return crw_precision(m.structure, CRWSpacings(m.positions), m.order, p)
end

# The spacings of GMRFLib_crw's workspace (rw.c), 0-based as there and zero
# outside their ranges: 1/δₖ, its square, 1/(δₖ + δₖ₊₁) and 1/δₖ + 1/δₖ₊₁
# (1/δ₀ at -1 and 1/δₙ₋₂ at n - 2).
struct CRWSpacings
    idelta::Vector{Float64}
    isdelta::Vector{Float64}
    sidelta::Vector{Float64}
end

function CRWSpacings(s::AbstractVector{Float64})
    δ = diff(s)
    idelta = 1.0 ./ δ
    isdelta = [1.0 / (δ[k] + δ[k + 1]) for k in 1:(length(δ) - 1)]
    sidelta = [idelta[k] + idelta[k + 1] for k in 1:(length(δ) - 1)]
    return CRWSpacings(idelta, isdelta, sidelta)
end

crw_id(w::CRWSpacings, k) = 0 <= k < length(w.idelta) ? w.idelta[k + 1] : 0.0
crw_id2(w::CRWSpacings, k) = (d = crw_id(w, k); d * d)
crw_isd(w::CRWSpacings, k) = 0 <= k < length(w.isdelta) ? w.isdelta[k + 1] : 0.0
function crw_sid(w::CRWSpacings, k)
    0 <= k < length(w.sidelta) && return w.sidelta[k + 1]
    k == length(w.idelta) - 1 && return w.idelta[end]
    k == -1 && return w.idelta[1]
    return 0.0
end

# GMRFLib_crw for nodes i, j (0-based) of a non-cyclic random walk of order 1
# or 2 (layout "simple") with precision p, in its compiled arithmetic.
function crw_entry(w::CRWSpacings, order::Integer, i::Integer, j::Integer, p::Float64)
    lo, hi = minmax(i, j)
    n = length(w.idelta) + 1
    if order == 1
        hi - lo > 1 && return 0.0
        hi != lo && return p * -crw_id(w, lo)
        lo == 0 && return p * crw_id(w, 0)
        lo == n - 1 && return p * crw_id(w, n - 2)
        return p * (crw_id(w, lo - 1) + crw_id(w, lo))
    end
    d = hi - lo
    if d == 0
        t = (crw_id(w, hi - 1) * crw_id(w, hi)) * crw_sid(w, hi - 1)
        t = fma(crw_id2(w, hi - 1), crw_isd(w, hi - 2), t)
        return fma(crw_id2(w, hi), crw_isd(w, hi), t) * (p + p)
    elseif d == 1
        return (crw_id(w, hi - 2) + crw_id(w, hi)) * ((-p + -p) * crw_id2(w, hi - 1))
    elseif d == 2
        return (((p + p) * crw_id(w, hi - 2)) * crw_id(w, hi - 1)) * crw_isd(w, hi - 2)
    end
    return 0.0
end

# The precision on the pattern of `R`, entry by entry as GMRFLib_crw gives it.
function crw_precision(R::SparseMatrixCSC, w::CRWSpacings, order::Integer, p::Float64)
    Q = SparseMatrixCSC{Float64, Int}(R)
    rows, vals = rowvals(Q), nonzeros(Q)
    for j in axes(Q, 2), q in nzrange(Q, j)
        vals[q] = crw_entry(w, order, rows[q] - 1, j - 1, p)
    end
    return Q
end
intrinsic_rank_deficiency(m::RandomWalk) = m.cyclic ? 1 : m.order
default_constr(::RandomWalk) = true
log_normalizing_constant(m::RandomWalk, θ, r) = precision_constant(nlatent(m), r, θ[1])

function null_space(m::RandomWalk)
    n = nlatent(m)
    (m.order == 1 || m.cyclic) && return ones(n, 1)
    return hcat(ones(n), m.positions .- m.positions[1])
end

function rw_structure(order::Integer, s::AbstractVector)
    n = length(s)
    δ = diff(s)
    I, J, V = Int[], Int[], Float64[]
    function add_outer!(idx, coef, w)
        for (a, i) in enumerate(idx), (b, j) in enumerate(idx)
            push!(I, i); push!(J, j); push!(V, w * coef[a] * coef[b])
        end
    end
    if order == 1
        for k in 1:(n - 1)
            add_outer!((k, k + 1), (-1.0, 1.0), 1 / δ[k])
        end
    else
        for k in 2:(n - 1)
            d = (1 / δ[k - 1], -(1 / δ[k - 1] + 1 / δ[k]), 1 / δ[k])
            add_outer!((k - 1, k, k + 1), d, 2 / (δ[k - 1] + δ[k]))
        end
    end
    return sparse(I, J, V, n, n)
end

function cyclic_rw_structure(order::Integer, n::Integer)
    stencil = order == 1 ? (2.0, -1.0) : (6.0, -4.0, 1.0)
    n > 2 * order || throw(ArgumentError("a cyclic rw$order needs more than $(2order) nodes"))
    I, J, V = Int[], Int[], Float64[]
    for i in 1:n, (lag, v) in enumerate(stencil), sgn in (lag == 1 ? (0,) : (-1, 1))
        push!(I, i); push!(J, mod1(i + sgn * (lag - 1), n)); push!(V, v)
    end
    return sparse(I, J, V, n, n)
end

"""
    rw_scale_constant(order, s, R, cyclic, numerics)

R-INLA's `scale.model` constant for a non-cyclic random walk
(`GMRFLib_crw_scale`). The lengths are `ℓ₁ = s₂ - s₁`, `ℓₙ = sₙ - sₙ₋₁` and
`ℓᵢ = (sᵢ₊₁ - sᵢ₋₁)/2` otherwise. The constraints are `ℓᵀx = 0` (and
`cumsum(ℓ)ᵀx = 0` for order 2), `γ = (Σℓ)^order`, and

    c = γ exp(Σᵢ ℓᵢ log Σᵢᵢ / ((sₙ - s₁) n/(n - 1))),

where `Σ` is the constrained covariance of `γR`. Exact numerics compute `Σ`
exactly. R-INLA factorises `γR + √ε I` instead; [`INLACompat`](@ref) takes
that ridge into account exactly to first order
([`perturbed_constrained_variances`](@ref)). This reproduces R-INLA's
constants to about 10⁻⁹ for first-order random walks and to R-INLA's own
rounding noise, about 10⁻⁶, for second-order ones.

A cyclic random walk has unit spacing (`GMRFLib_rw_scale`): `c` is the
geometric mean of the marginal variances of `R` under `1ᵀx = 0` (all equal,
`R` being circulant), and `INLACompat` computes them as R-INLA does, for
`γR + √ε I` with `γ = (n - 1)^order` by GMRFLib's `Q⁻¹`.
"""
function rw_scale_constant(order, s, R, cyclic, numerics::Numerics)
    cyclic && return cyclic_rw_scale_constant(order, R, numerics)
    numerics isa INLACompat && return rinla_crw_scale(order, s, R)
    n = length(s)
    ℓ = [i == 1 ? s[2] - s[1] : i == n ? s[n] - s[n - 1] : (s[i + 1] - s[i - 1]) / 2 for i in 1:n]
    A = order == 1 ? reshape(ℓ, 1, n) : vcat(ℓ', cumsum(ℓ)')
    γ = sum(ℓ)^order
    W = (s[n] - s[1]) * (n / (n - 1))
    Σ = rw_constrained_variances(R, A, order, s, γ, numerics)
    return γ * exp(sum(ℓ .* log.(Σ)) / W)
end

function cyclic_rw_scale_constant(order, R, ::Numerics)
    n = size(R, 1)
    return exp(sum(log, constrained_variances(R, ones(1, n), ones(n, 1))) / n)
end

# GMRFLib_rw_scale (rw.c) for a cyclic random walk: γ = (n - 1)^order, Q⁻¹ of
# the walk's entries times γ plus √ε I under 1ᵀx = 0 by GMRFLib, then
# exp(Σᵢ log Σᵢᵢ / n) γ with libamath's log and exp.
function cyclic_rw_scale_constant(order, R, ::INLACompat)
    n = size(R, 1)
    γ = Float64(order == 1 ? n - 1 : (n - 1)^2)
    Σ = gmrflib_scale_qinv(γ .* R, GMRFLibConstraint(ones(1, n), [0.0]; scale = true))
    s = 0.0
    for i in 1:n
        s += amath_log(Σ[i, i])
    end
    return amath_exp(s / n) * γ
end

# GMRFLib_crw_scale (rw.c) for a non-cyclic random walk at positions s: the
# lengths ℓ, γ = (Σℓ)^order, Q⁻¹ of the γ-scaled walk plus √ε I under ℓᵀx = 0
# (and cumsum(ℓ)ᵀx = 0) by GMRFLib, then γ exp(Σᵢ ℓᵢ log Σᵢᵢ / ((sₙ - s₁) n/(n - 1)))
# with libamath's log and exp, the sum fused.
function rinla_crw_scale(order, s, R)
    n = length(s)
    ℓ = [i == 1 ? (s[2] - s[1]) / 1.0 : i == n ? (s[n] - s[n - 1]) / 1.0 : (s[i + 1] - s[i - 1]) / 2.0 for i in 1:n]
    total = 0.0
    cumulative = zeros(n)
    for i in 1:n
        total += ℓ[i]
        cumulative[i] = total
    end
    γ = order == 1 ? total : total * total
    A = order == 1 ? reshape(ℓ, 1, n) : vcat(ℓ', cumulative')
    Q = crw_precision(R, CRWSpacings(Vector{Float64}(s)), order, γ)
    Σ = gmrflib_scale_qinv(Q, GMRFLibConstraint(A, zeros(order); scale = true))
    t = 0.0
    for i in 1:n
        t = fma(amath_log(Σ[i, i]), ℓ[i], t)
    end
    return γ * amath_exp(t / ((s[n] - s[1]) * (n / (n - 1.0))))
end

# Diagonal of the constrained covariance of γR (of γR + √ε I under INLACompat).
function rw_constrained_variances(R, A, order, s, γ, ::ExactNumerics)
    N = order == 1 ? ones(length(s), 1) : hcat(ones(length(s)), s .- s[1])
    return constrained_variances(R, A, N) ./ γ
end
function rw_constrained_variances(R, A, order, s, γ, ::INLACompat)
    N = order == 1 ? ones(length(s), 1) : hcat(ones(length(s)), s .- s[1])
    return perturbed_constrained_variances(R, A, N; γ = γ, ε = sqrt(eps()))
end
