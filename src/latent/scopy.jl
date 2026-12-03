# A copy of another term scaled by a smooth function of a covariate (R-INLA's
# `scopy`). Docs: docs/src/guide/inla.md.

"""
    SCopy(of; covariate, nbeta = 11, kappa = 1e8, mean = nothing, slope = nothing, spline = nothing,
          basis = nothing)

A smooth copy of the latent term named `of` (R-INLA's `f(..., scopy = "of")`):
node by node, `xᵢ = β(zᵢ) x_of,i + εᵢ`, `ε ~ N(0, I/κ)`, where `zᵢ` is
`covariate[i]` (one value per node of the copied term, including its groups
and replicates) and `β` is a smooth function. With `b` the `nbeta`
hyperparameters (R-INLA's `control.scopy(n = nbeta)`, 2 or 5 to 15):

* `nbeta = 2`: `β(z) = b₁ + b₂ (z - m)/ℓ`, with `m` and `ℓ` the midpoint and
  length of the covariate's range;
* `nbeta ≥ 5`: `β` is the natural cubic spline through the values `W b` at
  `nbeta` equally spaced knots over the covariate's range, where
  `W = [1, (-½, …, ½), vₙ₋₂/√λₙ₋₂, …, v₁/√λ₁]` holds the eigenvectors `vₖ` of
  the scaled second-order random walk on the knots (eigenvalues
  `λ₁ ≥ … ≥ λₙ₋₂ > 0`; R-INLA's `inla.scopy.define`). So `b₁` is the mean
  level, `b₂` the slope, and the others the coefficients of the spline's
  deviation from a line, scaled to unit prior variance.

`β(z)` is linear in `b`, `β = M b`. The joint precision of `(x_of, x)` adds

    [κ diag(β²)  -κ diag(β); -κ diag(β)  κ I],

and the normalising constant is `n (log(1/√(2π)) + ½ log κ)`. R-INLA adds no
constant for scopy (its `extra()` only adds the priors), so its log marginal
likelihood is lower by that amount; the constant is kept here, as for
[`Copy`](@ref), under both numerics ([`INLACompat`](@ref) adds it after the
priors, as R-INLA with fix 037 of the fork `ecorecipes/r-inla` does).

Hyperparameters ("Beta0 for {} (scopy mean)", "Beta1 … (scopy slope)",
"Beta2 … (scopy theta)", …, identity transform): `b₁` (initial 1,
`GaussianPrior(1, 10)`), `b₂` (initial 0, `GaussianPrior(0, 10)`) and the
others (initial 0, `LaplacePrior(0, 10)`). `mean`, `slope` and `spline`
override them (`spline` applies to all of `b₃, …`), see
[`override`](@ref). `basis` replaces `W`: the eigenvectors' signs are those
of the eigensolver, so reproducing R-INLA's hyperparameter values may need
R's `inla.scopy.define(nbeta)\$W`.
"""
struct SCopy <: AbstractCopy
    of::String
    n::Int
    kappa::Float64
    covariate::Vector{Float64}
    knots::Vector{Float64}
    basis::Matrix{Float64}
    weights::Matrix{Float64}          # β(z) = weights * b, one row per node
    hyper::Vector{Hyperparameter}
end

function SCopy(of::Union{AbstractString, Symbol}; covariate::AbstractVector, nbeta::Integer = 11, kappa::Real = 1e8,
               mean = nothing, slope = nothing, spline = nothing, basis = nothing)
    nbeta == 2 || 5 <= nbeta <= 15 || throw(ArgumentError("scopy needs nbeta = 2 or 5 ≤ nbeta ≤ 15"))
    z = Vector{Float64}(covariate)
    length(z) >= 3 || throw(ArgumentError("scopy needs a covariate with at least three values"))
    lo, hi = extrema(z)
    lo < hi || throw(ArgumentError("the scopy covariate must not be constant"))
    knots = [lo + i * (hi - lo) / (nbeta - 1) for i in 0:(nbeta - 1)]
    knots[end] = hi
    W = basis === nothing ? scopy_basis(nbeta) : Matrix{Float64}(basis)
    size(W) == (nbeta, nbeta) || throw(DimensionMismatch("the scopy basis must be $nbeta × $nbeta"))
    M = if nbeta == 2
        [ones(length(z)) (z .- (lo + hi) / 2) ./ (hi - lo)]
    else
        S = reduce(hcat, [[evaluate(NaturalInterpolant(knots, Float64.(1:nbeta .== k)), t) for t in z] for k in 1:nbeta])
        S * W
    end
    name(k) = "Beta$k for {} (scopy $(k == 0 ? "mean" : k == 1 ? "slope" : "theta"))"
    hyper = map(0:(nbeta - 1)) do k
        prior = k == 0 ? GaussianPrior(1.0, 10.0) : k == 1 ? GaussianPrior(0.0, 10.0) : LaplacePrior(0.0, 10.0)
        h = Hyperparameter(name(k), IdentityTransform(), prior, k == 0 ? 1.0 : 0.0)
        override(h, k == 0 ? mean : k == 1 ? slope : spline)
    end
    return SCopy(String(of), 0, Float64(kappa), z, knots, W, M, hyper)
end

"""
    scopy_basis(n)

R-INLA's scopy basis `W` (`inla.scopy.define(n)\$W`): the constant, the
centred linear trend `(-½, …, ½)`, and the eigenvectors of the scaled
second-order random walk on `n` points divided by the square roots of their
eigenvalues, the smallest positive eigenvalue first.
"""
function scopy_basis(n::Integer)
    n == 2 && return [1.0 -0.5; 1.0 0.5]
    R = rw_structure(2, 1.0:n)
    c = exp(sum(log, diag(pinv(Matrix(R)))) / n)              # R's inla.rw2(n, scale.model = TRUE)
    e = eigen(Symmetric(c .* Matrix(R)))                       # ascending: the two null vectors first
    W = zeros(n, n)
    W[:, 1] .= 1
    W[:, 2] .= range(-0.5, 0.5; length = n)
    for j in 3:n
        W[:, j] .= e.vectors[:, j] ./ sqrt(e.values[j])
    end
    return W
end

function bind(m::SCopy, n::Integer)
    length(m.covariate) == n ||
        throw(DimensionMismatch("scopy of `$(m.of)`: the covariate has $(length(m.covariate)) values for $n nodes"))
    return SCopy(m.of, n, m.kappa, m.covariate, m.knots, m.basis, m.weights, m.hyper)
end

nlatent(m::SCopy) = m.n
hyperparameters(m::SCopy) = m.hyper
log_normalizing_constant(m::SCopy, θ, r) = m.n * (LOG_NORMC_GAUSSIAN + log(m.kappa) / 2)

# extra() for scopy with fix 037: its priors, then its constant
# n (log(1/√(2π)) + ½ log κ), fused.
compat_priors_first(::SCopy) = true
compat_add_constant(value, t::LatentTerm{SCopy}, θ, symbolic) =
    fma(Float64(nlatent(t)), fma(0.5, amath_log(t.model.kappa), LOG_NORMC_GAUSSIAN), value)

"""
    scopy_beta(m::SCopy, θ)

The scaling `β(zᵢ)` of every node.
"""
scopy_beta(m::SCopy, θ) = m.weights * θ[1:length(m.hyper)]
scopy_beta(m::SCopy, θ, ::Numerics) = scopy_beta(m, θ)

# β(zᵢ) as R-INLA computes it (Qfunc_scopy_part00): the natural cubic spline
# (GMRFLib's) through the values W b (fused sums) at the knots
# min z + k (max z - min z)/(nbeta - 1) (fused; the last is max z), or for
# nbeta = 2, b₁ + b₂(zᵢ - m)/ℓ.
function scopy_beta(m::SCopy, θ, ::INLACompat)
    b, z = θ[1:length(m.hyper)], m.covariate
    nb = length(b)
    lo, hi = minimum(z), maximum(z)
    step = (hi - lo) / (nb - 1.0)
    knots = [fma(Float64(k), step, lo) for k in 0:(nb - 1)]
    knots[end] = hi
    if nb == 2
        mid, len = (knots[end] + knots[1]) / 2.0, knots[end] - knots[1]
        return [b[1] + b[2] * (zi - mid) / len for zi in z]
    end
    values = zeros(nb)
    for k in 1:nb, j in 1:nb
        values[k] = fma(m.basis[k, j], b[j], values[k])
    end
    spline = GMRFLibSpline(knots, values, INLACompat())
    return [spline(zi) for zi in z]
end

function precision(m::SCopy, θ)
    n, κ = m.n, m.kappa
    β = scopy_beta(m, θ)
    rows = [1:n; 1:n; (n + 1):(2n); (n + 1):(2n)]
    cols = [1:n; (n + 1):(2n); 1:n; (n + 1):(2n)]
    return sparse(rows, cols, [κ .* β .^ 2; -κ .* β; -κ .* β; fill(κ, n)], 2n, 2n)
end
