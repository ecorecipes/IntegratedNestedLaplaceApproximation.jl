# The shared Besag model (R-INLA's `besag2`). Docs: docs/src/guide/inla.md.

"""
    Besag2(graph; scale_model = false, precision = nothing, a = nothing, kappa = exp(14), diagonal = 1e-3,
           numerics = ExactNumerics())

R-INLA's `besag2`, a Besag effect shared by two predictors with a scaling
`a > 0`: for `z` a [`Besag`](@ref) effect with precision `τ` on the `n`
nodes of a connected `graph`, the latent vector is `x = (a z, z/a)` of
length `2n`, the second half up to noise of precision `κ` (R-INLA's
default for this model is `exp(14)`, the inla program's, not the `1e8` of
`f()`'s `precision`):

    Q = [τR/a² + κ/a⁴ I + d I   -κ/a² I;  -κ/a² I   κ I],

with `R` the (optionally scaled) Besag structure and `d` a small ridge on
the first half only (R-INLA moves the term's `diagonal`, by default ten
times the usual `1e-4`, there). The term's values `1, …, 2n` index `x`.
`constr = true` (the default) is one sum-to-zero constraint on each half,
and the rank deficiency is that of the Besag part (1), as in R-INLA; its
normalising constant is

    2(n - r) log(1/√(2π)) + (n - r)/2 (log κ + log τ - 2 log a).

Hyperparameters: `log τ` (`LogGamma(1, 5e-5)`, initial 4) and `log a`
(`"Scale parameter a_intern"`, `LogGamma(10, 10)`, initial 0; its user-scale
name keeps R-INLA's spelling, `"Scale paramter a"`).
"""
struct Besag2 <: AbstractLatentModel
    besag::Besag
    kappa::Float64
    diagonal::Float64
    a::Hyperparameter
end

function Besag2(graph; scale_model::Bool = false, precision = nothing, a = nothing, kappa::Real = exp(14),
                diagonal::Real = 1e-3, numerics::Numerics = ExactNumerics())
    besag = Besag(graph; scale_model = scale_model, precision = precision, numerics = numerics)
    count(c -> length(c) >= 2, besag.components) == 1 && length(besag.components) == 1 ||
        throw(ArgumentError("besag2 is only supported on a connected graph"))
    h = Hyperparameter("Scale parameter a_intern", LogTransform(), LogGamma(10.0, 10.0), 0.0;
                       user_name = "Scale paramter a")
    return Besag2(besag, Float64(kappa), Float64(diagonal), override(h, a))
end

nlatent(m::Besag2) = 2 * nlatent(m.besag)
nvalues(m::Besag2) = nlatent(m)
hyperparameters(m::Besag2) = [m.besag.precision, m.a]
default_constr(::Besag2) = true
default_diagonal(::Besag2) = 0.0
intrinsic_rank_deficiency(m::Besag2) = intrinsic_rank_deficiency(m.besag)
function sum_to_zero_constraints(m::Besag2)
    n = nlatent(m.besag)
    return LinearConstraints([ones(1, n) zeros(1, n); zeros(1, n) ones(1, n)], [0.0, 0.0])
end

function bind_values(m::Besag2, values; numerics = ExactNumerics())
    check_nvalues(m, values)
    m.besag.scale_model || return m
    return Besag2(bind_values(m.besag, 1:nlatent(m.besag); numerics = numerics), m.kappa, m.diagonal, m.a)
end

function precision(m::Besag2, θ)
    n, κ = nlatent(m.besag), m.kappa
    a = exp(θ[2])
    a2 = a * a
    I1, J1, V1 = findnz(precision(m.besag, θ[1:1]))       # every node has a diagonal entry (connected graph)
    rows = [I1; 1:n; (n + 1):(2n); (n + 1):(2n)]
    cols = [J1; (n + 1):(2n); 1:n; (n + 1):(2n)]
    # the first half as R-INLA's Qfunc_besag2: diagonal (Q_ii + κ/a²)/a² + d
    first = [i == j ? (v + κ / a2) / a2 + m.diagonal : v / a2 for (i, j, v) in zip(I1, J1, V1)]
    return sparse(rows, cols, [first; fill(-κ / a2, n); fill(-κ / a2, n); fill(κ * one(a2), n)], 2n, 2n)
end

function log_normalizing_constant(m::Besag2, θ, r)
    n = nlatent(m.besag)
    return 2 * (n - r) * LOG_NORMC_GAUSSIAN + (n - r) / 2 * (log(m.kappa) + θ[1] - 2θ[2])
end

# Qfunc_besag2 as above, with τ and a by libamath's exp.
function precision(m::Besag2, θ::AbstractVector{Float64}, numerics::INLACompat)
    n, κ = nlatent(m.besag), m.kappa
    a = amath_exp(θ[2])
    a2 = a * a
    I1, J1, V1 = findnz(precision(m.besag, θ[1:1], numerics))
    rows = [I1; 1:n; (n + 1):(2n); (n + 1):(2n)]
    cols = [J1; (n + 1):(2n); 1:n; (n + 1):(2n)]
    first = [i == j ? (v + κ / a2) / a2 + m.diagonal : v / a2 for (i, j, v) in zip(I1, J1, V1)]
    return sparse(rows, cols, [first; fill(-κ / a2, n); fill(-κ / a2, n); fill(κ, n)], 2n, 2n)
end

# extra() for besag2: 2(n - r) log(1/√(2π)) + (n - r)/2 log κ + (n - r)/2 (log τ - 2 log a),
# fused as R-INLA's binary sums it, with libamath's log.
function compat_add_constant(value, t::LatentTerm{Besag2, Nothing}, θ, symbolic)
    n = Float64(nlatent(t.model.besag)) - t.rankdef
    X = fma(n / 2.0, θ[1] - 2.0 * θ[2], fma(LOG_NORMC_GAUSSIAN, 2.0 * n, n / 2.0 * amath_log(t.model.kappa)))
    return fma(Float64(t.nrep), X, value)
end
