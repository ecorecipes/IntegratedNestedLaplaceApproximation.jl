# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Matérn precision matrices and samples on meshes, and covariances of
# Gaussian Markov random fields: fmesher's fm_matern_precision,
# fm_matern_sample and fm_covariance (R/matern.R), fmesher 0.8.0.9005
# (MPL-2.0). Its fm_sample is qsample's distribution (R-INLA's
# inla.qsample). Docs: docs/src/guide/inlabru_coverage.md.

"""
    matern_precision(mesh, alpha = 2; range, sigma = 1, numerics = ExactNumerics())

The precision matrix of the basis weights of a Whittle-Matérn field on a
mesh (fmesher's `fm_matern_precision`): the SPDE `(κ² - Δ)^(α/2) x = W` of
integer order `alpha` on the mesh's function space, with smoothness
`ν = α - d/2 > 0` (`d` the mesh's dimension), `κ = √(8ν)/range` and
marginal standard deviation `sigma` (nominal, as boundary effects change
it):

    Q = (κ^{2α} C + Σₖ binomial(α, k) κ^{2(α-k)} Gₖ) Γ(ν) / (Γ(α) (4π)^{d/2} κ^{2ν} σ²)

with `C` the mass matrix `cc` and `Gₖ` the stiffness matrices of
[`fem_matrices`](@ref)`(mesh, alpha)`, each made symmetric. Under
[`INLACompat`](@ref) it is fmesher's in R's arithmetic: R's `^` (products
for squares, and for cubes and fourth powers of small numbers, else the C
library's `pow`) and Rmath's `gammafn` (from INLACompatGPL).
"""
function matern_precision(mesh::AbstractMesh, alpha::Integer = 2; range::Real, sigma::Real = 1,
                          numerics::Numerics = ExactNumerics())
    d = manifold_dim(mesh)
    nu = alpha - d / 2
    nu > 0 || throw(ArgumentError("alpha = $alpha on a $d-dimensional mesh gives a smoothness ν = $nu; it must be positive"))
    kappa = sqrt(8 * nu) / range
    pow(x, y) = r_power(numerics, Float64(x), Float64(y))
    scaling = matern_gamma(numerics, nu) / matern_gamma(numerics, Float64(alpha)) / pow(4 * π, d / 2) /
              pow(kappa, 2 * nu)
    fem = fem_matrices(mesh, Int(alpha); numerics)
    symmetric(M) = (M + sparse(M')) / 2
    C = fem.cc
    s2 = Float64(sigma) * sigma
    if alpha == 2
        Q = C * pow(kappa, 4) + (2 * pow(kappa, 2)) * symmetric(fem.g1) + symmetric(fem.g2)
    elseif alpha == 1
        Q = C * pow(kappa, 2) + symmetric(fem.g1)
    else
        Q = C * pow(kappa, 2 * alpha)
        for k in 1:alpha
            Q = Q + (binomial(alpha, k) * pow(kappa, 2 * (alpha - k))) * symmetric(getproperty(fem, Symbol(:g, k)))
        end
    end
    return sparse(Q / s2 * scaling)
end

# R's `^` (R 4.6's R_pow) under INLACompat: x·x for a square, products for
# cubes and fourth powers of |x| ≤ 11, else the C library's pow; Julia's `^`
# otherwise.
r_power(::Numerics, x::Float64, y::Float64) = x^y
function r_power(::INLACompat, x::Float64, y::Float64)
    y == 2 && return x * x
    (x == 1 || y == 0) && return 1.0
    if -11 <= x <= 11
        y == 4 && return x * x * x * x
        y == 3 && return x * x * x
    end
    return libm_pow(x, y)
end

# R's gammafn (Rmath's, from INLACompatGPL) under INLACompat.
matern_gamma(::Numerics, x::Float64) = gamma(x)
matern_gamma(::INLACompat, x::Float64) = rmath_gammafn(x)

"""
    matern_sample([rng,] mesh, n = 1; alpha = 2, range, sigma = 1, points = nothing, numerics = ExactNumerics())

`n` samples of a Whittle-Matérn field on a mesh (fmesher's
`fm_matern_sample`): the basis weights, one sample a column, drawn from the
precision of [`matern_precision`](@ref) (as [`qsample`](@ref) does), or with
`points`, the fields at those points (`basis(mesh, points) * weights`).
"""
function matern_sample(rng::AbstractRNG, mesh::AbstractMesh, n::Integer = 1; alpha::Integer = 2, range::Real,
                       sigma::Real = 1, points = nothing, numerics::Numerics = ExactNumerics())
    Q = matern_precision(mesh, alpha; range, sigma, numerics)
    x = qsample(n, Q; rng)
    return points === nothing ? x : basis(mesh, points; numerics) * x
end

matern_sample(mesh::AbstractMesh, n::Integer = 1; kwargs...) = matern_sample(Random.default_rng(), mesh, n; kwargs...)

"""
    qcovariance(Q, A1 = nothing, A2 = A1; partial = false)

Covariances of a Gaussian Markov random field `x` with precision `Q`
(fmesher's `fm_covariance`): of `A1 x` and `A2 x`, `A1 Q⁻¹ A2ᵀ` (a dense
matrix), or without `A1` the whole `Q⁻¹`; with `partial = true`, the entries
of `Q⁻¹` on the pattern of `Q` (as [`qinv`](@ref) gives them, from a
selected inverse of the Cholesky factor).
"""
function qcovariance(Q::AbstractMatrix, A1 = nothing, A2 = A1; partial::Bool = false)
    if partial
        A1 === nothing || @warn "partial = true ignores A1 and A2, as fmesher does."
        return qinv(Q)
    end
    F = cholesky(Symmetric(sparse(Q)))
    A1 === nothing && return Matrix(F \ Matrix{Float64}(I, size(Q)...))
    return Matrix(A1) * (F \ Matrix(A2'))
end
