# Gauss–Hermite rules for the standard normal kernel exp(-x²/2)/√(2π) (nodes
# in increasing order, weights summing to one). Under INLACompat, for the
# numbers of points R-INLA uses, the nodes and weights its build computes,
# stored as numbers (gauss_hermite_tables.jl). Otherwise (other numbers of
# points, and ExactNumerics) the nodes of the Golub–Welsch rule (Golub &
# Welsch 1969, Math. Comp. 23, 221), the eigenvalues of the Jacobi matrix of
# the probabilists' Hermite polynomials (zero diagonal, off-diagonal √k),
# polished by Newton steps, with the Christoffel numbers as weights (Gautschi
# 2004, Orthogonal Polynomials, §1.4 and §3.1.1): 1/Σₖ pₖ(xᵢ)², pₖ the
# orthonormal polynomials, which keep their relative accuracy where they are
# tiny (the squared first components of the eigenvectors, Golub and Welsch's
# weights, do not: LAPACK sets negligible components to zero). They are to
# replace `gmrflib_ghq`, the port of R-INLA's ghq.c, which follows Numerical
# Recipes' `gauher` (INLACompatGPL.jl/notes/PLAN.md, decision 5). Not used yet.

include("gauss_hermite_tables.jl")

"""
    gauss_hermite_rule(n, numerics = ExactNumerics()) -> (x, w)

The `n`-point Gauss–Hermite rule for `E f(Z)`, `Z ~ N(0, 1)`: `Σᵢ wᵢ f(xᵢ)`.
Under [`INLACompat`](@ref), for `n` in `keys(RINLA_GAUSS_HERMITE)` (15, 19,
31, 51 and 101 points: R-INLA's `GMRFLib_INT_GHQ_POINTS`, the leave-one-out
grid, the VB grid, the θ marginals and `control.mix`'s default), the values
R-INLA's macOS arm64 build computes; otherwise
[`golub_welsch_hermite`](@ref)'s.
"""
gauss_hermite_rule(n::Integer, ::Numerics = ExactNumerics()) = cached_golub_welsch_hermite(n)

function gauss_hermite_rule(n::Integer, ::INLACompat)
    haskey(RINLA_GAUSS_HERMITE, n) || return cached_golub_welsch_hermite(n)
    x, w = RINLA_GAUSS_HERMITE[n]
    return (copy(x), copy(w))
end

# The Golub–Welsch rules by number of points, each computed once (an
# eigenvalue problem and Newton steps for every node) and copied out, as
# callers may change them; the summaries take one for every marginal.
const GOLUB_WELSCH_RULES = Dict{Int, Tuple{Vector{Float64}, Vector{Float64}}}()
const GOLUB_WELSCH_RULES_LOCK = ReentrantLock()

function cached_golub_welsch_hermite(n::Integer)
    x, w = @lock GOLUB_WELSCH_RULES_LOCK get!(() -> golub_welsch_hermite(n), GOLUB_WELSCH_RULES, Int(n))
    return (copy(x), copy(w))
end

"""
    golub_welsch_hermite(n) -> (x, w)

The `n`-point Gauss–Hermite rule for the standard normal kernel: the nodes
are the eigenvalues of the Jacobi matrix (Golub–Welsch), each polished by two
Newton steps on `pₙ`, and the weights the Christoffel numbers
`1/Σₖ₌₀ⁿ⁻¹ pₖ(xᵢ)²`, `pₖ = Heₖ/√k!` the orthonormal Hermite polynomials. The
rule is made exactly symmetric (`x[n + 1 - i] = -x[i]`, the middle node of
an odd rule zero, equal weights at `±xᵢ`), and its weights are normalised to
sum to one.
"""
function golub_welsch_hermite(n::Integer)
    n >= 1 || throw(ArgumentError("a rule needs at least one point"))
    n == 1 && return ([0.0], [1.0])
    J = SymTridiagonal(zeros(n), sqrt.(Float64.(1:(n - 1))))
    x = Vector{Float64}(with_serial_blas(() -> eigvals(J)))
    w = similar(x)
    for i in eachindex(x)
        for _ in 1:2
            p, q, _ = orthonormal_hermite(x[i], n)
            x[i] -= p / (sqrt(n) * q)                   # p′ₙ = √n pₙ₋₁
        end
        w[i] = inv_christoffel_sum(x[i], n)
    end
    for i in 1:(n ÷ 2)
        j = n + 1 - i
        xi = (x[j] - x[i]) / 2.0
        x[i], x[j] = -xi, xi
        wi = (w[i] + w[j]) / 2.0
        w[i] = w[j] = wi
    end
    isodd(n) && (x[(n + 1) ÷ 2] = 0.0)
    return (x, w ./ sum(w))
end

# pₙ(x) and pₙ₋₁(x), the orthonormal Hermite polynomials, by the three-term
# recurrence p₍ₖ₊₁₎ = (x pₖ - √k p₍ₖ₋₁₎)/√(k + 1), rescaled to stay finite (the
# ratio is what Newton's step needs), and Σₖ₌₀ⁿ⁻¹ pₖ(x)² on the same scale.
function orthonormal_hermite(x::Float64, n::Integer)
    p0, p1, s = 1.0, x, 1.0
    for k in 1:(n - 1)
        s += p1 * p1
        p0, p1 = p1, (x * p1 - sqrt(k) * p0) / sqrt(k + 1.0)
        if abs(p1) > 1e100
            p0, p1, s = p0 * 1e-100, p1 * 1e-100, s * 1e-200
        end
    end
    return p1, p0, s
end

# 1/Σₖ₌₀ⁿ⁻¹ pₖ(x)², the Christoffel number at x, underflowing to zero below
# the smallest double.
function inv_christoffel_sum(x::Float64, n::Integer)
    p0, p1, s, logscale = 1.0, x, 1.0, 0.0
    for k in 1:(n - 1)
        s += p1 * p1
        p0, p1 = p1, (x * p1 - sqrt(k) * p0) / sqrt(k + 1.0)
        if abs(p1) > 1e100
            p0, p1, s, logscale = p0 * 1e-100, p1 * 1e-100, s * 1e-200, logscale + 200 * log(10.0)
        end
    end
    return exp(-(log(s) + logscale))
end
