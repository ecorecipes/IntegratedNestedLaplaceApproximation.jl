"""
    Seasonal(n = 0; period, scale_model = false, precision = nothing, numerics = ExactNumerics())

The intrinsic seasonal model (R-INLA's `seasonal`) with season length
`period = s`: every sum of `s` consecutive effects is
`x_t + … + x_{t+s-1} ~ N(0, 1/τ)`, so

    Q = τ c Σₜ aₜaₜᵀ,   aₜ = e_t + … + e_{t+s-1},   t = 1, …, n - s + 1.

The null space (periodic sequences summing to zero over a period) has
dimension `s - 1`, the rank deficiency. There is no default constraint.
`scale_model = true` scales by the constant of R-INLA's
`GMRFLib_seasonal_scale`, computed on the first `⌊n/s⌋ s` nodes. Use `n = 0`
for a model sized by the data.

Hyperparameter: `log τ` (`LogGamma(1, 5e-5)`, initial 4).
"""
struct Seasonal <: AbstractLatentModel
    n::Int
    period::Int
    scale_model::Bool
    structure::SparseMatrixCSC{Float64, Int}
    scale_constant::Float64
    precision::Hyperparameter
end

function Seasonal(n::Integer = 0; period::Integer, scale_model::Bool = false, precision = nothing,
                  numerics::Numerics = ExactNumerics())
    period >= 1 || throw(ArgumentError("the season length must be positive"))
    hyper = override(default_log_precision(), precision)
    n == 0 && return Seasonal(0, period, scale_model, spzeros(0, 0), 1.0, hyper)
    n >= period || throw(ArgumentError("a seasonal model needs at least `period` nodes"))
    R = seasonal_structure(n, period)
    c = scale_model ? seasonal_scale_constant(period, n, numerics) : 1.0
    return Seasonal(n, period, scale_model, R, c, hyper)
end

function seasonal_structure(n, s)
    I, J = Int[], Int[]
    for t in 1:(n - s + 1), i in t:(t + s - 1), j in t:(t + s - 1)
        push!(I, i)
        push!(J, j)
    end
    return sparse(I, J, ones(length(I)), n, n)
end

# Basis of the null space: periodic, summing to zero over a period.
function seasonal_null_space(n, s)
    N = zeros(n, s - 1)
    for t in 1:n, j in 1:(s - 1)
        k = mod1(t, s)
        N[t, j] = k == j ? 1.0 : k == s ? -1.0 : 0.0
    end
    return N
end

function seasonal_scale_constant(s, n, numerics::Numerics)
    s == 1 && return 1.0
    m = (n ÷ s) * s
    R = seasonal_structure(m, s)
    N = seasonal_null_space(m, s)
    return scaling_constant(constrained_variances(R, Matrix(N'), N), ones(m), m)
end

# GMRFLib_seasonal_scale (seasonal.c), on the first ⌊n/s⌋ s nodes: Q⁻¹ of the
# structure plus √ε ε^¼ I (times ten while it is not positive definite), by
# GMRFLib under the s - 1 constraints Σₖ (x_{ks+j} - x_{ks+s}) = 0, then
# exp(Σᵢ log Σᵢᵢ / n) with libamath's log and exp. The ridge's directions
# that the constraints remove cancel in Σ only up to rounding, which the
# constant keeps.
function seasonal_scale_constant(s, n, ::INLACompat)
    s == 1 && return 1.0
    m = (n ÷ s) * s
    A = zeros(s - 1, m)
    for k in 0:s:(m - 1), j in 1:(s - 1)
        A[j, k + j] = 1.0
        A[j, k + s] = -1.0
    end
    Σ = gmrflib_scale_qinv(seasonal_structure(m, s), GMRFLibConstraint(A, zeros(s - 1); scale = true);
                           ridge = GSL_SQRT_DBL_EPSILON * GSL_ROOT4_DBL_EPSILON)
    t = 0.0
    for i in 1:m
        t += amath_log(Σ[i, i])
    end
    return amath_exp(t / m)
end

bind(m::Seasonal, n::Integer; numerics::Numerics = ExactNumerics()) =
    Seasonal(n; period = m.period, scale_model = m.scale_model, precision = m.precision, numerics = numerics)
bind_values(m::Seasonal, values; numerics = ExactNumerics()) = bind(m, length(values); numerics = numerics)

nlatent(m::Seasonal) = m.n
hyperparameters(m::Seasonal) = [m.precision]
precision(m::Seasonal, θ) = (exp(θ[1]) * m.scale_constant) .* m.structure
# GMRFLib_seasonal: each entry times exp(θ) (libamath) times the scale.
precision(m::Seasonal, θ::AbstractVector{Float64}, ::INLACompat) = (amath_exp(θ[1]) * m.scale_constant) .* m.structure
intrinsic_rank_deficiency(m::Seasonal) = m.period - 1
log_normalizing_constant(m::Seasonal, θ, r) = precision_constant(nlatent(m), r, θ[1])
null_space(m::Seasonal) = seasonal_null_space(m.n, m.period)
