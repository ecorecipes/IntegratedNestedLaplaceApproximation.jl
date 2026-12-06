"""
    HyperTransform

Map between a hyperparameter's internal value `θ ∈ ℝ`, on which R-INLA
optimises and integrates, and its user-scale value (a precision, a
correlation, ...).
"""
abstract type HyperTransform end

"""
    to_user(t::HyperTransform, θ)

User-scale value of the internal value `θ`.
"""
function to_user end

"""
    to_internal(t::HyperTransform, x)

Internal value of the user-scale value `x`.
"""
function to_internal end

"""
    log_jacobian(t::HyperTransform, θ)

`log |d to_user(t, θ) / dθ|`.
"""
function log_jacobian end

"""
    LogTransform()

User value `exp(θ)`, for precisions and other positive parameters.
"""
struct LogTransform <: HyperTransform end
to_user(::LogTransform, θ) = exp(θ)
to_internal(::LogTransform, x) = log(x)
log_jacobian(::LogTransform, θ) = θ

"""
    CorrelationTransform()

User value `ρ = 2/(1 + exp(-θ)) - 1 ∈ (-1, 1)` (R-INLA's `map_rho`), i.e.
`θ = log((1 + ρ)/(1 - ρ))`, for correlations such as the lag-one
correlation of an AR(1) model.
"""
struct CorrelationTransform <: HyperTransform end
to_user(::CorrelationTransform, θ) = 2 / (1 + exp(-θ)) - 1
to_internal(::CorrelationTransform, ρ) = log((1 + ρ) / (1 - ρ))
log_jacobian(::CorrelationTransform, θ) = log(2) + θ - 2 * log1pexp(θ)

"""
    IdentityTransform()

User value equal to the internal value.
"""
struct IdentityTransform <: HyperTransform end
to_user(::IdentityTransform, θ) = θ
to_internal(::IdentityTransform, x) = x
log_jacobian(::IdentityTransform, θ) = zero(θ)

"""
    LogitTransform()

User value `p = 1/(1 + exp(-θ)) ∈ (0, 1)` (R-INLA's `map_probability`), i.e.
`θ = log(p/(1 - p))`, for probabilities and mixing parameters such as a
zero-inflation probability, a beta-binomial overdispersion or `φ` of `bym2`.
"""
struct LogitTransform <: HyperTransform end
to_user(::LogitTransform, θ) = 1 / (1 + exp(-θ))
to_internal(::LogitTransform, p) = log(p / (1 - p))
log_jacobian(::LogitTransform, θ) = -log1pexp(-θ) - log1pexp(θ)

"""
    ExchangeableTransform(n)

User value `ρ = (exp(θ) - 1)/(exp(θ) + n - 1)`, the common correlation of `n`
exchangeable variables, `ρ ∈ (-1/(n - 1), 1)`, i.e.
`θ = log((1 + (n - 1)ρ)/(1 - ρ))` (R-INLA's `map_group_rho`).
"""
struct ExchangeableTransform <: HyperTransform
    n::Int
end
function to_user(t::ExchangeableTransform, θ)
    e = exp(θ)
    isinf(e) && return one(θ)                 # the limit, where the quotient would be NaN
    return (e - 1) / (e + t.n - 1)
end
to_internal(t::ExchangeableTransform, ρ) = log((1 + (t.n - 1) * ρ) / (1 - ρ))
log_jacobian(t::ExchangeableTransform, θ) = θ + log(t.n) - 2 * log(exp(θ) + t.n - 1)

"""
    RangeTransform(low, high)

R-INLA's `map_beta` for the scaling `β` of a `copy` term: the identity if
`low == high` (R-INLA's default `range = c(0, 0)`), `low + (high - low)/(1 + exp(-θ))`
for a finite range, and `low + exp(θ)` for `high = Inf`.
"""
struct RangeTransform <: HyperTransform
    low::Float64
    high::Float64
    function RangeTransform(low::Real, high::Real)
        low == high || low < high || throw(ArgumentError("the range must have low < high"))
        isinf(low) && low != high && throw(ArgumentError("a range with low = -Inf is not supported"))
        return new(low, high)
    end
end
function to_user(t::RangeTransform, θ)
    t.low == t.high && return θ
    isinf(t.high) && return t.low + exp(θ)
    e = exp(θ)
    isinf(e) && return t.high + zero(θ)       # the limit, where the quotient would be NaN
    return t.low + (t.high - t.low) * e / (1 + e)
end
function to_internal(t::RangeTransform, β)
    t.low == t.high && return β
    isinf(t.high) && return log(β - t.low)
    p = (β - t.low) / (t.high - t.low)
    return log(p / (1 - p))
end
function log_jacobian(t::RangeTransform, θ)
    t.low == t.high && return zero(θ)
    isinf(t.high) && return θ
    return log(t.high - t.low) + θ - 2 * log1pexp(θ)
end

"""
    PACFTransform()

The partial autocorrelations of [`AR`](@ref): the values of
[`CorrelationTransform`](@ref), whose user-scale summaries R-INLA computes
with `ar_map_pacf`'s arithmetic, `2eᶿ/(1 + eᶿ) - 1`.
"""
struct PACFTransform <: HyperTransform end
to_user(::PACFTransform, θ) = to_user(CorrelationTransform(), θ)
to_internal(::PACFTransform, ψ) = to_internal(CorrelationTransform(), ψ)
log_jacobian(::PACFTransform, θ) = log_jacobian(CorrelationTransform(), θ)

"""
    ScaledCorrelationTransform(range)

User value `range·(2/(1 + exp(-θ)) - 1) ∈ (-range, range)`, R-INLA's
`map_phi` with a range, for the skewness of skew-normal observations and
links: the values of `RangeTransform(-range, range)`, whose user-scale
summaries R-INLA computes with `map_phi`'s arithmetic instead of
`map_beta`'s.
"""
struct ScaledCorrelationTransform <: HyperTransform
    range::Float64
end
range_transform(t::ScaledCorrelationTransform) = RangeTransform(-t.range, t.range)
to_user(t::ScaledCorrelationTransform, θ) = to_user(range_transform(t), θ)
to_internal(t::ScaledCorrelationTransform, x) = to_internal(range_transform(t), x)
log_jacobian(t::ScaledCorrelationTransform, θ) = log_jacobian(range_transform(t), θ)

"""
    ShiftedLogTransform(lower)

User value `lower + exp(θ)`, e.g. the degrees of freedom `ν = 2 + exp(θ)` of
a Student-t likelihood.
"""
struct ShiftedLogTransform <: HyperTransform
    lower::Float64
end
to_user(t::ShiftedLogTransform, θ) = t.lower + exp(θ)
to_internal(t::ShiftedLogTransform, x) = log(x - t.lower)
log_jacobian(::ShiftedLogTransform, θ) = θ

"""
    ScaledLogTransform(scale)

User value `exp(scale·θ)`, e.g. the Weibull shape `α = exp(0.1θ)`.
"""
struct ScaledLogTransform <: HyperTransform
    scale::Float64
end
to_user(t::ScaledLogTransform, θ) = exp(t.scale * θ)
to_internal(t::ScaledLogTransform, x) = log(x) / t.scale
log_jacobian(t::ScaledLogTransform, θ) = log(t.scale) + t.scale * θ
