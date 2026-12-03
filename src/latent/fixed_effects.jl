"""
    FixedEffects(names; mean = zeros(p), precision = fill(0.001, p))

Fixed effects `βⱼ ~ N(mⱼ, 1/pⱼ)`, independent. Precision 0 gives a flat
prior, which is R-INLA's default for the intercept (`prec.intercept = 0`).
The other effects default to precision 0.001.
"""
struct FixedEffects
    names::Vector{String}
    mean::Vector{Float64}
    precision::Vector{Float64}
end

function FixedEffects(names::AbstractVector{<:AbstractString};
                      mean::AbstractVector = zeros(length(names)),
                      precision::AbstractVector = [n == "(Intercept)" ? 0.0 : 0.001 for n in names])
    p = length(names)
    length(mean) == p == length(precision) ||
        throw(DimensionMismatch("names, mean and precision must have equal lengths"))
    all(>=(0), precision) || throw(ArgumentError("fixed-effect precisions must be non-negative"))
    return FixedEffects(String.(names), Vector{Float64}(mean), Vector{Float64}(precision))
end

nlatent(f::FixedEffects) = length(f.names)
precision(f::FixedEffects) = spdiagm(0 => f.precision)

"""
    linear_term(f::FixedEffects)

`Q m`, the linear term of the Gaussian prior's canonical form.
"""
linear_term(f::FixedEffects) = f.precision .* f.mean

"""
    log_normalizing_constant(f::FixedEffects)

R-INLA's constant for the fixed effects: `log(1/√(2π)) + ½ log pⱼ - ½ pⱼ mⱼ²`
summed over effects with `pⱼ > 0`. Flat effects add nothing.
"""
function log_normalizing_constant(f::FixedEffects)
    value = 0.0
    for (m, p) in zip(f.mean, f.precision)
        p > 0 && (value += LOG_NORMC_GAUSSIAN + log(p) / 2 - p * m^2 / 2)
    end
    return value
end
