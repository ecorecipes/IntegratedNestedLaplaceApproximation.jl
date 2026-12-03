# R-INLA's helpers for the AR(p) and FGN models: inla.ar.pacf2phi,
# inla.ar.phi2pacf, inla.ar.phi2acf, inla.ar.pacf2acf and inla.fgn.
# Docs: docs/src/guide/inla.md.

"""
    ar_pacf2phi(pac)

R-INLA's `inla.ar.pacf2phi`: the coefficients `φ` of the stationary AR(p)
process with partial autocorrelations `pac`, by the Durbin–Levinson
recursion ([`pacf_to_ar`](@ref IntegratedNestedLaplaceApproximation.pacf_to_ar)),
in R's arithmetic. See [`ar_phi2pacf`](@ref) for the inverse.
"""
ar_pacf2phi(pac::AbstractVector{<:Real}) = (check_ar_order(pac); pacf_to_ar(float.(pac)))

"""
    ar_phi2pacf(phi)

R-INLA's `inla.ar.phi2pacf`: the partial autocorrelations of the AR(p)
process with coefficients `phi`, by the Durbin–Levinson recursion run
backwards (Monahan, 1984): from `φ⁽ᵖ⁾ = φ`, `ψₖ = φ⁽ᵏ⁾ₖ` and
`φ⁽ᵏ⁻¹⁾ⱼ = (φ⁽ᵏ⁾ⱼ + ψₖ φ⁽ᵏ⁾ₖ₋ⱼ)/(1 - ψₖ²)`, in R's arithmetic.
"""
function ar_phi2pacf(phi::AbstractVector{<:Real})
    check_ar_order(phi)
    ψ = float.(collect(phi))
    for k in (length(ψ) - 1):-1:1
        a = ψ[k + 1]
        previous = ψ[1:k]
        for j in 1:k
            ψ[j] = (previous[j] + a * previous[k + 1 - j]) / (1.0 - a * a)
        end
    end
    return ψ
end

"""
    ar_phi2acf(phi; lag_max = length(phi))

R-INLA's `inla.ar.phi2acf`: the autocorrelations `ρ₀ = 1, ρ₁, …, ρ_lag_max`
of the AR(p) process with coefficients `phi`, from the Yule–Walker
equations for `ρ₁, …, ρₚ` (solved as R's `solve` solves them, by
reference LAPACK's `dgesv`) and the recursion `ρₖ = Σⱼ φⱼ ρₖ₋ⱼ` beyond,
each clamped to `[-1, 1]` as R-INLA clamps them. As R-INLA, the recursion
also recomputes `ρₚ` when `lag_max > p`, and a singular system gives an
empty vector.
"""
function ar_phi2acf(phi::AbstractVector{<:Real}; lag_max::Integer = length(phi))
    check_ar_order(phi)
    φ = float.(collect(phi))
    p = length(φ)
    A = zeros(p, p)
    for i in 1:p
        for j in 1:p
            i == j ? (A[i, j] = -1.0) : (A[i, abs(i - j)] = φ[j] + A[i, abs(i - j)])
        end
    end
    r = lapack_dgesv(A, -φ)
    r === nothing && return Float64[]
    ρ = [1.0; clamp.(r, -1.0, 1.0)]
    if lag_max > p
        append!(ρ, zeros(lag_max - p))
        for i in (p + 1):(lag_max + 1)
            s = 0.0
            for j in 1:p
                s += φ[j] * ρ[i - j]
            end
            ρ[i] = s
        end
        clamp!(ρ, -1.0, 1.0)
    end
    return ρ
end

"""
    ar_pacf2acf(pac; lag_max = length(pac))

R-INLA's `inla.ar.pacf2acf`: [`ar_phi2acf`](@ref) of
[`ar_pacf2phi`](@ref)`(pac)`.
"""
ar_pacf2acf(pac::AbstractVector{<:Real}; lag_max::Integer = length(pac)) = ar_phi2acf(ar_pacf2phi(pac); lag_max)

check_ar_order(x) = isempty(x) && throw(ArgumentError("an AR(p) model needs p > 0 parameters"))

"""
    fgn(H; K = 4, lag_max = nothing, approx = true, numerics = ExactNumerics())

R-INLA's `inla.fgn`: for each Hurst parameter in `H`, the lag-one
correlations `phi1, …, phiK` and weights `weight1, …, weightK` of the
mixture of `K = 3` or 4 AR(1) processes by which R-INLA approximates
fractional Gaussian noise ([`FGN`](@ref); [`fgn_coefficients`](@ref
IntegratedNestedLaplaceApproximation.fgn_coefficients)), as a `DataFrame`
with a column `H`. With `lag_max`, the autocorrelations `acf0, …,
acf<lag_max>` instead: the mixture's `Σₖ wₖ φₖˡ` (`approx = true`), or
fractional Gaussian noise's own `½((l+1)^{2H} - 2l^{2H} + (l-1)^{2H})`.
Under [`INLACompat`](@ref) R-INLA's program computes the coefficients and
R the autocorrelations, in their arithmetic.
"""
function fgn(H; K::Integer = 4, lag_max::Union{Nothing, Integer} = nothing, approx::Bool = true,
             numerics::Numerics = ExactNumerics())
    K in (3, 4) || throw(ArgumentError("the number of components `K` must be 3 or 4, not $K"))
    return with_numerics(() -> fgn_table(H, K, lag_max, approx, numerics), numerics)
end

function fgn_table(H, K::Integer, lag_max, approx::Bool, numerics::Numerics)
    Hs = collect(Float64, H isa Real ? [H] : H)
    all(h -> 0.5 < h < 1, Hs) || throw(ArgumentError("the Hurst parameters must be in (0.5, 1)"))
    coefficients = [fgn_coefficients(fgn_internal(h, numerics), K, numerics) for h in Hs]
    if lag_max === nothing
        columns = Pair{String, Vector{Float64}}["H" => Hs]
        append!(columns, ["phi$k" => [first(c)[k] for c in coefficients] for k in 1:K])
        append!(columns, ["weight$k" => [last(c)[k] for c in coefficients] for k in 1:K])
        return DataFrame(columns)
    end
    lag_max > 0 || throw(ArgumentError("`lag_max` must be positive"))
    pow = numerics isa INLACompat ? inlabru_predictor_ops().pow : (^)         # R's `^` (R_pow)
    acf = map(zip(Hs, coefficients)) do (h, (φ, w))
        a = approx ? fgn_mixture_acf(φ, w, lag_max, pow) : fgn_acf(h, lag_max, pow)
        a[1] = 1.0
        a
    end
    return DataFrame(["H" => Hs; ["acf$l" => [a[l + 1] for a in acf] for l in 0:lag_max]])
end

# θ = log((2H - 1)/(2(1 - H))): R-INLA's map_H backwards, with libamath's log.
fgn_internal(H, ::Numerics) = to_internal(HurstTransform(), H)
fgn_internal(H::Float64, ::INLACompat) = amath_log((2.0 * H - 1.0) / (2.0 * (1.0 - H)))

fgn_coefficients(θ, K::Integer, ::Numerics) = fgn_coefficients(θ, K)

# Σₖ wₖ φₖˡ, l = 0, …, lag_max, summed over k in order as R's vectors are.
function fgn_mixture_acf(φ, w, lag_max::Integer, pow)
    a = zeros(lag_max + 1)
    for k in eachindex(φ), l in 0:lag_max
        a[l + 1] = a[l + 1] + w[k] * pow(φ[k], Float64(l))
    end
    return a
end

# FGN's autocorrelations (R-INLA's inla.acvfFGN).
function fgn_acf(H::Float64, lag_max::Integer, pow)
    h2 = 2 * H
    return [1.0; [0.5 * ((pow(l + 1.0, h2) - 2 * pow(Float64(l), h2)) + pow(l - 1.0, h2)) for l in 1:lag_max]]
end
