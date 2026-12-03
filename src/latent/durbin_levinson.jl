# The AR(p) coefficients from the partial autocorrelations, written from the
# Durbin–Levinson recursion as Barndorff-Nielsen & Schou (1973, J. Multivar.
# Anal. 3, 408) and Monahan (1984, Biometrika 71, 403) state it. It is to
# replace `ar_coefficients` and `inla_pacf2phi` (latent/ar.jl), whose code
# follows R-INLA's `ar_pacf2phi`, "taken from R's arima.c" (INLACompatGPL.jl/notes/INVENTORY.md,
# "R-INLA's GPL-derived files and our ports"). Not used yet.

"""
    pacf_to_ar(ψ; fused = false) -> φ

The coefficients `φ₁, …, φₚ` of the stationary AR(p) process whose partial
autocorrelations are `ψ₁, …, ψₚ` (each in (-1, 1)), by the Durbin–Levinson
recursion: with `φ⁽¹⁾ = (ψ₁)`,

    φ⁽ᵏ⁾ₖ = ψₖ,   φ⁽ᵏ⁾ⱼ = φ⁽ᵏ⁻¹⁾ⱼ - ψₖ φ⁽ᵏ⁻¹⁾ₖ₋ⱼ   (j < k),

and `φ = φ⁽ᵖ⁾`. With `fused`, each update is one fused multiply-add, as
R-INLA's build computes it ([`INLACompat`](@ref)). Works for any number type
(dual numbers included).
"""
function pacf_to_ar(ψ::AbstractVector; fused::Bool = false)
    φ = collect(ψ)
    for k in 2:length(ψ)
        previous = φ[1:(k - 1)]
        for j in 1:(k - 1)
            φ[j] = fused ? fma(-ψ[k], previous[k - j], previous[j]) : previous[j] - ψ[k] * previous[k - j]
        end
    end
    return φ
end
