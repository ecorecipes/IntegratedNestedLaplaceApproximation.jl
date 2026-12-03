# A line search between linearisation points for ExactNumerics' iterated
# INLA, written from the method inlabru documents (its vignette "method",
# section "Line search"): the step α from the linearisation point u₀ towards
# the INLA run's mode u₁ minimises ‖η̃(u₀ + α(u₁ - u₀)) - η̄(u₁)‖²_V, the
# squared distance, weighted by the inverse posterior variances of the
# predictor, between the non-linear predictor along the step and the
# linearised predictor at u₁. This one minimises that distance itself, by
# Brent's method, where inlabru minimises a quartic model of it. It is
# ExactNumerics' line search (INLACompatGPL.jl/notes/PLAN.md, decision 1), and INLACompat's
# without INLACompatGPL.

"""
    bru_exact_line_search(model, lin, u0, u1, weights, search::LineSearch)

The next linearisation point `u0 + α(u1 - u0)` of an iterated INLA fit:
`α` minimises `F(α) = Σᵢ wᵢ (η̃ᵢ(u0 + α(u1 - u0)) - η̄ᵢ(u1))²`, `η̃` the
non-linear predictor, `η̄` the linearisation `lin`, `w = weights` (the
inverse predictor variances), `F = ∞` where `η̃` is not finite.

1. From `α = 1`, with `search.finite`, `α` shrinks by `search.factor` while
   `F(α)` is not finite (to `2⁻¹⁰` at most).
2. With `search.expand`, `α` grows by `search.factor` while that lowers `F`
   and stays within `search.max_step`; failing that, with `search.contract`,
   it shrinks while that lowers `F`.
3. With `search.optimise`, Brent's method ([`brent_fmin`](@ref)) minimises
   `F` between `α/factor` and `min(α·factor, max_step)`; its minimiser is
   taken if it lowers `F`.

Returns `(state, step, active)`: `active` when the step differs from 1 by more
than `10⁻³`, as the iteration's convergence test requires.
"""
bru_exact_line_search(bm::BruModel, lin::Linearisation, u0::AbstractVector, u1::AbstractVector,
                      weights::AbstractVector, search::LineSearch) =
    exact_line_search(u -> nonlinear_predictor(bm, u), linear_predictor(lin, u1), u0, u1, weights, search)

# The line search of bru_exact_line_search on the non-linear predictor
# `nonlinear(u)` and the linearised prediction `target` at `u1`.
function exact_line_search(nonlinear, target::AbstractVector, u0::AbstractVector, u1::AbstractVector,
                           weights::AbstractVector, search::LineSearch)
    δ = u1 .- u0
    point(α) = u0 .+ α .* δ
    function distance(α)
        η = nonlinear(point(α))
        all(isfinite, η) || return Inf
        s = 0.0
        for i in eachindex(η, target, weights)
            r = η[i] - target[i]
            s += weights[i] * r * r
        end
        return s
    end
    γ = search.factor
    α, Fα = 1.0, distance(1.0)
    if search.finite
        while !isfinite(Fα) && α > 2.0^-10
            α /= γ
            Fα = distance(α)
        end
    end
    if isfinite(Fα)
        moved = false
        if search.expand
            while α * γ <= search.max_step
                F = distance(α * γ)
                F < Fα || break
                α, Fα, moved = α * γ, F, true
            end
        end
        if search.contract && !moved
            while α > 2.0^-10
                F = distance(α / γ)
                F < Fα || break
                α, Fα = α / γ, F
            end
        end
        if search.optimise
            lo, hi = α / γ, min(α * γ, search.max_step)
            if hi > lo
                αopt = brent_fmin(distance, lo, hi; tol = 1.0e-4 * α)
                Fopt = distance(αopt)
                Fopt < Fα && ((α, Fα) = (αopt, Fopt))
            end
        end
    end
    α = min(α, search.max_step)
    return (state = point(α), step = α, active = abs(α - 1) > 1.0e-3)
end
