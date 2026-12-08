# R-INLA's starting point for its first Newton iteration
# (control.inla$compute.initial.values = TRUE): `inla_compute_initial_value`
# and the scaled gradient steps that follow it in inla.c. Docs:
# docs/src/guide/numerics.md.

"""
    pseudo_observation(f, offset)

R-INLA's pseudo-observation `η̃ = argmax_η f(η) - ½ τ (η + offset)²` of one
observation with log-likelihood `f` (a function of the predictor without its
offset). Newton steps damped by `min(1, ¼(k + 1))` at iteration `k`, with
R-INLA's 3-point finite differences and the curvature `min(0, f″) - τ`; the
penalty `τ` falls geometrically from 10⁶ to 4 over the first 25 iterations.
Iteration stops once `k > 25` and the step is below 10⁻⁴; without
convergence in 100 iterations the result is `-offset`.
"""
function pseudo_observation(f, offset::Real)
    centre = -Float64(offset)
    x = centre
    log_low, log_high = 1.3862943611198906, 13.815510557964274       # log 4, log 10⁶
    for k in 0:100
        w = min(25, k) / 25
        τ = amath_exp(fma(w, log_low, (1.0 - w) * log_high))
        _, df, ddf = inla_three_point_derivatives(f, x)
        gradient = fma(-τ, x - centre, df)
        curvature = min(0.0, ddf) - τ
        x -= min(0.25 + k * 0.25, 1.0) * gradient / curvature
        k > 25 && abs(gradient / curvature) < 1.0e-4 && return x
    end
    return centre
end

"""
    initial_latent(model, θ, numerics)

R-INLA's initial values of the latent field (`compute.initial.values`), where
its first Laplace approximation starts. Each observed predictor gets its
[`pseudo_observation`](@ref) `η̃` (rows without data get 0), with the
likelihood's hyperparameters at `θ`. From `x = 0`, at most six gradient steps
for `min ‖η̃ - A x‖²` follow: `d = s ⊙ Aᵀ(η̃ - A x)` with
`sⱼ = 1/(1 + Σᵢ Aᵢⱼ²)`, `x ← x + γ d`,
`γ = clamp(⟨Ad, η̃ - Ax⟩ / (ε_float + ‖Ad‖²), 0, 2)`, stopping after a step
in which the residual shrank by less than 5%. With a `control.predictor`
matrix only the `APredictor` rows of `A` (the observations) take part, as in
R-INLA.
"""
function initial_latent(model::LatentGaussianModel, θ::AbstractVector, numerics::Numerics)
    if numerics isa INLACompat
        pre = compat_preopt(model)
        pre === nothing || return compat_initial_latent(model, pre, θ, numerics)
    end
    full = component_theta(model, θ)
    n = model.n_apredictor > 0 ? model.n_apredictor : npredictor(model)
    target = zeros(n)
    block_scales = [observation_scales(model, full, k) for k in eachindex(model.observations)]
    for (k, block) in enumerate(model.observations), (i, row) in enumerate(block.rows)
        (row <= n && !iszero(block.weights[i])) || continue
        aux = observation_aux(block.aux, i)
        o = model.offset[row]
        scales = block_scales[k]
        ℓx(x) = scales === nothing ? loglik(block.likelihood, block.y[i], o + x, full[k], aux, numerics) :
                lp_scaled_loglik(block.likelihood, block.y[i], o, scales[i], x, full[k], aux, numerics)
        target[row] = pseudo_observation(ℓx, o)
    end
    A = n == npredictor(model) ? model.A : model.A[1:n, :]
    scale = 1 ./ (1 .+ max.(0.0, vec(sum(abs2, A; dims = 1))))
    x = zeros(size(A, 2))
    previous = 0.0
    for iteration in 0:5
        e = target .- A * x
        residual = sqrt(sum(abs2, e) / n)
        d = (A' * e) .* scale
        Ad = A * d
        γ = clamp(dot(Ad, e) / (Float64(eps(Float32)) + sum(abs2, Ad)), 0.0, 2.0)
        x .= fma.(γ, d, x)
        iteration > 0 && (previous - residual) / previous < 0.05 && break
        previous = residual
    end
    return x
end
