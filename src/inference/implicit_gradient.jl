# The exact gradient of the Laplace approximation log π̃(θ | y), by the
# implicit function theorem (as in TMB). Docs: docs/src/guide/numerics.md.

"""
    ImplicitGradient()

The exact gradient of `log π̃(θ | y)` (under [`ExactNumerics`](@ref)) from one
Laplace approximation, the default θ-gradient in exact mode. With
`g(x, θ) = log π(y | x, θ) + log π(x | θ)` maximised at `x̂(θ)` (subject to
the constraints) and `Q̃` the precision of the Gaussian approximation,

    log π̃(θ | y) = log π(θ) + g(x̂, θ) - ½ log|Q̃| - ½ log|C Q̃⁻¹ Cᵀ| + const,

so that, with `Σ` the constrained covariance,

    ∂ₖ log π̃ = ∂ₖ log π(θ) + ∂ₖ g(x̂, θ) - ½ tr(Σ ∂ₖQ̃).

The derivative of `g` is partial (`x̂` maximises it; for terms with a
prior mean it includes `∂ₖb_pᵀx̂`, the derivative of the prior's linear term,
see [`prior_linear_term`](@ref)), and
`∂ₖQ̃ = ∂ₖQ_p + Aᵀ diag(∂ₖc + c′ ⊙ A ∂ₖx̂) A` involves the third derivative
`c′` of the log-likelihood through `∂ₖx̂ = Σ ∂ₖ∇ₓg`. The trace needs `Σ` only
on the pattern of `Q̃` (selected inversion). Derivatives in `θ` and the
per-observation derivatives come from ForwardDiff.
"""
struct ImplicitGradient <: GradientMethod end

function gradient(::ImplicitGradient, lp::LogPosterior, θ::AbstractVector)
    r = laplace_at(lp, θ)
    r === nothing && return fill(NaN, length(θ))
    return laplace_gradient(lp.model, θ, r; cmin = lp.cmin)
end

"""
    laplace_gradient(model, θ, result; cmin = -Inf)

The gradient of the exact `log π̃(θ | y)` at `θ`, given the
[`LaplaceResult`](@ref) there (see [`ImplicitGradient`](@ref)).
"""
function laplace_gradient(model::LatentGaussianModel, θ::AbstractVector, r::LaplaceResult; cmin::Real = -Inf)
    m = length(θ)
    nobs = length(model.observations)
    s = model.structure
    x̂, g = r.mode, laplace_gaussian(r)
    prior_values(t) = prior_precision_values(s, model.terms, model.ranges, model.fixed,
                                             component_theta(model, t)[(nobs + 1):end])
    dQp = ForwardDiff.jacobian(prior_values, θ)
    # The linear term b_p(θ) of terms with a prior mean.
    dbp = any(t -> has_prior_mean(t.model), model.terms) ?
        ForwardDiff.jacobian(t -> prior_linear_term(model, component_theta(model, t)), θ) : nothing
    grad = ForwardDiff.gradient(t -> log_hyperprior(model, t) + log_latent_normalizing_constant(model, t), θ)
    # Likelihood terms at the mode: ∂ₖ log π(y | η̂), ∂ₖ of the score and the
    # curvature at fixed η, and the curvature's derivative in η.
    full = component_theta(model, θ)
    xp = model.A * x̂
    nrow = npredictor(model)
    dscore, dcurvature, curvature_slope = zeros(nrow, m), zeros(nrow, m), zeros(nrow)
    clamped_rows, clamped_excess = Int[], Float64[]
    lp_comp = lp_scale_component(model)
    lp_scale_free = Dict{Int, Int}()
    if lp_comp !== nothing
        for (k, (c, j)) in enumerate(model.free)
            c == lp_comp && (lp_scale_free[j] = k)
        end
    end
    for (b, block) in enumerate(model.observations)
        owned = [(k, j) for (k, (c, j)) in enumerate(model.free) if c == b]
        scales = observation_scales(model, full, b)
        for (i, row) in enumerate(block.rows)
            w = block.weights[i]
            s_i = scales === nothing ? 1.0 : scales[i]
            xr = xp[row]
            η_i = scales === nothing ? xr + model.offset[row] : scaled_predictor(s_i, xr, model.offset[row])
            d = observation_derivatives(block.likelihood, block.y[i], η_i, full[b],
                                        observation_aux(block.aux, i), !isempty(owned))
            s2 = s_i * s_i
            clamped = s2 * d.f2 > -cmin
            if clamped
                push!(clamped_rows, row)
                push!(clamped_excess, w * (s2 * d.f2 + cmin))
            end
            clamped || (curvature_slope[row] -= w * s2 * s_i * d.f3)
            for (k, j) in owned
                grad[k] += w * d.dθ[1, j]
                dscore[row, k] += w * s_i * d.dθ[2, j]
                clamped || (dcurvature[row, k] -= w * s2 * d.dθ[3, j])
            end
            lp_idx = block.lp_scale[i]
            if lp_idx > 0
                k_scale = get(lp_scale_free, lp_idx, 0)
                if k_scale > 0
                    grad[k_scale] += w * d.f1 * xr
                    dscore[row, k_scale] += w * (d.f1 + s_i * xr * d.f2)
                    clamped || (dcurvature[row, k_scale] -= w * (2.0 * s_i * d.f2 + s2 * xr * d.f3))
                end
            end
        end
    end
    Σ = pattern_values(s, covariance_on_pattern(g))
    variances = predictor_variances(s, Σ)
    # ∂x̂ solves with the Hessian of g. Curvatures clamped at -cmin are left out
    # of Q̃ but not of the Hessian, which is Q̃ - A_cᵀ D A_c with D the excess
    # curvature; Woodbury's identity corrects the solves with Q̃.
    correction = if isempty(clamped_rows)
        nothing
    else
        Ac = model.A[clamped_rows, :]
        U = reduce(hcat, [conditioned_solve(g, Vector(Ac[j, :])) for j in axes(Ac, 1)])
        (Ac = Ac, U = U, M = lu(Diagonal(1 ./ clamped_excess) - Ac * U))
    end
    for k in 1:m
        dQk = with_values(s, dQp[:, k])
        dbk = dbp === nothing ? zeros(length(x̂)) : dbp[:, k]
        dmode = conditioned_solve(g, -(dQk * x̂) .+ dbk .+ model.A' * dscore[:, k])
        correction === nothing || (dmode .+= correction.U * (correction.M \ (correction.Ac * dmode)))
        dc = dcurvature[:, k] .+ curvature_slope .* (model.A * dmode)
        trace = dot(Σ, nonzeros(dQk)) + dot(variances, dc)
        grad[k] += -dot(x̂, dQk * x̂) / 2 + dot(dbk, x̂) - trace / 2
    end
    return grad
end

# The log-likelihood's first, second and third η-derivatives and, if `withθ`, the
# θ-derivatives of (f, f′, f″) as the rows of `dθ`.
function observation_derivatives(ℓ::AbstractLikelihood, y, η::Real, θ::AbstractVector, aux, withθ::Bool)
    d1(t) = e -> ForwardDiff.derivative(e′ -> loglik(ℓ, y, e′, t, aux), e)
    d2(t) = e -> ForwardDiff.derivative(d1(t), e)
    f1 = d1(θ)(η)
    f2 = d2(θ)(η)
    f3 = ForwardDiff.derivative(d2(θ), η)
    dθ = if withθ
        ForwardDiff.jacobian(t -> [loglik(ℓ, y, η, t, aux), d1(t)(η), d2(t)(η)], θ)
    else
        zeros(3, length(θ))
    end
    return (f1 = f1, f2 = f2, f3 = f3, dθ = dθ)
end
