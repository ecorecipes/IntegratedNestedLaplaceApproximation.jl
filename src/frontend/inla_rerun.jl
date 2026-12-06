# R-INLA's inla.rerun: a fit run again from its mode with tighter settings of
# the optimiser.

# `refit` of a fit of inla (src/frontend/api_names.jl), R-INLA's inla.rerun.
function inla_refit(fit::INLAResult; plain::Bool = false, safe::Bool = true)
    a = fit.args
    (a === nothing || fit.iterations !== nothing) && throw(ArgumentError("refit reruns the fits of inla and bru"))
    plain && return fit_dynamically(inla, a.formula, a.data; a.kwargs..., safe)
    control = something(a.kwargs.control_inla, (;))
    h₀ = tolerance₀ = 0.005
    h, tolerance = get(control, :h, h₀), get(control, :tolerance, tolerance₀)
    tp = fit.theta
    tighter = (use_directions = something(tp.opt_directions, false), optimise_strategy = "plain", step_factor = 1,
               tolerance_step = 1e-10, h = h == h₀ ? 0.2 * h : max(0.1 * h₀, 0.75 * h),
               tolerance = tolerance == tolerance₀ ? 0.01 * tolerance : max(tolerance₀^2, 0.1 * tolerance))
    fixed = a.kwargs.control_mode === nothing ? false : get(a.kwargs.control_mode, :fixed, false)
    mode = (theta = tp.best_θ, x = tp.latent_mode, restart = true, fixed = fixed)
    # The tighter settings are R-INLA's optimiser's, which only INLACompat reads.
    settings = tp.numerics isa INLACompat ? merge(control, tighter) : control
    return fit_dynamically(inla, a.formula, a.data;
                           merge(a.kwargs, (control_mode = mode, control_inla = settings, safe = safe))...)
end

# R-INLA's test in inla.core.safe: a diagonal covariance of the
# hyperparameters, not the identity, comes from a Hessian with negative
# eigenvalues, which R-INLA made diagonal.
function diagonal_hessian(fit::INLAResult)
    S = fit.theta.mode.covariance
    size(S, 1) > 1 || return false
    return all(iszero(S[i, j]) for i in axes(S, 1), j in axes(S, 2) if i < j) && !all(isone, diag(S))
end
