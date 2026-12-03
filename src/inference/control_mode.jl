# R-INLA's control.mode: the θ stage from a given mode (a previous fit's, or
# given θ and latent values). Docs: docs/src/guide/numerics.md,
# docs/src/guide/inla.md.

"""
    theta_posterior_from_mode(model, control_mode; numerics = ExactNumerics(),
                              design = GridDesign(), cmin = -Inf, control_inla = ControlINLA())

The θ stage of [`inla`](@ref) with R-INLA's `control.mode`. `control_mode`
is a `NamedTuple` with

* `theta`: the free hyperparameters on the internal scale (R-INLA's
  `mode\$theta`);
* `x`: the latent field, the model's latent vector or R-INLA's `mode\$x`
  (the linear predictor, then the latent field);
* `restart` (default `true`): whether the mode search starts at `theta`,
  or `theta` is the mode;
* `fixed` (default `false`): whether the hyperparameters are known, fixed
  at `theta` (then `restart = false`);
* `result`: a previous fit ([`INLAResult`](@ref)), whose best `θ` and
  latent mode (R-INLA's `mode\$theta` and `mode\$x`, see
  [`ThetaPosterior`](@ref)) are the defaults of `theta` and `x`.

`x` without `theta` starts the first Newton iterations at the initial θ
([`initial_theta`](@ref)). As in R-INLA, non-finite entries of `theta` and
`x` are taken as 0, and the values are used as given (R-INLA reads them in
binary, not rounded as its other inputs). Under [`INLACompat`](@ref), as in
R-INLA, `x` without a `theta` is not used (with a warning if the model has
hyperparameters), and the Newton iterations start from zeros rather than from
R-INLA's initial values ([`rinla_newton_start`](@ref)); it changes only their
path.

* `restart = true`: the mode search ([`find_theta_mode`](@ref)) starts at
  `theta`, and the first Laplace approximation at `x` (or at R-INLA's
  initial values for `theta`, [`initial_latent`](@ref)).
* `restart = false`: `theta` is the mode ([`theta_mode_at`](@ref)): the
  Hessian and skewness scales are taken there, then the design. Under
  [`INLACompat`](@ref), as in R-INLA, the design is centred at the best
  point those evaluations found, and the design's points can beat it too
  (the fit's `best_θ`, R-INLA's `mode\$theta`).
* `fixed = true`: the model's free hyperparameters are fixed at `theta`
  ([`fix_hyperparameters`](@ref)): one configuration, no hyperparameter
  marginals.

`control_inla` is the fit's [`ControlINLA`](@ref). Returns the model (with
its hyperparameters fixed if `fixed`) and its [`ThetaPosterior`](@ref).
"""
function theta_posterior_from_mode(model::LatentGaussianModel, control::NamedTuple; numerics::Numerics = ExactNumerics(),
                                   design::IntegrationDesign = GridDesign(), cmin::Real = -Inf,
                                   control_inla::ControlINLA = ControlINLA())
    unknown = setdiff(keys(control), (:theta, :x, :restart, :fixed, :result))
    isempty(unknown) || throw(ArgumentError("control_mode has no option $(join(unknown, ", "))"))
    result = get(control, :result, nothing)
    θ = get(control, :theta, result === nothing ? nothing : result.theta.best_θ)
    x = get(control, :x, result === nothing ? nothing : result.theta.latent_mode)
    fixed = Bool(get(control, :fixed, false))
    restart = !fixed && Bool(get(control, :restart, true))
    if θ === nothing
        if ntheta(model) > 0
            (x !== nothing && restart) ||
                throw(ArgumentError("control_mode needs `theta` (or `result`) for a model with hyperparameters, " *
                                    "except to start from `x` at the initial θ"))
            numerics isa INLACompat &&
                @warn "control_mode: `x` without `theta` is not used, as in R-INLA, whose Newton iterations then start from zeros"
            x0 = rinla_newton_start(model, mode_latent(model, x), false, numerics)
            return model, theta_posterior(model; numerics, design, cmin, control = control_inla, x0)
        end
        θ = Float64[]
    end
    length(θ) == ntheta(model) ||
        throw(DimensionMismatch("control_mode's theta has $(length(θ)) values, the model $(ntheta(model)) hyperparameters"))
    θ = Float64[isfinite(t) ? t : 0.0 for t in θ]
    x0 = rinla_newton_start(model, x === nothing ? nothing : mode_latent(model, x), !isempty(θ), numerics)
    if fixed
        model = fix_hyperparameters(model, θ)
        return model, theta_posterior(model; numerics, design, cmin, control = control_inla, x0)
    end
    restart && return model, theta_posterior(model; numerics, design, cmin, control = control_inla, θ0 = θ, x0)
    mode, lp = theta_mode_at(model, θ, numerics; cmin, x0, control = control_inla)
    return model, theta_posterior(lp, mode; design)
end

"""
    rinla_newton_start(model, x0, theta_given, numerics)

The start of the first Newton iterations for a given latent mode `x0`
(`nothing` if none). R-INLA reads `x` only along with a θ (inla-parse.c:
`mode_use_mode = ntheta_file > 0`) and computes no initial values when `x`
is given, so without a θ (a model without hyperparameters) its iterations
start from zeros: so do [`INLACompat`](@ref)'s, while other numerics start
at `x0`.
"""
rinla_newton_start(model::LatentGaussianModel, x0, theta_given::Bool, ::INLACompat) =
    x0 === nothing || theta_given ? x0 : zeros(nlatent(model))
rinla_newton_start(model::LatentGaussianModel, x0, theta_given::Bool, ::Numerics) = x0

# The latent part of a given latent mode: the model's latent vector, or
# R-INLA's mode$x with the predictor's rows first.
function mode_latent(model::LatentGaussianModel, x::AbstractVector)
    n, m = nlatent(model), npredictor(model)
    length(x) in (n, n + m) ||
        throw(DimensionMismatch("control_mode's x has $(length(x)) values, the model $n latent nodes (or $(m + n) with the predictor)"))
    return Float64[isfinite(v) ? v : 0.0 for v in view(x, (length(x) - n + 1):length(x))]
end

"""
    fix_hyperparameters(model, θ)

The model with its free hyperparameters fixed at `θ` (on the internal
scale), as R-INLA's `control.mode(fixed = TRUE)` fixes them: no priors are
evaluated for them, and the latent model is that at `θ`.
"""
function fix_hyperparameters(m::LatentGaussianModel, θ::AbstractVector)
    length(θ) == ntheta(m) || throw(DimensionMismatch("θ must have length $(ntheta(m))"))
    hyper = [copy(hs) for hs in m.hyper]
    for (k, (c, j)) in enumerate(m.free)
        h = hyper[c][j]
        hyper[c][j] = Hyperparameter(h.name, h.transform, h.prior, Float64(θ[k]), true, h.user_name)
    end
    return LatentGaussianModel(m.terms, m.fixed, m.ranges, m.A, m.offset, m.observations, m.constraints, hyper,
                               Tuple{Int, Int}[], m.structure, m.n_apredictor, m.theta_prior, m.gaussian_check)
end
