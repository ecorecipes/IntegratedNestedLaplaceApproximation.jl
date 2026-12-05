"""
    GradientMethod

How the gradient of `log π̃(θ | y)` is computed when optimising `θ`:

* [`ImplicitGradient`](@ref): exact, from one Laplace approximation (the
  default under [`ExactNumerics`](@ref));
* [`FiniteDifferenceGradient`](@ref): central differences, as in R-INLA (the
  default under [`INLACompat`](@ref)).
"""
abstract type GradientMethod end

default_gradient(::Numerics) = ImplicitGradient()
default_gradient(::INLACompat) = FiniteDifferenceGradient()

"""
    FiniteDifferenceGradient(; step = 0.005)

Central differences of `log π̃(θ | y)` with the given step in each coordinate
of `θ`. `step` is R-INLA's `control.inla\$h`.
"""
Base.@kwdef struct FiniteDifferenceGradient <: GradientMethod
    step::Float64 = 0.005
end

"""
    LogPosterior(model; numerics = ExactNumerics(), cmin = -Inf, control = ControlINLA(),
                 tolerance = newton_tolerance(control, numerics), step_factor = control.step_factor,
                 θ0 = initial_theta(model))

Callable that evaluates the Laplace approximation of `π(θ | y)` with warm
starts. As in R-INLA, every evaluation starts Newton's method from the latent
mode of the best `θ` seen so far, and the best point seen (including
finite-difference points) is tracked as the current mode. `lp(θ; x0)`
starts from `x0` instead; `lp.store` is the mode of the last evaluation
(R-INLA's `ai_store->mode`). Newton's method stops at `tolerance`
(R-INLA's `tolerance.step`). `lp.trace` lists every improvement of the best
point, numbered by `lp.evaluations` (R-INLA's `opt.trace`).

The first evaluation damps its Newton steps (step factor 0.1). Without a
warm start it starts from R-INLA's [`initial_latent`](@ref) values at `θ0`,
where the mode search starts, as R-INLA computes them once. Under
[`INLACompat`](@ref), `step_factor` is R-INLA's
`step.factor`: a negative value damps the first evaluation by its magnitude,
even when it starts from a given mode (`control.mode`), and later ones take
full steps; a positive one applies to every evaluation. `control`
([`ControlINLA`](@ref)) holds the fit's other settings of R-INLA's
`control.inla`: under `INLACompat` the Newton iterations' finite
differences and `b.strategy`, and whether the first starts from R-INLA's
initial values or from zeros (`compute.initial.values`); the skewness
scales' normalisation and the diagonal Hessian of [`find_theta_mode`](@ref).
`lp.directions` is R-INLA's final basis of the optimiser's directions
(`misc\$opt.directions`) after [`inla_theta_mode!`](@ref), or `nothing`.
"""
mutable struct LogPosterior{N <: Numerics}
    model::LatentGaussianModel
    numerics::N
    cmin::Float64
    best_θ::Vector{Float64}
    best_value::Float64
    best_mode::Union{Nothing, Vector{Float64}}
    evaluations::Int
    last::Union{Nothing, LaplaceResult}
    store::Union{Nothing, Vector{Float64}}
    tolerance::Float64
    step_factor::Float64
    trace::Vector{@NamedTuple{evaluation::Int, f::Float64, θ::Vector{Float64}}}
    initial_θ::Vector{Float64}
    control::ControlINLA
    directions::Union{Nothing, Matrix{Float64}}
end

LogPosterior(model::LatentGaussianModel; numerics::Numerics = ExactNumerics(), cmin::Real = -Inf,
             control::ControlINLA = ControlINLA(), tolerance::Real = newton_tolerance(control, numerics),
             step_factor::Real = control.step_factor, θ0::AbstractVector = initial_theta(model)) =
    LogPosterior(model, numerics, Float64(cmin), Float64[], -Inf, nothing, 0, nothing, nothing, Float64(tolerance),
                 Float64(step_factor), @NamedTuple{evaluation::Int, f::Float64, θ::Vector{Float64}}[],
                 Vector{Float64}(θ0), control, nothing)

"""
    newton_tolerance(control, numerics)

The tolerance of the Newton iterations: `control`'s `tolerance_step` under
[`INLACompat`](@ref), the numerics' [`default_tolerance`](@ref) otherwise.
"""
newton_tolerance(::ControlINLA, numerics::Numerics) = default_tolerance(numerics)
newton_tolerance(control::ControlINLA, ::INLACompat) = control.tolerance_step

function (lp::LogPosterior)(θ::AbstractVector; x0 = lp.best_mode)
    start, step_factor = newton_start(lp, x0)
    lp.evaluations += 1
    r = laplace(lp.model, θ; numerics = lp.numerics, cmin = lp.cmin, x0 = start, step_factor = step_factor,
                tolerance = lp.tolerance, control = lp.control)
    lp.last = r
    lp.store = r.mode
    record_best!(lp, r)
    return r
end

# The evaluation `r` becomes the best point if it beats it, and is traced.
function record_best!(lp::LogPosterior, r::LaplaceResult)
    r.log_posterior > lp.best_value || return
    lp.best_value = r.log_posterior
    lp.best_θ = Vector{Float64}(r.θ)
    lp.best_mode = copy(r.mode)
    push!(lp.trace, (evaluation = lp.evaluations, f = -r.log_posterior, θ = copy(lp.best_θ)))
    return
end

# The start and step factor of the next Newton iterations (see LogPosterior).
function newton_start(lp::LogPosterior, x0)
    lp.evaluations == 0 && x0 === nothing && return (initial_latent(lp.model, lp.initial_θ, lp.numerics), 0.1)
    return (x0, x0 === nothing ? 0.1 : 1.0)
end
function newton_start(lp::LogPosterior{INLACompat}, x0)
    first = lp.evaluations == 0
    if first && x0 === nothing
        x0 = lp.control.compute_initial_values ? initial_latent(lp.model, lp.initial_θ, lp.numerics) :
             zeros(nlatent(lp.model))
    end
    return (x0, newton_step_factor(lp, first))
end

# R-INLA's step factor for the first or a later Laplace approximation of a run.
newton_step_factor(lp::LogPosterior, first::Bool) =
    lp.step_factor < 0 ? (first ? -lp.step_factor : 1.0) : lp.step_factor

"""
    log_posterior(lp, θ; x0 = lp.best_mode)

`log π̃(θ | y)` with Newton's method started from `x0`, or `-Inf` if the
Laplace approximation fails at `θ` or its value is NaN (e.g. a line search
tried an extreme `θ`), so that optimisers back off. Where a value is needed,
a failure is an error instead ([`required_log_posterior`](@ref)).
"""
function log_posterior(lp::LogPosterior, θ::AbstractVector; x0 = lp.best_mode)
    all(isfinite, θ) || return -Inf
    try
        ℓ = lp(θ; x0 = x0).log_posterior
        return isnan(ℓ) ? -Inf : ℓ
    catch err
        err isa Union{PosDefException, ErrorException, DomainError} || rethrow()
        return -Inf
    end
end

"""
    required_log_posterior(lp, θ, context; x0 = lp.best_mode)

`log π̃(θ | y)` where a value is needed (the mode, a point of the
finite-difference Hessian at the mode, under INLACompat a point of the
skewness correction): where the Laplace approximation fails (after the
Newton iterations' recovery), or its value is not finite, an error that
names `θ` and the `context`, rather than `-Inf`.
"""
function required_log_posterior(lp::LogPosterior, θ::AbstractVector, context::AbstractString; x0 = lp.best_mode)
    ℓ = try
        lp(θ; x0 = x0).log_posterior
    catch err
        err isa Union{PosDefException, ErrorException, DomainError} || rethrow()
        error("the Laplace approximation failed at θ = $θ, $context: $(sprint(showerror, err))")
    end
    isfinite(ℓ) || error("log π̃(θ | y) is $ℓ at θ = $θ, $context")
    return ℓ
end

# The Laplace approximation at θ, reusing the last evaluation; `nothing` if it fails.
function laplace_at(lp::LogPosterior, θ::AbstractVector)
    lp.last !== nothing && lp.last.θ == θ && return lp.last
    isfinite(log_posterior(lp, θ)) || return nothing
    return lp.last
end

"""
    gradient(method, lp, θ)

Gradient of `log π̃(θ | y)` at `θ`, as the optimiser explores. With finite
differences, where `log π̃` cannot be evaluated at one of the neighbours
`θ ± h eₖ`, the component is the one-sided difference from the other
neighbour and `θ`, with a warning (once per fit); where it cannot be
evaluated at both neighbours, or at `θ` for a one-sided difference, `NaN`,
as `log π̃ = -Inf` makes the optimiser back off. (R-INLA's optimiser, which
INLACompat follows, takes its own differences: [`INLAOptimizer`](@ref).)
"""
function gradient(method::FiniteDifferenceGradient, lp::LogPosterior, θ::AbstractVector)
    h = method.step
    return map(eachindex(θ)) do k
        e = zeros(length(θ))
        e[k] = h
        forward, backward = log_posterior(lp, θ .+ e), log_posterior(lp, θ .- e)
        isfinite(forward) && isfinite(backward) && return (forward - backward) / (2h)
        isfinite(forward) || isfinite(backward) || return NaN
        r = laplace_at(lp, θ)
        (r === nothing || !isfinite(r.log_posterior)) && return NaN
        warn_one_sided_gradient(θ, k)
        return isfinite(forward) ? (forward - r.log_posterior) / h : (r.log_posterior - backward) / h
    end
end

# A neighbour of the finite-difference gradient's θ where log π̃ cannot be
# evaluated (gradient).
function warn_one_sided_gradient(θ, k)
    first_warning(:one_sided_gradient) || return nothing
    @warn "log π̃(θ | y) could not be evaluated on one side of θ = $θ along θ[$k]: the finite-difference " *
          "gradient there is the one-sided difference from the other side (said once per fit)"
    return nothing
end

"""
    optimize_theta!(lp; θ0, gradient = default_gradient(lp.numerics),
                    optimizer = BFGS(; initial_stepnorm = 1.0), g_tol = 1e-4, maxiters = 500)

Maximise `log π̃(θ | y)` from `θ0` (default: the hyperparameters' initial
values) with an Optimization.jl `optimizer`. Returns the best `θ` seen and its
value.
"""
function optimize_theta!(lp::LogPosterior; θ0::AbstractVector = initial_theta(lp.model),
                         gradient::GradientMethod = default_gradient(lp.numerics),
                         optimizer = OptimizationOptimJL.BFGS(; initial_stepnorm = 1.0), g_tol::Real = 1e-4,
                         maxiters::Integer = 500)
    if isempty(θ0)
        lp(θ0)
        return (lp.best_θ, lp.best_value)
    end
    f(θ, _) = -log_posterior(lp, θ)
    g!(G, θ, _) = (G .= .-IntegratedNestedLaplaceApproximation.gradient(gradient, lp, θ); G)
    problem = OptimizationProblem(OptimizationFunction(f; grad = g!), Vector{Float64}(θ0))
    solve(problem, optimizer; g_tol = g_tol, maxiters = maxiters)
    isempty(lp.best_θ) && throw(no_theta_evaluated(θ0))
    return (lp.best_θ, lp.best_value)
end

# The optimiser found no θ at which log π̃(θ | y) could be evaluated (each
# failure is -Inf to it).
no_theta_evaluated(θ0) =
    ErrorException("log π̃(θ | y) could not be evaluated at any θ the optimiser tried from θ0 = $θ0: " *
                   "the Newton iterations for the latent mode failed at each of them")

"""
    negative_hessian(lp, θ; step = √0.005, diagonal = false)

`H = -∇² log π̃(θ | y)` by central differences with the given step (R-INLA's
Hessian step is `√h`), its diagonal only with `diagonal = true` (R-INLA's
`force.diagonal`). `log π̃` is re-evaluated at `θ` first. Eigenvalues that
are not positive are replaced by the smallest positive one, as in R-INLA.
"""
function negative_hessian(lp::LogPosterior, θ::AbstractVector; step::Real = sqrt(0.005), diagonal::Bool = false)
    m = length(θ)
    h = step
    ℓ0 = required_log_posterior(lp, θ, "the mode, where the finite-difference Hessian of log π̃(θ | y) is taken")
    context = "a point of the finite-difference Hessian of log π̃(θ | y) at θ = $θ"
    ℓ(point) = required_log_posterior(lp, point, context)
    unit(k) = (e = zeros(m); e[k] = h; e)
    H = zeros(m, m)
    for j in 1:m
        H[j, j] = -(ℓ(θ .+ unit(j)) - 2 * ℓ0 + ℓ(θ .- unit(j))) / h^2
    end
    diagonal && return spd_repair(H)
    for j in 1:m, k in (j + 1):m
        ej, ek = unit(j), unit(k)
        H[j, k] = H[k, j] =
            -(ℓ(θ .+ ej .+ ek) - ℓ(θ .+ ej .- ek) - ℓ(θ .- ej .+ ek) + ℓ(θ .- ej .- ek)) / (4h^2)
    end
    return spd_repair(H)
end

function spd_repair(H::AbstractMatrix)
    λ, V = eigen(Symmetric(H))
    all(<=(0), λ) && error("the Hessian of log π̃(θ | y) has no positive eigenvalue")
    any(<=(0), λ) || return H
    λmin = minimum(filter(>(0), λ))
    return V * Diagonal(max.(λ, λmin)) * V'
end

"""
    skewness_scales(lp, mode; step = √2, normalise = lp.control.hessian_correct_skewness_only,
                    chain = lp.numerics isa INLACompat)

R-INLA's skewness scales along each eigen-direction of `mode`. With
`Δ± = ℓ* - ℓ(θ(±step·eₖ))`, `σ± = √(step²/(2Δ±))`, or 1 when `Δ± ≤ 0`; this
is 1 for a Gaussian `ℓ`. With `normalise = true` (R-INLA's default
`hessian.correct.skewness.only`) the scales become `σ±/√(σ⁺σ⁻)`, so only
the asymmetry is corrected. The points are evaluated in R-INLA's order
(`+e₁, -e₁, +e₂, …`). With `chain = true` each is evaluated as R-INLA with
the fixes does (`fix/123-skewness-correction-stale-start`): `log π̃` at the
mode first, its Newton iterations started from `lp.store` (the last
evaluation's mode), and then at the point, from the mode's latent field
that this leaves in `lp.store`; the extra evaluations count and can become
the best point, as R-INLA's do. R-INLA itself starts each point from the
previous point's mode, from which its Newton iterations can fail without a
warning. Otherwise each point starts from the best mode.

Where the Laplace approximation fails at a point, R-INLA's program stops,
and so does `INLACompat`, with an error that names the point. Under
[`ExactNumerics`](@ref) the point's direction keeps the Hessian's symmetric
scales (`σ± = 1`), with a warning (once per fit).
"""
function skewness_scales(lp::LogPosterior, mode::ThetaMode; step::Real = sqrt(2),
                         normalise::Bool = lp.control.hessian_correct_skewness_only,
                         chain::Bool = lp.numerics isa INLACompat)
    m = length(mode)
    σplus, σminus = ones(m), ones(m)
    failed = Int[]
    for k in 1:m, sign in (1, -1)
        z = zeros(m)
        z[k] = sign * step
        θ = theta_from_z(mode, z)
        # With `chain`, the point starts from the mode's latent field, which
        # the mode's evaluation leaves in lp.store.
        start() = chain ? lp.store : lp.best_mode
        ℓ = if lp.numerics isa INLACompat
            point = "the skewness correction's point $(sign * step) along direction $k from the mode θ = $(mode.θ)"
            chain && required_log_posterior(lp, mode.θ, "the mode, evaluated again before $point"; x0 = lp.store)
            required_log_posterior(lp, θ, point; x0 = start())
        else
            chain && log_posterior(lp, mode.θ; x0 = lp.store)
            log_posterior(lp, θ; x0 = start())
        end
        if !isfinite(ℓ)
            k in failed || push!(failed, k)
            continue
        end
        Δ = mode.log_posterior - ℓ
        σ = Δ > 0 ? sqrt(step^2 / (2Δ)) : 1.0
        sign > 0 ? (σplus[k] = σ) : (σminus[k] = σ)
    end
    if !isempty(failed)
        σplus[failed] .= 1.0
        σminus[failed] .= 1.0
        warn_skewness_fallback(mode.θ, failed)
    end
    if normalise
        g = sqrt.(σplus .* σminus)
        σplus, σminus = σplus ./ g, σminus ./ g
    end
    return σplus, σminus
end

# ExactNumerics' fallback where log π̃(θ | y) cannot be evaluated at a
# skewness correction's point (skewness_scales).
function warn_skewness_fallback(θ, directions)
    first_warning(:skewness_fallback) || return nothing
    @warn "log π̃(θ | y) could not be evaluated at a point of the skewness correction around the mode θ = $θ, " *
          "along direction(s) $directions of the design: the Gaussian approximation's symmetric scales are kept " *
          "there (said once per fit)"
    return nothing
end

"""
    default_optimizer(numerics, control = ControlINLA())

The θ optimiser used by [`find_theta_mode`](@ref): Optimization.jl's BFGS,
whose first trial step has length 1, or R-INLA's own optimiser
([`INLAOptimizer`](@ref)) with `control`'s settings under
[`INLACompat`](@ref).
"""
default_optimizer(numerics::Numerics) = default_optimizer(numerics, ControlINLA())
default_optimizer(::Numerics, ::ControlINLA) = OptimizationOptimJL.BFGS(; initial_stepnorm = 1.0)
default_optimizer(::INLACompat, control::ControlINLA) = INLAOptimizer(control)

"""
    find_theta_mode(model; numerics = ExactNumerics(), control = ControlINLA(),
                    optimizer = default_optimizer(numerics, control), θ0 = initial_theta(model),
                    gradient = default_gradient(numerics), hessian_step = √0.005, cmin = -Inf,
                    x0 = nothing, kwargs...)

The mode of `log π̃(θ | y)`, its Hessian-based Gaussian approximation and the
skewness scales, as a [`ThetaMode`](@ref), together with the
[`LogPosterior`](@ref) cache (holding the warm-start mode). `x0` is the
latent starting point of the first Laplace approximation, and `control`
([`ControlINLA`](@ref)) R-INLA's `control.inla` (the optimiser's settings
under [`INLACompat`](@ref), `force_diagonal` and the skewness scales'
normalisation).

With an Optimization.jl `optimizer` (`kwargs` go to [`optimize_theta!`](@ref)),
the Hessian is taken by central differences along the coordinate axes; if a
stencil point improves on the mode, the mode moves there and the Hessian is
recomputed, as R-INLA does. With [`INLAOptimizer`](@ref), R-INLA's optimiser
and Hessian are reproduced (see [`inla_theta_mode!`](@ref)).

Posteriors with several modes are common when the default priors can switch
effects off; a local optimiser then reaches one of them depending on its
path, so different optimisers (including R-INLA's) can disagree.
"""
find_theta_mode(model::LatentGaussianModel; numerics::Numerics = ExactNumerics(), kwargs...) =
    with_numerics(() -> scoped_theta_mode(model; numerics, kwargs...), numerics)

function scoped_theta_mode(model::LatentGaussianModel; numerics::Numerics = ExactNumerics(),
                           control::ControlINLA = ControlINLA(), optimizer = default_optimizer(numerics, control),
                           θ0::AbstractVector = initial_theta(model),
                           gradient::GradientMethod = default_gradient(numerics), hessian_step::Real = sqrt(0.005),
                           cmin::Real = -Inf, x0 = nothing, kwargs...)
    lp = LogPosterior(model; numerics = numerics, cmin = cmin, θ0 = θ0, control = control)
    x0 === nothing || (lp.best_mode = Vector{Float64}(x0))
    optimizer isa INLAOptimizer && return (inla_theta_mode!(lp, θ0, optimizer).mode, lp)
    θ, ℓ = optimize_theta!(lp; θ0 = θ0, gradient = gradient, optimizer = optimizer, kwargs...)
    m = length(θ)
    m == 0 && return (ThetaMode(θ, ℓ, Float64[], zeros(0, 0), Float64[], Float64[]), lp)
    H = negative_hessian(lp, θ; step = hessian_step, diagonal = control.force_diagonal)
    for _ in 1:10
        lp.best_value > ℓ && lp.best_θ != θ || break
        θ, ℓ = lp.best_θ, lp.best_value
        H = negative_hessian(lp, θ; step = hessian_step, diagonal = control.force_diagonal)
    end
    mode = ThetaMode(θ, ℓ, H; numerics)
    σplus, σminus = skewness_scales(lp, mode)
    return (with_skewness(mode, σplus, σminus), lp)
end

"""
    theta_mode_at(model, θ, numerics; cmin, x0, control, optimizer, newton)

The θ-mode held at `θ` (R-INLA's `control.mode(restart = FALSE)`): the
Hessian and skewness scales at `θ`, without the optimiser. `x0` is the
latent starting point of the first Laplace approximation, `control` the
fit's [`ControlINLA`](@ref), and `newton` the `tolerance` and `step_factor`
of the [`LogPosterior`](@ref) (`control`'s if empty). Returns the
[`ThetaMode`](@ref) and the `LogPosterior`.

With R-INLA's optimiser ([`INLAOptimizer`](@ref), the default under
[`INLACompat`](@ref)) this is R-INLA's flow: the Hessian's stencil along the
coordinate axes, without the stupid search, then the skewness scales around
the best point found so far, and the mode moves to the best point after
them. Its value stays `log π̃(θ | y)` at `θ`, as in R-INLA, for the skewness
scales, the design's early stop and the marginal likelihood. Otherwise the
mode stays at `θ`.
"""
function theta_mode_at(model::LatentGaussianModel, θ::AbstractVector, numerics::Numerics; cmin::Real = -Inf,
                       x0 = nothing, control::ControlINLA = ControlINLA(),
                       optimizer = default_optimizer(numerics, control), newton::NamedTuple = (;))
    lp = LogPosterior(model; numerics = numerics, cmin = cmin, θ0 = θ, control = control, newton...)
    x0 === nothing || (lp.best_mode = Vector{Float64}(x0))
    # No hyperparameters: the mode is the single (empty) configuration.
    isempty(θ) && return (ThetaMode(Float64[], required_log_posterior(lp, Float64[], "a model without hyperparameters"),
                                    Float64[], zeros(0, 0), Float64[], Float64[]), lp)
    if optimizer isa INLAOptimizer
        o = INLAObjective(lp)
        ℓ = required_evaluation!(o, θ, "the mode that control_mode gives").log_posterior
        # The skewness points chain from the stencil's last mode (R-INLA's
        # store), as the design then does from theirs.
        H, _ = inla_hessian!(o, nothing, optimizer; restart = false)
        mode = ThetaMode(copy(best_θ(o)), ℓ, H; numerics)
        σplus, σminus = skewness_scales(lp, mode)
        return (moved_to_best(lp, with_skewness(mode, σplus, σminus)), lp)
    end
    θmode = Vector{Float64}(θ)
    ℓ = required_log_posterior(lp, θmode, "the mode that control_mode gives")
    mode = ThetaMode(θmode, ℓ, negative_hessian(lp, θmode; step = sqrt(0.005), diagonal = control.force_diagonal);
                     numerics)
    σplus, σminus = skewness_scales(lp, mode)
    return (with_skewness(mode, σplus, σminus), lp)
end
