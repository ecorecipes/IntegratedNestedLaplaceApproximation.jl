# bru(): INLA on linearisations of the observation predictors, iterated to a
# fixed point (inlabru's iinla). Docs: docs/src/guide/bru.md.

# The optimiser of INLA run k: the numerics' default, but under INLACompat
# with INLACompatGPL inlabru's settings for the runs after the first
# (inlabru_control_inla), with h and tolerance as R-INLA reads them from
# Model.ini (7 significant digits) and the previous run's final basis
# (`directions`).
function bru_optimizer(numerics::Numerics, k::Integer, directions = nothing)
    numerics isa INLACompat || return default_optimizer(numerics)
    control = inlabru_control_inla(k)
    control === nothing && return default_optimizer(numerics)
    return INLAOptimizer(tolerance = ini_digits(control.tolerance, 7), step = ini_digits(control.h, 7),
                         smart = !control.plain, directions = control.use_directions ? directions : nothing)
end

# The settings of R-INLA's Newton iterations in INLA run k: R-INLA's, but
# under INLACompat with INLACompatGPL inlabru's for the runs after the first
# (inlabru_control_inla).
function bru_newton(numerics::Numerics, k::Integer)
    if numerics isa INLACompat
        control = inlabru_control_inla(k)
        control === nothing || return (tolerance = control.tolerance_step, step_factor = control.step_factor)
    end
    return (tolerance = default_tolerance(numerics), step_factor = -0.1)
end

"""
    inlabru_control_inla(k)

inlabru's settings of R-INLA for INLA run `k` of an [`INLACompat`](@ref)
inlabru fit, with INLACompatGPL: from the second run on
`(h, tolerance, plain, use_directions, step_factor, tolerance_step)`, its
shrinking `h` and `tolerance`, a single optimiser run (`plain`) from the
previous run's final basis (`use_directions`), and full Newton steps
(`step_factor = 1`) to `tolerance_step = 1e-10`. `nothing`, R-INLA's
defaults, for the first run and without INLACompatGPL.
"""
inlabru_control_inla(k::Integer) = inlabru_control_inla(gpl_backend(), k)
inlabru_control_inla(::MITBackend, k::Integer) = nothing

# The θ stage of an INLA run, and R-INLA's final optimiser basis
# (`misc$opt.directions`; `nothing` without R-INLA's optimiser).
function bru_theta_stage(model::LatentGaussianModel, numerics::Numerics, design::IntegrationDesign, cmin::Real, θ0,
                         x0, optimizer; newton = bru_newton(numerics, 1))
    if !(optimizer isa INLAOptimizer)
        return (theta_posterior(model; numerics = numerics, design = design, cmin = cmin, θ0 = θ0, x0 = x0,
                                optimizer = optimizer), nothing)
    end
    lp = LogPosterior(model; numerics = numerics, cmin = cmin, θ0 = θ0, newton...)
    x0 === nothing || (lp.best_mode = Vector{Float64}(x0))
    found = inla_theta_mode!(lp, θ0, optimizer)
    basis = found.directions === nothing ? nothing : found.directions.basis
    return (theta_posterior(lp, found.mode; design = design), basis)
end

# Where R-INLA's Newton iterations start in INLA run k ≥ 2 from inlabru's
# `control.mode$x`, which comes with a θ when the model has hyperparameters
# (rinla_newton_start: from zeros under INLACompat without them).
bru_newton_start(model::LatentGaussianModel, x0, numerics::Numerics) =
    rinla_newton_start(model, x0, ntheta(model) > 0, numerics)

# The order of the components in the next linearisation state, in which
# inlabru sums the expansion and lays out the stack (see Linearisation): under
# INLACompat inlabru's (inlabru_state_order), otherwise none (the model's).
bru_state_order(bm::BruModel, lin::Linearisation, searched, ::INLACompat) =
    inlabru_state_order(get(searched, :scaled, false), component_order(bm, lin), fixed_components(bm))
bru_state_order(bm::BruModel, lin::Linearisation, searched, ::Numerics) = Int[]

"""
    inlabru_state_order(scaled, previous, fixed)

The order of the components in the next state of an [`INLACompat`](@ref)
inlabru fit, with INLACompatGPL as inlabru orders them: the previous
state's (`previous`) if the line search rescaled the step (`scaled`), else
that of the INLA run's joint mode, R-INLA's fixed effects (`fixed[c]`) then
its random effects. Without INLACompatGPL none (`Int[]`: the model's order).
"""
inlabru_state_order(scaled::Bool, previous::AbstractVector{<:Integer}, fixed::AbstractVector{Bool}) =
    inlabru_state_order(gpl_backend(), scaled, previous, fixed)
inlabru_state_order(::MITBackend, scaled::Bool, previous::AbstractVector{<:Integer}, fixed::AbstractVector{Bool}) =
    Int[]

# The iteration's defaults: inlabru's under INLACompat; under ExactNumerics,
# to its fixed point (positions to 1e-8 posterior sds).
bru_max_iter(::INLACompat) = 10
bru_max_iter(::Numerics) = 100
bru_fixed_point_tol(::INLACompat) = nothing
bru_fixed_point_tol(::Numerics) = 1.0e-8

# The joint mode taken from an INLA run: the Laplace approximation's mode at
# θ̂, but under INLACompat with INLACompatGPL R-INLA's `mode$x`, as inlabru
# takes it, the mode at the optimiser's best evaluation, where every later
# evaluation starts (`latent_mode`; inlabru_rules).
bru_joint_mode(tp::ThetaPosterior, configuration, ::INLACompat) =
    inlabru_rules().joint_mode === :latent_mode ? tp.latent_mode : configuration.laplace.mode
bru_joint_mode(tp::ThetaPosterior, configuration, ::Numerics) = configuration.laplace.mode

# The θ posterior sds of the convergence check: those of the θ mode's
# Gaussian approximation, but under INLACompat with INLACompatGPL R-INLA's,
# as inlabru reads them (`internal.summary.hyperpar`; inlabru_rules).
bru_theta_sd(tp::ThetaPosterior, numerics::INLACompat) =
    inlabru_rules().theta_sd === :marginal ? [summarise(d, nothing, numerics).sd for d in tp.marginals] :
    gaussian_theta_sd(tp)
bru_theta_sd(tp::ThetaPosterior, ::Numerics) = gaussian_theta_sd(tp)
gaussian_theta_sd(tp::ThetaPosterior) = sqrt.(diag(covariance(tp.mode)))

"""
    inlabru_rules()

How an [`INLACompat`](@ref) inlabru fit's iteration reads R-INLA's results
and treats its models. With INLACompatGPL, inlabru's rules: the joint mode
is R-INLA's `mode\$x` (`joint_mode = :latent_mode`), the convergence check
divides by the θ posterior sds of R-INLA's `internal.summary.hyperpar`
(`theta_sd = :marginal`), once converged the final run keeps θ at its mode
(`hold_theta = true`), and a compressed Poisson process is iterated and
differentiated by latent value (`compressed_cp_rowwise = false`). Without
it, the package's: the Laplace mode at θ̂ (`:laplace_mode`), the sds of θ's
Gaussian approximation (`:gaussian`), θ re-optimised in the final run, and
a compressed Poisson process taken as any aggregation.
"""
inlabru_rules() = inlabru_rules(gpl_backend())
inlabru_rules(::MITBackend) =
    (joint_mode = :laplace_mode, theta_sd = :gaussian, hold_theta = false, compressed_cp_rowwise = true)

# The line search's weights, the predictors' inverse posterior variances:
# under INLACompat those of R-INLA's APredictor rows (all rows of a model
# without a stack), as inlabru_line_weights computes them.
bru_line_weights(conf, compiled::CompiledModel, ::INLACompat) =
    inlabru_line_weights(compiled.n_apredictor > 0 ? conf.predictor_sd[1:compiled.n_apredictor] : conf.predictor_sd)
bru_line_weights(conf, compiled::CompiledModel, ::Numerics) = 1.0 ./ conf.predictor_sd .^ 2

"""
    inlabru_line_weights(sd)

The weights of an [`INLACompat`](@ref) inlabru fit's line search from the
posterior sds `sd` of the predictor's rows: with INLACompatGPL inlabru's
`sd^-2` (R's `^`), without it `1/sd²`.
"""
inlabru_line_weights(sd::AbstractVector) = inlabru_line_weights(gpl_backend(), sd)
inlabru_line_weights(::MITBackend, sd::AbstractVector) = 1.0 ./ sd .^ 2

# The start of a fit continued from `fit` (refit, `initial = fit`), as
# inlabru's iinla takes it: `fit`'s states with the last one repeated, its
# steps and track; the order of its last state; the mode its final run reports
# (under INLACompat R-INLA's mode\$theta, the best θ that run evaluated, and
# mode\$x, the latent mode; otherwise its θ mode); its final optimiser basis;
# its number of INLA runs; and its step timings and log.
function continuation(fit::INLAResult, bm::BruModel, numerics::Numerics)
    h = fit.iterations
    h === nothing && throw(ArgumentError("`initial` is a fit of bru (or of inla with effects), or latent values by label"))
    (component_labels(h.model) == component_labels(bm) && h.model.blocks == bm.blocks) ||
        throw(ArgumentError("`initial` is a fit of other components"))
    θ = numerics isa INLACompat ? fit.theta.best_θ : fit.theta.mode.θ
    return (states = [copy.(h.states); [copy(h.states[end])]], steps = copy(h.steps), track = copy(h.track),
            order = copy(h.order), θ = copy(θ), x = copy(fit.theta.latent_mode), basis = h.basis,
            before = length(h.states), timings = copy(h.timings), log = copy(h.log))
end

"""
    initial_state(model, initial)

The first linearisation point: zeros, or the values in `initial`, a `Dict` or
`NamedTuple` of latent vectors (or scalars, repeated) by component label.
"""
function initial_state(bm::BruModel, initial)
    u = zeros(nlatent(bm))
    initial === nothing && return u
    for (label, value) in pairs(initial)
        c = findfirst(==(String(label)), component_labels(bm))
        c === nothing && throw(ArgumentError("no component `$label`"))
        u[bm.blocks[c]] .= value
    end
    return u
end

"""
    bru(components, observations...; numerics = ExactNumerics(), max_iter, rel_tol = 0.1,
        fixed_point_tol, line_search = LineSearch(), initial = nothing, design = GridDesign(),
        cmin = -Inf, quantiles = (0.025, 0.5, 0.975), cdf = (), vb = nothing, dic = false, waic = false,
        cpo = false, po = false, gcpo = false, residuals = false, lincombs = nothing, selection = nothing,
        control_mode = nothing, verbose = 0)

Fit an inlabru model: [`Component`](@ref)s observed through one or more
observation models ([`observation`](@ref), [`observation`](@ref)), whose
predictors may be non-linear in the latent variables. Returns an
[`INLAResult`](@ref) whose `iterations` field holds the [`IterationHistory`](@ref).
This is the programmatic form of [`inla`](@ref)`(effects, observations...)`.

`initial` is the first linearisation point: latent values by component
label (a `Dict` or `NamedTuple`; zeros elsewhere), or a previous fit of the
same components, whose iterated INLA the fit continues
([`refit`](@ref)).

Additive predictors give a latent Gaussian model fitted by one INLA run.
Otherwise each predictor is linearised at a point `u₀` ([`linearise`](@ref))
and the linearised model is fitted by INLA (empirical Bayes, Gaussian, no VB
correction). The next point follows a line search ([`bru_line_search`](@ref))
from `u₀` towards the new joint mode. Under [`INLACompat`](@ref) iteration
stops as inlabru's does, when every latent and θ mode moves by less than
`rel_tol` posterior sds and the line search is inactive. Under
[`ExactNumerics`](@ref) it goes on to the iteration's fixed point: until the
modes and the linearisation point move by less than `fixed_point_tol`
posterior sds (default `1e-8`; `nothing` for inlabru's criterion), so that
the result does not depend on the path the line search takes; `max_iter`
(default 10 under INLACompat, 100 under ExactNumerics) bounds the runs.

A final run then gives the full posterior (`design`, VB correction,
criteria) of the last linearisation. Its θ-mode is held at the last θ̂
(R-INLA's `restart = FALSE`) under [`INLACompat`](@ref) with INLACompatGPL,
and re-optimised from it otherwise or when iteration did not converge. Under
`INLACompat` with INLACompatGPL the fit takes inlabru's own operations: its
stack, R's arithmetic, forward differences, line search and shrinking `h`
and tolerance (`INLACompatGPL.Inlabru`); without the companion it takes the
package's (exact derivatives, its line search, R-INLA's default settings)
with inlabru's stopping rule.

The criteria (`dic`, `waic`, `cpo`, `po`, `gcpo`, `residuals`), `quantiles`,
`cdf`, `lincombs` (linear combinations of the components' latent values, by
label, [`LinearCombinations`](@ref)) and `selection` (a joint posterior of
components' nodes) are those of [`inla`](@ref), computed by the final run;
`gcpo` is combined with the observation models' `control_gcpo`
([`bru_gcpo`](@ref), [`block_gcpo`](@ref)). `control_mode` is R-INLA's
`control.mode` for every INLA run, as inlabru passes it: `(theta = θ, fixed
= true)` fixes the hyperparameters (internal scale) at `θ`, for instance to
fit at prior draws, and `(theta = θ,)` starts the first run's search there.
`verbose` shows the fit's progress as inlabru's `bru_verbose` does (1: each
INLA run and the convergence check; 3: each step); [`iteration_log`](@ref)
keeps every message, and [`iteration_timings`](@ref) the times of the steps.
"""
bru(components::AbstractVector{Component}, observations::BruObservation...; kwargs...) =
    fit_dynamically(fit_bru, components, observations...; kwargs...)

function fit_bru(components::AbstractVector{Component}, observations::BruObservation...;
                 numerics::Numerics = ExactNumerics(), max_iter::Integer = bru_max_iter(numerics), rel_tol::Real = 0.1,
                 fixed_point_tol::Union{Nothing, Real} = bru_fixed_point_tol(numerics),
                 line_search::Union{Nothing, LineSearch} = LineSearch(),
                 initial = nothing, design::IntegrationDesign = GridDesign(), cmin::Real = -Inf,
                 quantiles = (0.025, 0.5, 0.975), cdf = (), vb = nothing, dic::Bool = false, waic::Bool = false,
                 cpo::Bool = false, po::Bool = false, gcpo = false, residuals::Bool = false, lincombs = nothing,
                 selection = nothing, control_mode::Union{Nothing, NamedTuple} = nothing, verbose::Integer = 0)
    options = (; max_iter, rel_tol, fixed_point_tol, line_search, design, cmin, quantiles, cdf, vb, dic, waic, cpo, po,
               gcpo, residuals, lincombs, selection, control_mode, verbose)
    fixed_theta, start_theta = bru_control_mode(control_mode)
    return with_fit_numerics(numerics) do
        continued = initial isa INLAResult
        timer = continued ? StepTimer(copy(initial.iterations.timings)) : step!(StepTimer(), "Preprocess", 0)
        log = continued ? copy(initial.iterations.log) : String[]
        message(level, text) = bru_message!(log, verbose, level, text)
        models = [for_numerics(o, numerics) for o in observations]
        bm = BruModel(collect(Component, components), models; numerics = numerics)
        runs = is_linear(bm, numerics) ? 1 : max_iter
        # A fresh start, or a previous fit's continuation (refit): its
        # INLA runs count on in inlabru's settings (`before`), and its first
        # run starts from that fit's final mode.
        before = continued ? length(initial.iterations.states) : 0
        step!(timer, "Preprocess", before + 1)
        message(3, "iinla: Start")
        start = continued ? continuation(initial, bm, numerics) :
                (states = [initial_state(bm, initial)], steps = Float64[],
                 track = @NamedTuple{mode::Vector{Float64}, sd::Vector{Float64}}[], order = Int[], θ = nothing,
                 x = nothing, basis = nothing, before = 0)
        states, steps, track = start.states, start.steps, start.track
        step!(timer, "Linearise", before + 1)
        message(3, "iinla: Evaluate predictor linearisation")
        lin = linearise(bm, states[end], numerics; order = start.order)
        final, converged = runs == 1, false
        θhat, xhat, basis = start.θ, start.x, start.basis
        θhat === nothing && (θhat = start_theta)
        previous_x, step = xhat === nothing ? zeros(nlatent(bm)) : copy(xhat), 1.0
        k = 0
        while true
            k += 1
            k > 1 && step!(timer, "Preprocess", before + k)
            if k >= runs && !final
                final = true
                message(1, "iinla: Maximum iterations reached, running final INLA integration.")
            end
            message(1, "iinla: Iteration $k [max: $runs]")
            x0 = nothing
            if xhat !== nothing
                x0 = previous_x .+ (xhat .- previous_x) .* step
                previous_x = xhat
            end
            message(3, "iinla: Construct inla stack")
            compiled = compiled_model(bm, lin, numerics)
            fixed_theta === nothing || (compiled = with_model(compiled, fix_hyperparameters(compiled.model, fixed_theta)))
            model = compiled.model
            x0 = bru_newton_start(model, x0, numerics)
            optimizer = bru_optimizer(numerics, before + k, basis)
            newton = bru_newton(numerics, before + k)
            step!(timer, "Run inla()", before + k)
            if final
                tp, final_basis = if converged && numerics isa INLACompat && inlabru_rules().hold_theta
                    mode, lp = theta_mode_at(model, θhat, numerics; cmin = cmin, x0 = x0, optimizer = optimizer,
                                             newton = newton)
                    (theta_posterior(lp, mode; design = design), nothing)
                else
                    θ0 = θhat === nothing ? initial_theta(model) : θhat
                    bru_theta_stage(model, numerics, design, cmin, θ0, x0, optimizer; newton = newton)
                end
                history = IterationHistory(bm, states, steps, track, converged, lin.order, final_basis, options,
                                           timer.rows, log)
                combinations = fixed_effect_lincombs(lincombs, compiled, (;))
                picked = selection === nothing ? nothing : selected_nodes(compiled, selection)
                picked === nothing || (combinations = selection_lincombs(combinations, compiled, picked))
                result = inla_result(compiled, tp; quantiles = quantiles, cdf = cdf, lincombs = combinations, vb = vb,
                                     dic = dic, waic = waic, cpo = cpo, po = po, gcpo = bru_gcpo(bm, gcpo),
                                     residuals = residuals, iterations = history)
                picked === nothing || (result = with_selection(result, picked))
                step!(timer, "Postprocess", before + k)
                message(3, "iinla: Computation completed")
                done!(timer)
                return result
            end
            tp, basis = bru_theta_stage(model, numerics, EmpiricalBayes(), cmin,
                                        θhat === nothing ? initial_theta(model) : θhat, x0, optimizer; newton = newton)
            step!(timer, "Postprocess", before + k)
            configuration = tp.configurations[1]
            conf = latent_configuration(model, configuration, Int[], spzeros(nlatent(model), 0))
            θhat, xhat = tp.mode.θ, bru_joint_mode(tp, configuration, numerics)
            push!(track, (mode = [xhat; θhat], sd = [conf.sd; bru_theta_sd(tp, numerics)]))
            u0 = states[end]
            searched = if runs > 1 && line_search !== nothing
                step!(timer, "Line search", before + k + 1)
                bru_line_search(bm, lin, u0, xhat, bru_line_weights(conf, compiled, numerics), line_search, numerics)
            else
                (state = xhat, step = 1.0, active = false)
            end
            u, step, active = searched.state, searched.step, searched.active
            push!(steps, step)
            step!(timer, "Linearise", before + k + 1)
            message(3, "iinla: Evaluate predictor linearisation")
            lin = linearise(bm, u, numerics; order = bru_state_order(bm, lin, searched, numerics))
            push!(states, u)
            if k > 1
                deviation = abs.(track[end - 1].mode .- track[end].mode) ./ track[end].sd
                done = if fixed_point_tol === nothing
                    message(1, "iinla: Max deviation from previous: $(round(100 * maximum(deviation; init = 0.0); sigdigits = 3))% " *
                               "of SD, and line search is $(active ? "active" : "inactive")\n" *
                               "       [stop if: < $(100 * rel_tol)% and line search inactive]")
                    all(deviation .< rel_tol) && !active
                else
                    moved = maximum(abs.(u .- u0) ./ conf.sd; init = 0.0)
                    message(1, "iinla: Max deviation from previous: $(round(maximum(deviation; init = 0.0); sigdigits = 3)) " *
                               "SD, linearisation point moved $(round(moved; sigdigits = 3)) SD\n" *
                               "       [stop if both: < $fixed_point_tol SD]")
                    maximum(deviation; init = 0.0) < fixed_point_tol && moved < fixed_point_tol
                end
                if done
                    final, converged = true, true
                    held = numerics isa INLACompat && inlabru_rules().hold_theta
                    message(1, "iinla: Convergence criterion met.\n       Running final INLA integration step" *
                               (held ? " with known theta mode." : "."))
                end
            end
        end
    end
end

# R-INLA's control.mode for a bru fit: the hyperparameters fixed, if any, and
# where the first run's search starts.
function bru_control_mode(control::Union{Nothing, NamedTuple})
    control === nothing && return nothing, nothing
    unknown = setdiff(keys(control), (:theta, :fixed))
    isempty(unknown) || throw(ArgumentError("bru's control_mode takes `theta` and `fixed`, not " * join(unknown, ", ")))
    haskey(control, :theta) || throw(ArgumentError("bru's control_mode needs `theta`"))
    θ = Float64.(collect(control.theta))
    return Bool(get(control, :fixed, false)) ? (θ, nothing) : (nothing, θ)
end

# `refit` of a fit of bru (src/frontend/api_names.jl): its iterated INLA continued.
function bru_refit(fit::INLAResult; kwargs...)
    h = fit.iterations
    h === nothing && throw(ArgumentError("refit continues a fit of bru (or of inla with effects)"))
    options = merge(h.options, (; numerics = fit.theta.numerics), values(kwargs))
    return fit_dynamically(bru, h.model.components, h.model.observations...; options..., initial = fit)
end
