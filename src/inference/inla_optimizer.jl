# R-INLA's θ optimiser, ported for INLACompat parity: a memoryless
# BFGS (Nocedal & Wright, *Numerical Optimization*, §7.2) with a line search
# (inla_linesearch.jl), finite-difference gradients along a rotating "smart"
# basis of recent steps, R-INLA's two-part schedule, and its Hessian along
# the same basis with the "stupid search". The arithmetic is that of R-INLA's
# reference build: GMRFLib's loops with the products fused into the sums they
# feed. The iteration itself (GSL's vector_bfgs2 and its line search, as
# R-INLA modified them) and GSL's SVD come from INLACompatGPL under
# INLACompat (`bfgs_start`, `golub_reinsch_svd`), so that with R-INLA's
# values of log π̃(θ | y) the path, the Hessian and the skewness scales agree
# with R-INLA's bit for bit; without it, and under ExactNumerics, the
# package's own memoryless BFGS and LAPACK's SVD take their place.
# Docs: docs/src/guide/numerics.md.

"""
    INLAOptimizer(; tolerance = 0.005, step = 0.005, restarts = 0, smart = true,
                  use_directions = true, directions = nothing, max_iterations = 1000,
                  stupid_search_factor = 1.05, tolerance_f = nothing, tolerance_g = nothing,
                  tolerance_x = nothing, forward_gradient = false, forward_hessian = false,
                  force_diagonal = false, stupid_search = true, stupid_search_max_iter = 1000,
                  stupid_search_step = (optimizer, h, failures) -> h * optimizer.stupid_search_factor^failures,
                  parallel_linesearch = false)
    INLAOptimizer(control::ControlINLA)

R-INLA's θ optimiser and Hessian, reproduced for parity; the default under
[`INLACompat`](@ref), with the settings of a fit's `control.inla`
([`ControlINLA`](@ref)). With it, differences from R-INLA in `θ*`, the
Hessian and the basin reached in multimodal posteriors come from
`log π̃(θ | y)` alone, not from the optimiser.

* `tolerance`, `step`, `restarts`: `control.inla\$tolerance`, `\$h` and
  `\$restart`; runs stop when the gradient norm is below `tolerance_g`, or
  the best point moves less than `tolerance_x` (RMS) or improves by less
  than `tolerance_f`, by default `tolerance`, `0.2 tolerance` and
  `0.4 tolerance`.
* `smart`: `optimise.strategy = "smart"`, a first run with forward
  differences and 5× looser tolerances, then `max(1, restarts)` runs with
  central differences. Otherwise (`"plain"`) the first run is also 5× looser,
  then `restarts` runs follow, all with forward differences if
  `forward_gradient` (`num.gradient = "forward"`) and central ones if not.
* `use_directions`: differentiate along the orthonormalised recent steps
  rather than the coordinate axes; the Hessian uses the same basis.
  `directions` (R-INLA's `use.directions` matrix, e.g. the final basis of
  an earlier run) starts the basis instead of the identity.
* `forward_hessian` (`num.hessian = "forward"`, with `smart = false`): the
  Hessian's off-diagonal terms by forward differences; its diagonal is
  always central. `force_diagonal`: no off-diagonal terms (in the basis).
* `stupid_search`, `stupid_search_factor`, `stupid_search_max_iter`: when a
  stencil point beats the mode, the mode moves there and the Hessian is taken
  again, its step multiplied by `stupid_search_factor` each time (R-INLA's
  "stupid search"), at most `stupid_search_max_iter` times; then, or without
  the search, the whole stencil is taken once around the best point. R-INLA
  grows the step only once and never stops (unless
  `stupid_search_max_iter ≤ 1`), as its count of attempts stays at one; a
  bug. `stupid_search_step(optimizer, h, failures)` gives the step after
  `failures` attempts, `h·stupid_search_factor^failures`.
* `parallel_linesearch` (`control.inla\$parallel.linesearch`): the runs'
  line searches section their bracket in one go, by a robust quadratic fit
  to `f` at 8 points over it ([`parallel_sectioning`](@ref
  IntegratedNestedLaplaceApproximation.parallel_sectioning)), and one more
  run without it follows the last (R-INLA's bfgs4.c). Without INLACompatGPL
  the package's own line search takes its place; the last run remains.

The optimiser is a memoryless BFGS on `f = -log π̃(θ | y)`, whose result is
the best point evaluated: under [`INLACompat`](@ref) with INLACompatGPL,
GSL's `vector_bfgs2` with its line search as R-INLA modified them, bit for
bit; otherwise the package's own (see
[`bfgs_start`](@ref IntegratedNestedLaplaceApproximation.bfgs_start)).
Where a line search stalls, its step is the minimum of a robust quadratic
fit to the values and slopes seen, or the best point tried when the fit has
no minimum; R-INLA takes a concave fit's maximum, a bug that the package
and R-INLA with the fixes do not have (fix/120-robust-line-minimum-concave).
"""
Base.@kwdef struct INLAOptimizer
    tolerance::Float64 = 0.005
    step::Float64 = 0.005
    restarts::Int = 0
    smart::Bool = true
    use_directions::Bool = true
    directions::Union{Nothing, Matrix{Float64}} = nothing
    max_iterations::Int = 1000
    stupid_search_factor::Float64 = 1.05
    tolerance_f::Union{Nothing, Float64} = nothing
    tolerance_g::Union{Nothing, Float64} = nothing
    tolerance_x::Union{Nothing, Float64} = nothing
    forward_gradient::Bool = false
    forward_hessian::Bool = false
    force_diagonal::Bool = false
    stupid_search::Bool = true
    stupid_search_max_iter::Int = 1000
    stupid_search_step::Function = geometric_search_step
    parallel_linesearch::Bool = false
end

INLAOptimizer(c::ControlINLA) =
    INLAOptimizer(; tolerance = c.tolerance, step = c.h, restarts = c.restart, smart = c.smart,
                  use_directions = c.use_directions, directions = c.directions,
                  stupid_search_factor = c.stupid_search_factor, tolerance_f = c.tolerance_f,
                  tolerance_g = c.tolerance_g, tolerance_x = c.tolerance_x, forward_gradient = c.forward_gradient,
                  forward_hessian = c.forward_hessian, force_diagonal = c.force_diagonal,
                  stupid_search = c.stupid_search, stupid_search_max_iter = c.stupid_search_max_iter,
                  parallel_linesearch = c.parallel_linesearch)

# R writes these to Model.ini with 7 significant digits.
stopping_tolerances(o::INLAOptimizer) =
    (g = something(o.tolerance_g, o.tolerance), f = something(o.tolerance_f, round(0.4 * o.tolerance; sigdigits = 7)),
     x = something(o.tolerance_x, round(0.2 * o.tolerance; sigdigits = 7)))

"""
    INLAObjective(lp)

`f(θ) = -log π̃(θ | y)` as R-INLA's optimiser sees it. Every evaluation starts
Newton's method from the latent mode of the best point so far and may become
the new best point ([`LogPosterior`](@ref)). It also records the last point
evaluated (where the next optimiser run starts); `trace` is the log
posterior's list of improvements of the best point (R-INLA's `opt.trace`).
"""
mutable struct INLAObjective{L <: LogPosterior}
    lp::L
    evaluations::Int
    last_θ::Vector{Float64}
    trace::Vector{@NamedTuple{evaluation::Int, f::Float64, θ::Vector{Float64}}}
end

INLAObjective(lp::LogPosterior) = INLAObjective(lp, 0, Float64[], lp.trace)

best_f(o::INLAObjective) = -o.lp.best_value
best_θ(o::INLAObjective) = o.lp.best_θ

# The Laplace approximation at θ, Newton's method started from `x0`, or
# `nothing` if it fails.
function evaluate!(o::INLAObjective, θ::AbstractVector; x0 = o.lp.best_mode)
    o.evaluations += 1
    o.last_θ = Vector{Float64}(θ)
    result = nothing
    if all(isfinite, θ)
        try
            result = o.lp(θ; x0 = x0)
        catch err
            err isa Union{PosDefException, ErrorException, DomainError} || rethrow()
        end
    end
    return result
end

(o::INLAObjective)(θ::AbstractVector) = (r = evaluate!(o, θ); r === nothing ? Inf : -r.log_posterior)

# The Laplace approximation at θ where it is needed (the mode, a point of the
# Hessian's stencil): where it fails, R-INLA's program stops, and so does
# this, with an error that names the point and its `context`.
function required_evaluation!(o::INLAObjective, θ::AbstractVector, context::AbstractString)
    r = evaluate!(o, θ)
    r === nothing && error("the Laplace approximation failed at θ = $θ, $context, where R-INLA's program stops too")
    return r
end

# `f` at the points `θs` in turn, as R-INLA evaluates a set of points
# (GMRFLib_opt_f_omp, one thread): Newton's method starts from the best
# point's latent mode for the first and from the previous point's for the
# others.
function evaluate_points!(o::INLAObjective, θs::AbstractVector)
    f = zeros(length(θs))
    for (k, θ) in enumerate(θs)
        r = k == 1 ? evaluate!(o, θ) : evaluate!(o, θ; x0 = o.lp.store)
        f[k] = r === nothing ? Inf : -r.log_posterior
    end
    return f
end

"""
    SmartDirections(m)

R-INLA's basis for directional finite differences. `steps` holds the `m` most
recent optimiser steps (newest first), `basis` their orthonormalisation `A`,
and `gradient_map` the pseudo-inverse `(Aᵀ)⁺`, which maps the directional
derivatives `Aᵀ∇f` back to `∇f`. It starts as a near-identity matrix with unit
columns and, as in R-INLA, with `(Aᵀ)⁺ = A` uninverted.
"""
mutable struct SmartDirections
    steps::Matrix{Float64}
    basis::Matrix{Float64}
    gradient_map::Matrix{Float64}
end

function SmartDirections(m::Integer)
    ε = GSL_ROOT3_DBL_EPSILON
    steps = fill(ε, m, m)
    steps[diagind(steps)] .= sqrt(max(ε, fma(-(m - 1), ε * ε, 1.0)))
    return SmartDirections(steps, copy(steps), copy(steps))
end

# The start of the basis: `directions` as given (R-INLA's use.directions
# matrix; uninverted, as it is orthonormal), if it has the right size.
function SmartDirections(m::Integer, directions::Union{Nothing, AbstractMatrix})
    (directions === nothing || size(directions) != (m, m)) && return SmartDirections(m)
    steps = Matrix{Float64}(directions)
    return SmartDirections(steps, copy(steps), copy(steps))
end

direction(d::SmartDirections, j, m) = d.basis[:, j]
direction(::Nothing, j, m) = (e = zeros(m); e[j] = 1.0; e)

# θ + h a, each coordinate in one fused multiply-add (GMRFLib_opt_dir_step).
step_along(θ::AbstractVector, a::AbstractVector, h::Real) = fma.(h, a, θ)

# (Aᵀ)⁺ D with each product added in turn (GMRFLib_opt_dir_transform_gradient).
function to_gradient(d::SmartDirections, D::AbstractVector)
    T = d.gradient_map
    g = zeros(length(D))
    for i in eachindex(g), j in eachindex(D)
        g[i] = fma(T[i, j], D[j], g[i])
    end
    return g
end
to_gradient(::Nothing, D) = D

# Shift a new step into the basis (unless it is exactly zero) and rebuild it.
function record_step!(d::SmartDirections, step::AbstractVector, numerics::Numerics)
    m = length(step)
    if m == 1
        d.steps[1, 1] = 1.0
    elseif sum(abs2, step) != 0
        d.steps = hcat(step, d.steps[:, 1:(m - 1)])
    end
    d.basis = modified_gram_schmidt(d.steps)
    d.gradient_map = pseudo_inverse(Matrix(d.basis'), GSL_SQRT_DBL_EPSILON, numerics)
    return d
end

record_step!(::Nothing, step, numerics) = nothing

"""
    modified_gram_schmidt(A)

Orthonormalise the columns of `A` in order, each signed so that its largest
entry (in absolute value, the first on ties) is positive.
"""
function modified_gram_schmidt(A::AbstractMatrix)
    Q = Matrix{Float64}(A)
    for i in axes(Q, 2)
        q = view(Q, :, i)
        r, largest = 0.0, 0.0
        for x in q
            r = fma(x, x, r)
            abs(x) > abs(largest) && (largest = x)
        end
        largest < 0 && (q .= .-q)
        q ./= sqrt(r)
        for j in (i + 1):size(Q, 2)
            qj = view(Q, :, j)
            r = 0.0
            for k in eachindex(q)
                r = fma(q[k], qj[k], r)
            end
            qj .= fma.(-r, q, qj)
        end
    end
    return Q
end

# The pseudo-inverse V S⁺ Uᵀ of a square matrix by its SVD, dropping singular
# values below tol times the largest, as GMRFLib_gsl_ginv computes it.
function pseudo_inverse(A::AbstractMatrix, tol::Real, numerics::Numerics)
    U, S, V = golub_reinsch_svd(A, numerics)
    inverse = Diagonal([s < tol * S[1] ? 0.0 : 1.0 / s for s in S])
    return fused_gemm_nn(V, fused_gemm_nt(Matrix(inverse), U))
end

"""
    directional_gradient(objective, θ, directions, h; forward)

R-INLA's finite-difference gradient of `f` at `θ` along the columns `a_j` of
the smart basis (or the coordinate axes when `directions === nothing`),
mapped back by `(Aᵀ)⁺`, together with `f(θ)`. Forward differences evaluate
`θ + h a_1, …, θ + h a_m` and then `θ`. Central differences evaluate
`θ + h a_1, …, θ + h a_m, θ - h a_1, …, θ - h a_m` and estimate `f(θ)` by the
mean of all of them (biased by O(h²)).
"""
function directional_gradient(o::INLAObjective, θ::AbstractVector, d, h::Real; forward::Bool)
    m = length(θ)
    fplus = [o(step_along(θ, direction(d, j, m), h)) for j in 1:m]
    if forward
        f0 = o(θ)
        D = (fplus .- f0) ./ h
    else
        fminus = [o(step_along(θ, direction(d, j, m), -h)) for j in 1:m]
        D = (fplus .- fminus) ./ (2h)
        f0 = foldl(+, (fplus .+ fminus) ./ 2) / m
    end
    return (to_gradient(d, D), f0)
end

"""
    bfgs_start(backend, value, gradient, value_and_gradient, x, constants, fallback; sectioning = nothing)
        -> (state, f, g)
    bfgs_step!(backend, state, x, f0) -> (status, f, g)

The iteration of R-INLA's optimiser, a memoryless BFGS method from `x` along
steepest descent. `bfgs_start` evaluates `f(x)` and `∇f(x)`; each
`bfgs_step!` searches along the current direction from the trial step
`min(1, 2Δf/(-φ'(0)))` (1 before the first decrease), where `Δf` is the
last decrease from the reference value `f0` (R-INLA passes the best value so
far), writes the new point into `x`, and updates the direction. The status
is `:no_progress` (and nothing moves) when the direction or the gradient
vanishes. `fallback(α, φ, αd, φd)` picks a step when the line search
stalls (R-INLA's `robust_line_minimum`). With `sectioning(a, b, αd, φd, x, p)`
(R-INLA's parallel line search), the line search from `x` along `p` ends
there when its bracketing has found the bracket `[a, b]` but no step,
with the slopes `φd` at `αd` seen; the package's own iteration has no such
phase and ignores it.

Under [`INLACompat`](@ref) with INLACompatGPL (`GPLBackend`), GSL's
`vector_bfgs2` with its line search as R-INLA modified them (bfgs3.c), so
that the optimiser's path is R-INLA's bit for bit; otherwise
(`MITBackend`), [`MemorylessBFGS`](@ref IntegratedNestedLaplaceApproximation.MemorylessBFGS).
"""
function bfgs_start end
function bfgs_step! end

# The backend of the iteration: INLACompat's hooks, the package's own otherwise.
bfgs_backend(numerics::INLACompat) = gpl_backend(numerics)
bfgs_backend(::Numerics) = MITBackend()

"""
    MemorylessBFGS

The memoryless BFGS method (Nocedal & Wright, *Numerical Optimization*, 2nd
ed., §7.2): each search direction is `-H g` scaled to unit length, where `H`
is the BFGS update (eq. 6.17) of the identity by the last step `s` and the
change of gradient `y` alone,
`H = (I - ρ s yᵀ)(I - ρ y sᵀ) + ρ s sᵀ`, `ρ = 1/yᵀs` (steepest descent where
`yᵀs ≤ 0`), and the step along it satisfies the strong Wolfe conditions
([`strong_wolfe_search`](@ref IntegratedNestedLaplaceApproximation.strong_wolfe_search)).
The package's implementation of the iteration R-INLA takes from GSL (see
[`bfgs_start`](@ref IntegratedNestedLaplaceApproximation.bfgs_start)).
"""
mutable struct MemorylessBFGS{F, G, FG, R}
    value::F
    gradient::G
    value_and_gradient::FG
    x::Vector{Float64}
    f::Float64
    g::Vector{Float64}
    p::Vector{Float64}
    decrease::Float64
    constants::LineSearchConstants
    fallback::R
end

function MemorylessBFGS(value, gradient, value_and_gradient, x::AbstractVector, constants::LineSearchConstants,
                        fallback)
    f, g = value_and_gradient(x)
    g = Vector{Float64}(g)
    p = -g ./ norm(g)
    state = MemorylessBFGS(value, gradient, value_and_gradient, Vector{Float64}(x), Float64(f), copy(g), p, NaN,
                           constants, fallback)
    return (state, Float64(f), copy(g))
end

function memoryless_bfgs_step!(s::MemorylessBFGS, x::Vector{Float64}, f0::Float64)
    slope = dot(s.p, s.g)
    (norm(s.g) == 0 || !(slope < 0)) && return (:no_progress, f0, nothing)
    α1 = s.decrease < 0 ? min(1.0, 2.0 * max(-s.decrease, 10 * eps() * abs(f0)) / -slope) : 1.0
    φ = LineValues(s.value, s.gradient, s.value_and_gradient, s.x, s.p, s.f, s.g)
    α = strong_wolfe_search(φ, s.constants, α1, s.fallback)
    f, g = line_value(φ, α), line_gradient(φ, α)
    x .= point(φ, α)
    step, change = x .- s.x, g .- s.g
    curvature = dot(change, step)
    direction = if curvature > 0
        ρ = 1 / curvature
        sg, yg = dot(step, g), dot(change, g)
        # H g with H the BFGS update of the identity by (step, change).
        g .- (ρ * sg) .* change .+ (ρ * (ρ * dot(change, change) * sg + sg - yg)) .* step
    else
        copy(g)
    end
    dot(direction, g) > 0 || (direction = copy(g))
    s.p .= -direction ./ norm(direction)
    s.decrease = f - f0
    s.x .= x
    s.f, s.g = f, copy(g)
    return (:success, f, copy(g))
end

bfgs_start(::MITBackend, value, gradient, value_and_gradient, x::AbstractVector, constants::LineSearchConstants,
           fallback; sectioning = nothing) = MemorylessBFGS(value, gradient, value_and_gradient, x, constants, fallback)
bfgs_step!(::MITBackend, s::MemorylessBFGS, x::Vector{Float64}, f0::Float64) = memoryless_bfgs_step!(s, x, f0)

"""
    optimizer_run!(objective, directions, θ0, optimizer; part, forward, tolerances)

One run of R-INLA's optimiser (`GMRFLib_gsl_optimize`) from `θ0`, returning
`:success` or `:no_progress`. It iterates at least twice, and stops when the
gradient norm, or the move or improvement of the best point, falls below
`tolerances`. After every iteration the smart basis takes the step from the
previous best point, and the reference point and value become the best ones;
the BFGS state itself continues from the last iterate. `part` 1 (the first
smart run) uses the line-search constants `τ1 = 4.5`, `τ2 = 0.1`. With
`parallel`, the line searches section their brackets by
[`parallel_sectioning`](@ref IntegratedNestedLaplaceApproximation.parallel_sectioning)
(R-INLA's bfgs4 rather than bfgs3).
"""
function optimizer_run!(o::INLAObjective, d, θ0::AbstractVector, opt::INLAOptimizer; part::Integer,
                        forward::Bool, tolerances, parallel::Bool = false)
    m = length(θ0)
    h = opt.step
    value(x) = o(x)
    gradient(x) = first(directional_gradient(o, x, d, h; forward = forward))
    value_and_gradient(x) = reverse(directional_gradient(o, x, d, h; forward = forward))
    numerics = o.lp.numerics
    constants = part <= 1 ? LineSearchConstants(; τ1 = 4.5, τ2 = 0.10) : LineSearchConstants()
    fallback(α, φ, αd, φd) = robust_line_minimum(α, φ, αd, φd, numerics)
    sectioning = parallel ?
                 (a, b, αd, φd, x, p) -> parallel_sectioning(θs -> evaluate_points!(o, θs), a, b, αd, φd, x, p, numerics) :
                 nothing
    backend = bfgs_backend(numerics)
    state, f, g = bfgs_start(backend, value, gradient, value_and_gradient, θ0, constants, fallback; sectioning)
    isempty(best_θ(o)) && m > 0 && throw(no_theta_evaluated(θ0))
    x = Vector{Float64}(θ0)
    x_previous = copy(x)
    f_best_previous, θ_best_previous = best_f(o), copy(best_θ(o))
    status = :success
    iteration = 0
    while true
        iteration += 1
        status, f_new, g_new = bfgs_step!(backend, state, x, f)
        if status === :success
            f, g = f_new, g_new
        end
        small_gradient = scaled_norm2(g) < tolerances.g
        f_best, θ_best = best_f(o), copy(best_θ(o))
        move = 0.0
        for (a, b) in zip(θ_best_previous, θ_best)
            move = fma(a - b, a - b, move)
        end
        small_move = sqrt(move / m) < tolerances.x
        small_change = abs(f_best_previous - f_best) < tolerances.f
        f_best_previous, θ_best_previous = f_best, θ_best
        record_step!(d, x .- x_previous, numerics)
        x .= θ_best
        f = f_best
        x_previous .= θ_best
        stop = small_gradient || small_move || small_change || status !== :success ||
               iteration >= opt.max_iterations
        (iteration <= 1 || !stop) || break
    end
    return status
end

"""
    inla_optimize!(objective, θ0, optimizer)

R-INLA's schedule of optimiser runs from `θ0` (each run starting where the
previous one evaluated last, and repeated once if it made no progress), and
with `parallel_linesearch` one more run without it (not repeated).
Returns the smart basis (or `nothing`); the mode is `best_θ(objective)`.
"""
function inla_optimize!(o::INLAObjective, θ0::AbstractVector, opt::INLAOptimizer)
    d = opt.use_directions ? SmartDirections(length(θ0), opt.directions) : nothing
    tolerances = stopping_tolerances(opt)
    parallel = opt.parallel_linesearch
    function run!(θstart; part, forward, tolerances)
        status = optimizer_run!(o, d, θstart, opt; part, forward, tolerances, parallel)
        status === :no_progress && optimizer_run!(o, d, o.last_θ, opt; part, forward, tolerances, parallel)
        return
    end
    run!(θ0; part = 1, forward = opt.smart || opt.forward_gradient, tolerances = map(t -> 5.0 * t, tolerances))
    for _ in 1:(opt.smart ? max(1, opt.restarts) : opt.restarts)
        run!(o.last_θ; part = opt.smart ? 2 : 1, forward = !opt.smart && opt.forward_gradient, tolerances = tolerances)
    end
    parallel && optimizer_run!(o, d, o.last_θ, opt; part = opt.smart ? 2 : 1,
                               forward = !opt.smart && opt.forward_gradient, tolerances = tolerances)
    return d
end

# Knuth's relative comparison (The Art of Computer Programming, vol. 2,
# §4.2.2), as R-INLA calls it through gsl_fcmp(a, b, ε) == 0: equal to within
# ε relative to the larger exponent.
function gsl_approx_equal(a::Float64, b::Float64, ε::Float64 = eps())
    _, e = frexp(abs(a) > abs(b) ? a : b)
    return abs(a - b) <= ldexp(ε, e)
end

"""
    inla_hessian!(objective, directions, optimizer; restart = true)

R-INLA's Hessian of `f = -log π̃(θ | y)` at the best point: central
differences with step `√h` along the smart basis (the centre first, then
`+h a_j`, `-h a_j`, then the cross terms), mapped back by `(Aᵀ)⁺`. If a
stencil point beats the centre, the mode moves there and the Hessian is
recomputed with the step enlarged by `stupid_search_factor` each time
(R-INLA's "stupid search"), at most `stupid_search_max_iter` times. Returns
the (SPD-repaired) Hessian and whether the mode moved.

With `restart = false` (R-INLA's `control.mode(restart = FALSE)`), without
the stupid search, or when it gives up, the whole stencil is taken around
the best point once, and the points that beat it only become the best
point. R-INLA grows the step only once, and never gives up when
`stupid_search_max_iter > 1`, because its count of attempts stops at one
(approx-inference.c, since 2023); a bug.
"""
function inla_hessian!(o::INLAObjective, d, opt::INLAOptimizer; restart::Bool = true)
    h = sqrt(opt.step)
    (restart && opt.stupid_search) || return (hessian_attempt!(o, d, h, opt; search = false), false)
    attempts = max(1, opt.stupid_search_max_iter)
    for attempt in 1:attempts
        H = hessian_attempt!(o, d, opt.stupid_search_step(opt, h, attempt - 1), opt)
        H === nothing || return (H, attempt > 1)
    end
    @warn "The mode of log π̃(θ | y) moved in each of the stupid search's $attempts attempts; " *
          "the Hessian is taken at the best point found"
    return (hessian_attempt!(o, d, opt.stupid_search_step(opt, h, attempts - 1), opt; search = false), true)
end

# The Hessian's step after `failures` attempts in which the mode moved
# (an INLAOptimizer's `stupid_search_step`).
geometric_search_step(opt, h::Float64, failures::Integer) = h * opt.stupid_search_factor^failures

# One stencil (GMRFLib_opt_estimate_hessian); `nothing` if the mode moved
# (only with `search`, R-INLA's early stop and stupid search).
function hessian_attempt!(o::INLAObjective, d, h::Float64, opt::INLAOptimizer = INLAOptimizer(); search::Bool = true)
    θ = copy(best_θ(o))
    m = length(θ)
    context = "a point of the finite-difference Hessian of log π̃(θ | y) at θ = $θ"
    f0 = -required_evaluation!(o, θ, "the centre of the finite-difference Hessian of log π̃(θ | y)").log_posterior
    fplus, fminus = fill(NaN, m), fill(NaN, m)
    for (sgn, f) in ((1, fplus), (-1, fminus)), j in 1:m
        point = step_along(θ, direction(d, j, m), sgn * h)
        r = required_evaluation!(o, point, context)
        f[j] = -r.log_posterior
        if search && f0 > f[j]
            # Early stop: restart from this point, even if the best point so
            # far is better (R-INLA cannot reproduce it then).
            if f[j] != best_f(o)
                o.lp.best_value, o.lp.best_θ, o.lp.best_mode = -f[j], point, copy(r.mode)
            end
            return nothing
        end
    end
    Hd = zeros(m, m)
    for j in 1:m
        Hd[j, j] = (fma(-2.0, f0, fplus[j]) + fminus[j]) / (h * h)
    end
    f_best = best_f(o)
    # R-INLA's smart strategy takes the Hessian by central differences.
    forward = opt.forward_hessian && !opt.smart
    pairs = opt.force_diagonal ? Tuple{Int, Int}[] : [(i, j) for i in 1:m for j in (i + 1):m]
    for (i, j) in pairs
        ai, aj = direction(d, i, m), direction(d, j, m)
        at(si, sj) = -required_evaluation!(o, step_along(step_along(θ, ai, si * h), aj, sj * h), context).log_posterior
        Hd[i, j] = Hd[j, i] = if forward
            (((at(1, 1) - fplus[i]) - fplus[j]) + f0) / (h * h)
        else
            f11, fm11, f1m1, fm1m1 = at(1, 1), at(-1, 1), at(1, -1), at(-1, -1)
            (f11 - fm11 - f1m1 + fm1m1) / 4.0 / (h * h)
        end
    end
    search && !gsl_approx_equal(f_best, best_f(o)) && return nothing
    return spd_matrix(from_directions(d, Hd); numerics = o.lp.numerics)
end

# T Hd Tᵀ with T = (Aᵀ)⁺, each product added in turn
# (GMRFLib_opt_dir_transform_hessian).
from_directions(::Nothing, Hd::AbstractMatrix) = Hd
function from_directions(d::SmartDirections, Hd::AbstractMatrix)
    T = d.gradient_map
    m = size(Hd, 1)
    H = zeros(m, m)
    for i in 1:m, j in i:m
        t = 0.0
        for k in 1:m, l in 1:m
            t = fma(T[i, k] * Hd[k, l], T[j, l], t)
        end
        H[i, j] = H[j, i] = t
    end
    return H
end

"""
    inla_theta_mode!(lp, θ0, optimizer::INLAOptimizer)

R-INLA's mode search for `θ`: the optimiser schedule from `θ0`, the Hessian
along the final smart basis (with the stupid search) and the skewness
scales. Returns the [`ThetaMode`](@ref), the [`INLAObjective`](@ref) (with
the trace of improvements) and the smart basis.
"""
function inla_theta_mode!(lp::LogPosterior, θ0::AbstractVector, opt::INLAOptimizer)
    o = INLAObjective(lp)
    if isempty(θ0)
        f = o(θ0)
        return (mode = ThetaMode(Float64[], -f, Float64[], zeros(0, 0), Float64[], Float64[]), objective = o,
                directions = nothing)
    end
    d = inla_optimize!(o, θ0, opt)
    lp.directions = d === nothing ? nothing : copy(d.basis)
    H, moved = inla_hessian!(o, d, opt)
    θ = copy(best_θ(o))
    # R-INLA leaves the best mode in its store after the Hessian; the
    # skewness scales and the design start from there.
    lp.store = lp.best_mode === nothing ? nothing : copy(lp.best_mode)
    ℓ = moved ? required_evaluation!(o, θ, "the mode that the Hessian's search moved to").log_posterior : -best_f(o)
    mode = ThetaMode(θ, ℓ, H; lp.numerics)
    σplus, σminus = skewness_scales(lp, mode)
    return (mode = moved_to_best(lp, with_skewness(mode, σplus, σminus)), objective = o, directions = d)
end

# SET_MODE after the skewness scales (GMRFLib_ai_INLA): a point of their
# search that beats the mode becomes the mode, with the Hessian, the scales
# and the value of log π̃ (R-INLA's mode$log.posterior.mode) of the old one.
# The design then starts from the store the skewness points leave.
function moved_to_best(lp::LogPosterior, m::ThetaMode)
    lp.best_θ == m.θ && return m
    return ThetaMode(copy(lp.best_θ), m.log_posterior, m.scales, m.directions, m.σplus, m.σminus, m.sqrt_eigenvalues,
                     m.covariance, m.eigenvalues)
end
