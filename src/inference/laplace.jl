"""
    LaplaceResult

The Gaussian approximation of `π(x | θ, y)` and the Laplace approximation of
`log π(θ | y)` at one `θ`, from [`laplace`](@ref).

* `mode`: the mode `x̂` (it satisfies the constraints);
* `gaussian`: the [`ConditionedGaussian`](@ref) with the precision
  `Q̃ = Q_p + Aᵀ diag(c) A` from the last expansion point, which equals the
  mode to within the tolerance, or `nothing` under `INLACompat` when only
  R-INLA's factorisation succeeds (see [`laplace_gaussian`](@ref));
* `prior_precision`: `Q_p(θ)`;
* `log_posterior`: `log π̃(θ | y)` up to a constant independent of `θ`;
* `iterations`: Newton iterations used;
* `compat`: the TAUCS engine's approximation (INLACompat), or `nothing`.
"""
struct LaplaceResult
    θ::Vector{Float64}
    mode::Vector{Float64}
    gaussian::Union{Nothing, ConditionedGaussian}
    prior_precision::SparseMatrixCSC{Float64, Int}
    log_posterior::Float64
    iterations::Int
    compat::Union{Nothing, GMRFLibApproximation}
end

LaplaceResult(θ, mode, gaussian, prior_precision, log_posterior, iterations) =
    LaplaceResult(θ, mode, gaussian, prior_precision, log_posterior, iterations, nothing)

"""
    laplace_gaussian(r::LaplaceResult)

The Gaussian approximation of `r` as a factorised precision, for the uses
that need one (the latent marginals under `ExactNumerics`, posterior samples,
GCPO). Under `INLACompat` R-INLA's factorisation (TAUCS, in its ordering)
can succeed where CHOLMOD's does not, on a numerically singular precision
(an improper posterior, such as an intrinsic term without constraints
alongside an intercept): the fit is then R-INLA's, with R-INLA's tiny pivots,
and these uses throw an `ArgumentError`.
"""
function laplace_gaussian(r::LaplaceResult)
    r.gaussian === nothing && throw(ArgumentError("the precision of the Gaussian approximation at θ = $(r.θ) is " *
                                                  "numerically singular (is the posterior improper?)"))
    return r.gaussian
end

"""
    default_tolerance(numerics)

Convergence tolerance on the root-mean-square Newton step. R-INLA uses
`tolerance.step = 2.5e-6`. Exact numerics iterate further (to 1e-9), one
extra Newton step at most because convergence is quadratic.
"""
default_tolerance(::ExactNumerics) = 1e-9
default_tolerance(::INLACompat) = 2.5e-6

# R-INLA's "Gaussian data" (inla-parse.c): gaussian, stdgaussian, agaussian and
# ggaussian observations with the identity link (see gaussian_identity).
is_gaussian_identity(b::ObservationBlock) = gaussian_identity(b.likelihood)

# R-INLA differentiates all-Gaussian models with step 1, exact for quadratics
# (with control.inla's stencil).
function newton_derivative_method(model::LatentGaussianModel, numerics::Numerics, control::ControlINLA = ControlINLA())
    method = derivative_method(numerics, control)
    if method isa FiniteDifferenceDerivatives && gaussian_data(model)
        return FiniteDifferenceDerivatives(method, 1.0)
    end
    return method
end

"""
    laplace(model, θ; numerics = ExactNumerics(), x0 = nothing, cmin = -Inf,
            tolerance = default_tolerance(numerics), max_iterations = 25,
            step_factor = x0 === nothing ? 0.1 : 1.0, control = ControlINLA())

Find the mode of `π(x | θ, y)` by Newton iterations on the constrained
Gaussian Markov random field, and return the Gaussian and Laplace
approximations as a [`LaplaceResult`](@ref).

Each iteration expands every log-likelihood term to second order around the
current predictor (see [`expansion`](@ref)). It then solves for the mode `x̂`
of the resulting Gaussian under the constraints, and moves
`x ← x + s(x̂ - x)` with step `s = min(1, k·step_factor)` at iteration `k`.
Iteration stops when the root-mean-square change is below `tolerance`, or
at the rounding floor, where the changes no longer shrink
([`rounding_floor`](@ref): one rule in both numerics, R-INLA's with the
fixes, `fix/134-newton-tolerance-below-rounding-floor`), or, under exact
numerics, when the predictor no longer changes (see
[`predictor_fixed`](@ref)).
These are R-INLA's choices: a cold start (`x0 = nothing`, i.e. zeros) is
damped with 0.1, 0.2, …, and a warm start takes full steps. Models whose data
are all Gaussian with the identity link are exact after one step.

When the iterations diverge (a step more than 4 times the previous one),
do not converge or meet a precision that is not positive definite, a
recovery follows.

Under [`ExactNumerics`](@ref) it takes Levenberg–Marquardt steps centred on
the current point: each maximises the expansion there with a damping
`μ‖δ‖²_D/2` of the step (`D` the precision's absolute diagonal), and is
kept only if it increases the log density of `(x, y)`. `μ` falls tenfold
after a step and rises tenfold after a refusal. Once the steps are small,
Newton's method finishes from there, so the approximation is the
undamped one at the mode. This copes with starts far from the data of
likelihoods that are not log-concave.

Under [`INLACompat`](@ref) it is R-INLA's
(`GMRFLib_init_GMRF_approximation_store`):

* restart from `x0` with half the step factor and twice the iterations;
* add a trust region: the diagonal `λ(Q̃ᵢᵢ + d + 1)` is added to the
  precision, from the last expansion's `Q̃` and `control`'s `diagonal` `d`
  (which stays), with `λ = 10⁴, 10³, …`;
* each damped mode starts the next `λ`, until `λ ≤ 10⁻⁶`. If a `λ` fails,
  the previous one is repeated and kept.

R-INLA's final approximation then keeps its damping. This happened where
the posterior precision is nearly singular, for example a long-range SPDE
field next to an intercept, or the tolerance below the rounding floor (as
`refit`'s 10⁻¹⁰ for a field of a few thousand nodes): there the rounding
noise in the mode stays above the tolerance, until the iterations stopped
at the floor (R-INLA with the fixes, fix/134, as [`rounding_floor`](@ref)
here). R-INLA replaces `d` by the damping
instead, a bug (fix/119-expert-diagonal-dropped) that R-INLA with the fixes and the package do
not have. Where a `λ` above `10⁻⁶` is kept, [`INLACompat`](@ref) continues
from its mode without the damping, with the same step factor and
iterations, and keeps the damped approximation only where that fails too,
with a warning (once per fit), as R-INLA with the fixes does
(fix/125-unbounded-curvature-newton-abort; R-INLA returned the damped
approximation).

Where the precision of an iteration is not positive definite (a likelihood
that is not log-concave, as Student-t's far from the data, with `cmin < 0`),
the iteration takes the step of the curvature bounded at 0, as `cmin = 0`
does, halved until the log density of the latent field and the data rises
(it overshoots where the likelihood is convex), and the approximation is
taken at the mode with `cmin`'s curvature: as R-INLA with the fixes does
under INLACompat (fix/125-unbounded-curvature-newton-abort; R-INLA aborts
there), and likewise under ExactNumerics.

The log posterior is computed at the mode with the exact log-likelihood under
[`ExactNumerics`](@ref). Under [`INLACompat`](@ref) it uses R-INLA's formula
from the last expansion, `Σ aᵢ - log π_G(0)`, except for all-Gaussian data,
whose log density of `(x, y)` it takes at the mode, minus the approximation's
there, as R-INLA with the fixes does (the same in exact arithmetic, without
the cancellation at 0; fix/131-gaussian-data-large-precision-loses-digits),
and `control` ([`ControlINLA`](@ref)) gives R-INLA's `stencil`, `step_len`
and `b_strategy`. Both include `control`'s `diagonal` `d` as R-INLA does: in the
precision, and as a factor `exp(-d|x|²/2)` of the joint density.
"""
function laplace(model::LatentGaussianModel, θ::AbstractVector; numerics::Numerics = ExactNumerics(),
                 x0 = nothing, cmin::Real = -Inf, tolerance::Real = default_tolerance(numerics),
                 max_iterations::Integer = 25, step_factor::Real = x0 === nothing ? 0.1 : 1.0,
                 control::ControlINLA = ControlINLA())
    return with_serial_numerics(() -> laplace_newton(model, θ, numerics, x0, cmin, tolerance, max_iterations,
                                                     step_factor, control), numerics)
end

function laplace_newton(model, θ, numerics, x0, cmin, tolerance, max_iterations, step_factor, control)
    setting = NewtonSetting(model, θ, numerics, cmin, tolerance, control)
    start = x0 === nothing ? zeros(nlatent(model)) : Vector{Float64}(x0)
    result, diagonal = newton_mode(setting, start, step_factor, max_iterations, nothing)
    result === nothing || return result
    numerics isa INLACompat || return damped_newton(setting, start, max_iterations)
    # R-INLA's recovery: restart with a trust region.
    step_factor /= 2
    max_iterations *= 2
    step_factor < 1e-3 && error("Newton iterations for the latent mode failed at θ = $θ")
    λ, stop, x = 1e4, false, start
    for _ in 1:1000
        result, diagonal = newton_mode(setting, x, step_factor, max_iterations,
                                       trust_region(λ, diagonal, setting.diagonal))
        success = result !== nothing
        stop && success && return undamped_mode(setting, result, step_factor, max_iterations)
        λ < 1e6 || error("Newton iterations for the latent mode failed at θ = $θ")
        success && λ <= 1e-6 && return result
        if success
            λ *= 0.1
            x = result.mode
        else
            stop = true
            λ /= 0.1
        end
    end
    error("Newton iterations for the latent mode failed at θ = $θ")
end

# Where the trust region ends above λ = 10⁻⁶, R-INLA with the fixes continues
# from its damped mode without the damping (the halved step factor and
# doubled iterations), and keeps the damped approximation, with a warning,
# only where that fails too (fix/125-unbounded-curvature-newton-abort).
function undamped_mode(setting, damped, step_factor, max_iterations)
    result, _ = newton_mode(setting, damped.mode, step_factor, max_iterations, nothing)
    result === nothing || return result
    warn_damped_newton(setting.θ)
    return damped
end

# R-INLA's program warns at each θ where it keeps a damped approximation; a fit
# says so once (first_warning), a Laplace approximation outside a fit each time.
function warn_damped_newton(θ)
    first_warning(:damped_newton) || return nothing
    @warn "The Newton iterations at θ = $θ converged only for a damped precision, whose approximation is kept, as " *
          "R-INLA does (said once per fit)"
    return nothing
end

# The diagonal of the trust region (which replaces control.inla's diagonal d)
# for the last expansion's diagonal Q̃ᵢᵢ: d + λQ̃ᵢᵢ + λd + λ, so that the
# precision is (Q̃ + d)(1 + λ) + λ, as R-INLA with the fixes computes it
# (fix/119-expert-diagonal-dropped; R-INLA drops d), its products fused.
trust_region(λ::Float64, diagonal::Vector{Float64}, d::Float64) =
    iszero(d) ? λ .* diagonal .+ λ : fma.(λ, d, fma.(λ, diagonal, d)) .+ λ

# The diagonal added to the precision of the Newton iterations: control.inla's
# diagonal, or the trust region's damping, which replaces it; `nothing` for none.
added_diagonal(setting, damping, n) = damping !== nothing ? damping :
                                      iszero(setting.diagonal) ? nothing : fill(setting.diagonal, n)

# The model's quantities at one θ for the Newton iterations.
struct NewtonSetting{M <: LatentGaussianModel, N <: Numerics, D}
    model::M
    θ::Vector{Float64}
    numerics::N
    full::Vector{Vector{Float64}}
    prior_values::Vector{Float64}
    Qp::SparseMatrixCSC{Float64, Int}
    bp::Vector{Float64}
    method::D
    δ::Float64
    gaussian_data::Bool
    cmin::Float64
    tolerance::Float64
    skip_linear::Bool
    diagonal::Float64
end

function NewtonSetting(model::LatentGaussianModel, θ::AbstractVector, numerics::Numerics, cmin::Real, tolerance::Real,
                       control::ControlINLA = ControlINLA())
    full = component_theta(model, θ)
    nobs = length(model.observations)
    s = model.structure
    prior_values = prior_precision_values(s, model.terms, model.ranges, model.fixed, full[(nobs + 1):end], numerics)
    bp = prior_linear_term(model, full, numerics)
    adaptive_cmin(Float64(cmin)) && !(numerics isa INLACompat) &&
        throw(ArgumentError("cmin = Inf, R-INLA's adaptive finite differences, needs numerics = INLACompat()"))
    return NewtonSetting(model, Vector{Float64}(θ), numerics, full, prior_values, with_values(s, prior_values), bp,
                         newton_derivative_method(model, numerics, control), Float64(kriging_regularisation(numerics)),
                         gaussian_data(model), Float64(cmin), Float64(tolerance),
                         numerics isa INLACompat && control.b_strategy === :skip, control.diagonal)
end

"""
    newton_expansion(block, η, offset, θ, setting; scale = nothing, cmin = setting.cmin)

The expansion of an observation block's log-likelihoods at the predictor `η`
(with `lp.scale`'s scales `scale`) in R-INLA's Newton iterations
([`expansion`](@ref)): the curvature clamped at
`cmin`, or, with `cmin = Inf`, R-INLA's adaptive step
([`adaptive_expansion`](@ref)); then control.inla's `b.strategy = "skip"`
drops the linear term of each expansion whose curvature is `cmin`, the
clamped value (compared after the weight scales it). Neither applies to the
likelihoods whose curvature `cmin` does not clamp.
"""
function newton_expansion(block::ObservationBlock, η, offset, θ, setting::NewtonSetting; scale = nothing,
                          cmin::Float64 = setting.cmin)
    ℓ = block.likelihood
    clamped = clamps_curvature(ℓ)
    a, b, c = if adaptive_cmin(cmin) && clamped
        adaptive_expansion(ℓ, block.y, η, offset, θ, block.aux, block.weights, setting.method; scale)
    else
        expansion(ℓ, block.y, η, offset, θ, block.aux, block.weights, setting.method; cmin, scale)
    end
    if setting.skip_linear && clamped
        for i in eachindex(b, c)
            c[i] == cmin && (b[i] = 0.0)
        end
    end
    return a, b, c
end

clamps_curvature(::AbstractLikelihood) = true
clamps_curvature(ℓ::Likelihood) = clamped_curvature(ℓ.family)

# Whether R-INLA expands adaptively: `isinf(cmin) == 1`, for cmin = Inf (see
# adaptive_expansion for its macOS build).
adaptive_cmin(cmin::Float64) = cmin == Inf

"""
    adaptive_expansion(ℓ, y, x0, offset, θ, aux, weights, method; scale = nothing)

R-INLA's expansions with `cmin = Inf` (`GMRFLib_init_GMRF_approximation_store`):
each observation whose curvature is not positive with the finite
differences' step (at least `FLT_EPSILON`) is expanded again with a step ten
times larger, while the step is at most 1; then its curvature is clamped at
`DBL_EPSILON`, with the original step. R-INLA's test, `isinf(cmin) == 1`, is
also true for its default `cmin = -Inf` with Apple's `isinf`, so that its
macOS build expands so by default, unlike its Linux build. That is a
portability bug: the package follows the Linux build under both numerics.
"""
function adaptive_expansion(ℓ, y, x0, offset, θ, aux, weights, method::FiniteDifferenceDerivatives; scale = nothing)
    first_step = max(Float64(eps(Float32)), method.step)
    a, b, c = expansion(ℓ, y, x0, offset, θ, aux, weights, FiniteDifferenceDerivatives(method, first_step);
                        cmin = -Inf, scale)
    for i in eachindex(c)
        c[i] > 0 && continue
        single(step, cmin) = expansion(ℓ, y[i:i], x0[i:i], offset[i:i], θ, observation_aux(aux, i), weights[i:i],
                                       FiniteDifferenceDerivatives(method, step); cmin = cmin,
                                       scale = scale === nothing ? nothing : scale[i:i])
        step = first_step
        while true
            step *= 10.0
            ai, bi, ci = step > 1.0 ? single(method.step, eps()) : single(step, -Inf)
            a[i], b[i], c[i] = ai[1], bi[1], ci[1]
            (step > 1.0 || c[i] > 0) && break
        end
    end
    return a, b, c
end

"""
    newton_mode(setting, x, step_factor, max_iterations, damping)

One run of Newton iterations from `x` (see [`laplace`](@ref)), with the
diagonal `damping` (or `nothing`) added to the precision. Returns a
[`LaplaceResult`](@ref), or `nothing` when the iterations diverge, do not
converge or meet a precision that is not positive definite. The second
value is the diagonal of the last expansion's precision; R-INLA's trust
region scales with it.
"""
function newton_mode(setting::NewtonSetting, x0::AbstractVector, step_factor::Real, max_iterations::Integer, damping)
    if setting.numerics isa INLACompat
        pre = compat_preopt(setting.model)
        pre === nothing || return compat_newton_mode(setting, pre, x0, step_factor, max_iterations, damping)
    end
    model, s = setting.model, setting.model.structure
    N = nlatent(model)
    x = Vector{Float64}(x0)
    chol = nothing
    err_previous = Inf
    diagonal = zeros(N)
    expand(η, cmin) = newton_values(setting, η, cmin)
    function factorise(values)
        adds = added_diagonal(setting, damping, N)
        adds === nothing || (values[s.diagonal_positions] .+= adds)
        Q = with_values(s, values)
        try
            chol === nothing ? (chol = SparseCholesky(Q, true)) : refactorize!(chol, Q)
        catch e
            e isa PosDefException || e isa ZeroPivotException || rethrow()
            return nothing
        end
        return Q
    end
    for iteration in 1:max_iterations
        η = model.A * x
        a, b, values = expand(η, setting.cmin)
        diagonal = values[s.diagonal_positions]
        Q = factorise(values)
        # Where the likelihood is not log-concave (Student-t's far from the
        # data), its curvature can make the precision indefinite away from the
        # mode: the step then floors it at zero, as cmin = 0 does, is halved
        # until it goes uphill (it overshoots where the likelihood is convex),
        # and the approximation is only taken where the precision with the
        # curvature (cmin's) is positive definite. (INLACompat on R-INLA's
        # TAUCS engine takes R-INLA's halving: compat_newton_mode.)
        floored = Q === nothing && setting.cmin < 0 && !setting.gaussian_data
        if floored
            a, b, values = expand(η, 0.0)
            diagonal = values[s.diagonal_positions]
            Q = factorise(values)
        end
        Q === nothing && return nothing, diagonal
        g = ConditionedGaussian(Q, chol, setting.bp .+ model.A' * b, model.constraints; δ = setting.δ)
        x̂ = mean(g)
        err = sqrt(sum(abs2, x̂ .- x) / N)
        isfinite(err) || return nothing, diagonal
        converged = !floored && (setting.gaussian_data || err < setting.tolerance ||
                                 predictor_fixed(setting.numerics, model.A * (x̂ .- x), setting.tolerance) ||
                                 rounding_floor(setting.numerics, err, err_previous, norm(x, Inf)))
        !converged && !floored && iteration > 1 && err > 4 * err_previous && return nothing, diagonal
        step = setting.gaussian_data ? 1.0 : min(1.0, iteration * step_factor)
        floored && (step = uphill_step(setting, x, x̂, step))
        newton_update!(x, step, x̂, setting.numerics)
        if converged
            F = setting.numerics isa INLACompat && setting.gaussian_data ? log_joint_density(setting, x̂) : nothing
            lp = laplace_log_posterior(model, setting.θ, setting.full, x̂, g, setting.Qp, setting.bp, a,
                                       setting.numerics; diagonal = setting.diagonal, F)
            return LaplaceResult(setting.θ, x̂, g, setting.Qp, lp, iteration), diagonal
        end
        # A floored step's error is not comparable with the next one's.
        err_previous = floored ? Inf : err
    end
    return nothing, diagonal
end

# The likelihood's expansion at the predictor η (its constants a and linear
# terms b) and the values of the precision with its curvature, without
# control.inla's diagonal.
function newton_values(setting::NewtonSetting, η, cmin)
    model = setting.model
    a, b, c = zeros(npredictor(model)), zeros(npredictor(model)), zeros(npredictor(model))
    for (k, block) in enumerate(model.observations)
        r = block.rows
        ak, bk, ck = newton_expansion(block, η[r], model.offset[r], setting.full[k], setting;
                                      scale = observation_scales(model, setting.full, k), cmin)
        a[r] .+= ak
        b[r] .+= bk
        c[r] .+= ck
    end
    return a, b, add_likelihood_curvature!(copy(setting.prior_values), model.structure, c)
end

# ExactNumerics' recovery where Newton's method fails (it diverges, does not
# converge, or meets a precision that is not positive definite, as from a
# start far from the data of a likelihood that is not log-concave):
# Levenberg-Marquardt steps centred on the current point x. Each maximises
# the expansion at x with the damping μ‖δ‖²_D/2 on the step δ (D the
# precision's absolute diagonal), and is taken only if it increases the log
# density of (x, y); μ falls tenfold after a step and rises tenfold after a
# refusal (or a precision that is not positive definite). Once μ ≤ 10⁻⁸ and
# the step is within the tolerance, Newton's method finishes from x.
function damped_newton(setting::NewtonSetting, x0::AbstractVector, max_iterations::Integer)
    model, s = setting.model, setting.model.structure
    x = Vector{Float64}(x0)
    F = log_joint_density(setting, x)
    μ = 1.0
    for _ in 1:(10 * max_iterations)
        _, b, values = newton_values(setting, model.A * x, setting.cmin)
        q = values[s.diagonal_positions] .+ setting.diagonal
        D = max.(abs.(q), 1.0e-10 * max(1.0, maximum(abs, q)))
        bvec = setting.bp .+ model.A' * b
        step = nothing
        while μ <= 1.0e12 && step === nothing
            v = copy(values)
            v[s.diagonal_positions] .+= setting.diagonal .+ μ .* D
            Q = with_values(s, v)
            chol = try
                SparseCholesky(Q, true)
            catch e
                e isa PosDefException || e isa ZeroPivotException || rethrow()
                nothing
            end
            if chol !== nothing
                xnew = mean(ConditionedGaussian(Q, chol, bvec .+ μ .* D .* x, model.constraints; δ = setting.δ))
                Fnew = log_joint_density(setting, xnew)
                if Fnew > F
                    step = xnew .- x
                    x, F = xnew, Fnew
                end
            end
            step === nothing && (μ *= 10)
        end
        step === nothing && break                      # no step goes uphill: x is the mode to the rounding
        if μ <= 1.0e-8 && sqrt(sum(abs2, step) / length(x)) < setting.tolerance
            break
        end
        μ = max(μ / 10, 1.0e-12)
    end
    result, _ = newton_mode(setting, x, 1.0, max_iterations, nothing)
    result === nothing && error("Newton iterations for the latent mode failed at θ = $(setting.θ)")
    return result
end

# The largest of step, step/2, step/4, ... towards x̂ that increases the log
# density of (x, y) given θ.
function uphill_step(setting::NewtonSetting, x, x̂, step)
    f0 = log_joint_density(setting, x)
    for _ in 1:60
        log_joint_density(setting, x .+ step .* (x̂ .- x)) > f0 && break
        step /= 2
    end
    return step
end

# (A trial point far out can take a family's parameters out of their domain.)
function log_joint_density(setting::NewtonSetting, x)
    loglikelihood = try
        latent_loglikelihood(setting.model, setting.full, x)
    catch e
        e isa DomainError || rethrow()
        -Inf
    end
    return loglikelihood - dot(x, setting.Qp * x) / 2 + dot(setting.bp, x) - setting.diagonal * dot(x, x) / 2
end

# x ← x + s(x̂ - x); R-INLA's compiled update fuses the multiply-add.
newton_update!(x, s, x̂, ::Numerics) = (x .+= s .* (x̂ .- x))
newton_update!(x, s, x̂, ::INLACompat) = (x .= fma.(s, x̂ .- x, x))

"""
    predictor_fixed(numerics, Δη, tolerance)

Exact numerics also stop the Newton iterations once the linear predictor no
longer moves (`max |Δη| < tolerance`): the likelihood expansion is then
fixed, and the Gaussian step has solved the directions of `x` that the data
do not see. Along such directions an ill-conditioned prior (a long-range
SPDE field next to a flat intercept, condition number ~10¹¹) leaves rounding
changes of `x` above the tolerance. R-INLA tests the step only.
"""
predictor_fixed(::ExactNumerics, Δη, tolerance) = maximum(abs, Δη; init = 0.0) < tolerance
predictor_fixed(::INLACompat, Δη, tolerance) = false

"""
    rounding_floor(numerics, err, err_previous, xmax)

Both numerics also stop the Newton iterations where their steps, below
`10⁻⁷(1 + ‖x‖∞)` (`xmax = ‖x‖∞`, of the iterate before the step), no longer
shrink: the rounding noise of an ill-conditioned precision, which grows with
`x`, then stays above the tolerance in every direction, the predictor's too
(as with the copies of precision 10⁸ and the pseudo-observations of
precision e¹² of a [`JointModel`](@ref), whose noise is about 10⁻⁹), and
the iterations would not converge, only to end in the recovery (see
[`laplace`](@ref)). Steps that shrink, but by less than half
(`r = err/err_previous`), as where Newton's method converges only linearly
(a curvature that `cmin` bounds), stop only once the distance that remains
to their limit, about `err·r/(1 - r)`, is below that floor too. The Newton
target `x̂` is then the mode to the rounding. The test comes before the
divergence test (a step more than 4 times the previous one), which it
replaces below that level, and never applies to floored steps.

It is one rule in both numerics, and R-INLA's with the fixes
(`fix/134-newton-tolerance-below-rounding-floor`, with the same constants):
official R-INLA has none, so that a `tolerance_step` below the floor, as
`refit`'s 10⁻¹⁰ (R's `inla.rerun`) for a field of a few thousand nodes, ends
the iterations as diverging and keeps the trust region's damped
approximation, whose mode is not the posterior's. Where the tolerance is
reached first, as with the default, it stops the iterations.
"""
function rounding_floor(::Numerics, err, err_previous, xmax)
    level = 1e-7 * (1 + xmax)
    r = err / err_previous
    return err < level && r > 0.5 && (r >= 1 || err * r < level * (1 - r))
end

# At the mode, with control.inla's diagonal d a factor exp(-d|x|²/2) of the
# joint density, as R-INLA's formula (below) has it.
function laplace_log_posterior(model, θ, full, x̂, g, Qp, bp, a, numerics::ExactNumerics; diagonal::Real = 0.0,
                               F = nothing)
    loglikelihood = latent_loglikelihood(model, full, x̂)
    prior = -dot(x̂, Qp * x̂) / 2 + dot(bp, x̂) - diagonal * dot(x̂, x̂) / 2
    return log_hyperprior(model, θ, numerics) + log_latent_normalizing_constant(model, θ) +
           loglikelihood + prior - logpdf(g, x̂)
end

# The log-likelihood at the latent field x, for the components' θ `full`.
function latent_loglikelihood(model, full, x)
    xp = model.A * x
    loglikelihood = 0.0
    for (k, block) in enumerate(model.observations)
        scales = observation_scales(model, full, k)
        for (i, r) in enumerate(block.rows)
            η = scales === nothing ? xp[r] + model.offset[r] : scaled_predictor(scales[i], xp[r], model.offset[r])
            loglikelihood += block.weights[i] * loglik(block.likelihood, block.y[i], η, full[k], observation_aux(block.aux, i))
        end
    end
    return loglikelihood
end

# R-INLA's (Σᵢ aᵢ - log π_G(0)) + log π(θ) + normalising constants, in its
# order: the sum of the aᵢ as GMRFLib_dsum adds them, log π_G(0) as
# GMRFLib_evaluate does, the prior means' constant (compat_mean_constant),
# and the rest as inla.c's extra() (log_extra). With control.inla's diagonal
# in g's precision. For all-Gaussian data, R-INLA with the fixes takes the log
# density of (x, y) at the mode, `F`, minus the approximation's there, which is
# the same in exact arithmetic without the cancellation at 0
# (fix/131-gaussian-data-large-precision-loses-digits).
function laplace_log_posterior(model, θ, full, x̂, g, Qp, bp, a, numerics::INLACompat; diagonal::Real = 0.0,
                               F = nothing)
    lp = F === nothing ? gmrflib_dsum(a) - gaussian_logdensity_at_zero(g) : F - gaussian_logdensity_at(g, x̂)
    return (lp + compat_mean_constant(model, full)) + log_extra(model, θ, numerics)
end

# GMRFLib_evaluate at x (or 0): -½ n log 2π + ½ log|Q| - ½ (x - μ)ᵀQ(x - μ),
# then the constraint terms -½ log|CCᵀ| + ½ nc log 2π + ½ log|S| + ½ tᵀS⁻¹t,
# with the order and fused multiply-adds of R-INLA's compiled code.
gaussian_logdensity_at_zero(g::ConditionedGaussian) = gaussian_logdensity_at(g, zeros(length(g)))

function gaussian_logdensity_at(g::ConditionedGaussian, x::AbstractVector)
    r = x .- g.unconstrained_mean
    value = fma(-0.5, dot(g.Q * r, r), fma(-0.5 * length(g), LOG_2PI, logdet(g.chol) / 2))
    isempty(g.constraints) && return value
    nc = nconstraints(g.constraints)
    t = constraint_residual(g.constraints, g.unconstrained_mean)
    logdet_CCt, logdet_S = logdet_constraint_terms(g)
    marginal = fma(-0.5, dot(t, g.S \ t), fma(-0.5 * nc, LOG_2PI, -(0.5 * logdet_S)))
    return value + fma(-0.5, logdet_CCt, -marginal)
end

const LOG_2PI = 1.8378770664093453

"""
    gmrflib_dsum(x)

R-INLA's sum of a vector (`GMRFLib_dsum`): eight interleaved partial sums
over blocks of eight, the remainder summed first, then
`(s₀ + s₁ + s₂ + s₃) + (s₄ + s₅ + s₆ + s₇)` added to it.
"""
function gmrflib_dsum(x::AbstractVector{Float64})
    n = length(x)
    s = zeros(8)
    i = 0
    while i < n - 7
        for k in 1:8
            s[k] += x[i + k]
        end
        i += 8
    end
    r = 0.0
    for j in (i + 1):n
        r += x[j]
    end
    return r + ((s[1] + s[2] + s[3] + s[4]) + (s[5] + s[6] + s[7] + s[8]))
end
