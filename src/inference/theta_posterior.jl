# Integration over θ: evaluating the design, mixing weights, the marginals of
# the hyperparameters and the marginal likelihood. Docs:
# docs/src/guide/numerics.md.

"""
    ThetaConfiguration

A design point at which the Laplace approximation was computed: `θ`, its
standardised coordinates `z`, `log π̃(θ | y)`, the log design weight, whether
it was early-stopped (zero mixing weight), and the [`LaplaceResult`](@ref).
"""
struct ThetaConfiguration
    θ::Vector{Float64}
    z::Vector{Float64}
    log_posterior::Float64
    log_weight::Float64
    early_stopped::Bool
    laplace::LaplaceResult
end

"""
    explore_design(lp, mode, design)

Laplace approximations at the points of `design` around `mode`, in design
order, each warm-started at the previous configuration's latent mode. The
first starts from the best mode, or under [`INLACompat`](@ref) from the mode
of the last evaluation (R-INLA's store, left by the skewness scales). A
configuration with `log π̃(θⱼ) - log π̃(θ*) < log(0.001/0.999)` is
early-stopped. Without hyperparameters R-INLA keeps its single evaluation,
and so does `INLACompat`.

Where the Laplace approximation fails at a point, R-INLA's program stops,
and so does `INLACompat` (and where its value is NaN, with an error). Under
[`ExactNumerics`](@ref) such a point, and one whose `log π̃` is not finite,
is left out, with a warning that counts them (once per fit): the weights of
the others are normalised without it, in the mixture and in the marginal
likelihood's quadrature, whose numerator and reference both leave it out.
"""
function explore_design(lp::LogPosterior, mode::ThetaMode, design::IntegrationDesign)
    θs, zs, logw = design_points(design, mode, lp.numerics)
    if lp.numerics isa INLACompat && isempty(mode.θ) && lp.last !== nothing
        r = lp.last
        return [ThetaConfiguration(r.θ, Float64[], r.log_posterior, only(logw), false, r)]
    end
    compat = lp.numerics isa INLACompat
    x0 = compat ? lp.store : lp.best_mode
    configurations = ThetaConfiguration[]
    failed = Vector{Float64}[]
    for (θ, z, lw) in zip(θs, zs, logw)
        step_factor = compat ? newton_step_factor(lp, false) : (x0 === nothing ? 0.1 : 1.0)
        evaluate() = laplace(lp.model, θ; numerics = lp.numerics, cmin = lp.cmin, x0 = x0, tolerance = lp.tolerance,
                             step_factor = step_factor, control = lp.control)
        r = compat ? evaluate() : try
            evaluate()
        catch err
            err isa Union{PosDefException, ErrorException, DomainError} || rethrow()
            nothing
        end
        if r === nothing || !(compat || isfinite(r.log_posterior))
            push!(failed, θ)
            continue
        end
        isnan(r.log_posterior) && error("log π̃(θ | y) is NaN at θ = $θ, a point of the integration design")
        if compat
            # Each configuration is an evaluation of R-INLA's, which counts
            # and may improve on the best point by rounding.
            lp.evaluations += 1
            record_best!(lp, r)
        end
        x0 = r.mode
        stopped = early_stops(design) && r.log_posterior - mode.log_posterior < INLA_EARLY_STOP
        # R-INLA recomputes z from θ, leaving rounding residuals where the
        # design's z is zero; otherwise the design's own z is kept.
        push!(configurations, ThetaConfiguration(θ, compat ? z_from_theta(mode, θ) : z, r.log_posterior, lw, stopped, r))
    end
    isempty(configurations) &&
        error("the Laplace approximation failed at each of the $(length(θs)) points of the integration design, the " *
              "first at θ = $(first(failed))")
    isempty(failed) || warn_failed_design_points(failed, length(θs))
    return configurations
end

# ExactNumerics leaves out the design's points where the Laplace approximation fails (explore_design).
function warn_failed_design_points(failed, total)
    first_warning(:design_points) || return nothing
    @warn "The Laplace approximation failed at $(length(failed)) of the $total points of the integration design " *
          "(the first at θ = $(first(failed))), which are left out; the others' weights are normalised without them " *
          "(said once per fit)"
    return nothing
end

"""
    mixing_weights(configurations, p, numerics = ExactNumerics(), design = GridDesign())

Normalised weights `exp(Lⱼ - max L)` with `Lⱼ = log π̃(θⱼ) + log wⱼ` (the
weights alone for an `expert` [`UserDesign`](@ref)), zero for early-stopped
configurations, pruned to cumulative probability `p`
([`prune_weights`](@ref); R-INLA's arithmetic under INLACompat). R-INLA uses
`p = 0.999` for latent marginals and criteria and `p = 0.975` for predictors
and linear combinations.
"""
function mixing_weights(configurations::AbstractVector{ThetaConfiguration}, p::Real, numerics::Numerics = ExactNumerics(),
                        design::IntegrationDesign = GridDesign())
    L = log_masses(design, configurations)
    compat = numerics isa INLACompat
    w = compat ? amath_exp.(L .- maximum(L)) : exp.(L .- maximum(L))
    for (k, c) in enumerate(configurations)
        c.early_stopped && (w[k] = 0.0)
    end
    return compat ? gmrflib_prune_weights(w, p) : prune_weights(w, p)
end

"""
    theta_marginal(k, mode, configurations, interpolator, numerics = ExactNumerics(); dz = 0.75, numint = NumInt())

R-INLA's marginal of `θₖ` as a [`SplineINLADensity`](@ref) of
`t = (θₖ - θ*ₖ)/sₖ`, `sₖ = √Σₖₖ`:

* `:gridsum` (R-INLA's default for one hyperparameter): over all
  configurations, sum `exp(log π̃(θⱼ) - max)` at equal `θⱼₖ`;
* `:ccd` (the default otherwise): the split-Gaussian
  `-½ Σᵢ (zᵢ/σᵢ^±)²` along the line of conditional means
  `θⱼ = θ*ⱼ + Σⱼₖ/Σₖₖ (θₖ - θ*ₖ)`, at 51 Gauss–Hermite points and 19 fixed
  `t` values, using only the mode, Σ and the skewness scales (R-INLA's
  Gauss–Hermite points under INLACompat);
* `:gaussian`: `N(θ*ₖ, Σₖₖ)`;
* `:ccdintegrate`, `:nearest`, `:linear`, `:quadratic`, `:weighted_distance`:
  integrals over the other hyperparameters, with `numint`'s tolerances and
  the step `dz` ([`integrated_theta_marginal`](@ref)).
"""
function theta_marginal(k::Integer, mode::ThetaMode, configurations, interpolator::Symbol,
                        numerics::Numerics = ExactNumerics(); dz::Real = 0.75, numint::NumInt = NumInt())
    interpolator in INTEGRATED_INTERPOLATORS &&
        return integrated_theta_marginal(k, mode, configurations, interpolator, numerics; dz, numint)
    Σ = covariance(mode)
    s = sqrt(Σ[k, k])
    θk = mode.θ[k]
    interpolator === :gaussian && return GaussianINLADensity(0.0, 1.0, θk, s)
    if interpolator === :gridsum
        values = [theta_from_z(mode, c.z)[k] for c in configurations]
        ℓ = [c.log_posterior - mode.log_posterior for c in configurations]
        ℓmax = gmrflib_max(ℓ)
        points, dens = Float64[], Float64[]
        for (v, l) in zip(values, ℓ)
            j = findfirst(p -> gsl_approx_equal(v, p), points)
            if j === nothing
                push!(points, v)
                push!(dens, amath_exp(l - ℓmax))
            else
                dens[j] += amath_exp(l - ℓmax)
            end
        end
        logdens = max.(amath_log.(dens), amath_log(eps()))
        return spline_density((points .- θk) ./ s, logdens, θk, s, numerics)
    end
    interpolator === :ccd || throw(ArgumentError("unknown interpolator $interpolator"))
    extra = [-15.0, -10.0, -7.0, -5.0, -3.0, -2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0]
    t = sort([first(gmrflib_ghq(51; compiled = numerics isa INLACompat)); extra])
    t[1] = min(t[1], -INLA_INTEGRATION_LIMIT)
    t[end] = max(t[end], INLA_INTEGRATION_LIMIT)
    logdens = map(t) do tk
        fixed = fma(s, tk, θk)
        θ = [j == k ? fixed : fma(Σ[k, j] / Σ[k, k], fixed - θk, mode.θ[j]) for j in eachindex(mode.θ)]
        z = z_from_theta(mode, θ)
        value = 0.0
        for i in eachindex(z)
            q = z[i] / (z[i] > 0 ? mode.σplus[i] : mode.σminus[i])
            value = fma(-0.5, q * q, value)
        end
        value
    end
    return spline_density(t, logdens, θk, s, numerics)
end

"""
    default_interpolator(design, m; force_diagonal = false)

R-INLA's `interpolator = "auto"`: GRIDSUM for the grid design with one
hyperparameter or a diagonal Hessian (`force.diagonal`), otherwise the CCD
split-Gaussian.
"""
default_interpolator(::GridDesign, m::Integer; force_diagonal::Bool = false) = m == 1 || force_diagonal ? :gridsum : :ccd
default_interpolator(::IntegrationDesign, m::Integer; force_diagonal::Bool = false) = :ccd

"""
    theta_interpolator(control, design, m)

The interpolator of the hyperparameters' marginals that `control`'s
`interpolator` gives ([`ControlINLA`](@ref)), `"auto"` resolved by
[`default_interpolator`](@ref).
"""
theta_interpolator(control::ControlINLA, design::IntegrationDesign, m::Integer) =
    control.interpolator === :auto ? default_interpolator(design, m; force_diagonal = control.force_diagonal) :
    control.interpolator

"""
    log_marginal_likelihood(mode, configurations, numerics; dz = 0.75)

Two estimates of `log p(y)` up to the constants omitted from `log π̃(θ | y)`
(generalised determinants of intrinsic models, constraint terms):
`gaussian = ℓ* + (m/2) log 2π + ½ log|Σ|`, and `integration`.

Under [`INLACompat`](@ref), `integration` is R-INLA's
`log(dz Σⱼ e^{Lⱼ - M}) + ½ log|Σ| + ℓ*` over all design points, with
`Lⱼ = log π̃(θⱼ) + log wⱼ` and `M = maxⱼ Lⱼ`; for an explicit [`CCDDesign`](@ref)
(R-INLA's `int.strategy = "ccd"`) it is that of the Gaussian with the
skewness corrections, `ℓ* + (m/2) log 2π - ½ Σᵢ (log λᵢ + ½ log(σᵢ⁺² σᵢ⁻²))`,
the Gaussian estimate where the corrections have `σᵢ⁺ σᵢ⁻ = 1` (R-INLA's
default, `hessian.correct.skewness.only`). This is R-INLA's approximation,
design-dependent offsets included (+0.39 for a Gaussian regression), and is
kept as it is: it normalises the weighted densities by their maximum but
adds back `ℓ*` (approx-inference.c), so it differs from the design sum
`log(dz Σⱼ e^{Lⱼ}) + ½ log|Σ|` by `M - ℓ*`, which is positive when a design
point outweighs the mode. The design sum is not the more accurate estimate,
however: R-INLA's tabulated weights with `dz` overestimate the integral, and
for the Gaussian regression golden a dense quadrature of `log π̃` gives
-79.851, R-INLA -79.469 and the design sum -79.359. Where the optimiser stops
at a local mode and a design point has a much higher density, R-INLA's value
drops that excess: for a log-Gaussian Cox process of the nests found in 28
surveyed plots, with a Matérn field whose PC priors put `P(σ > 0.1) = 0.01`
and `P(ρ < 0.01 km) = 0.01`, R-INLA's search stops where the field almost
vanishes, and a design point at a range of 2 km and a standard deviation of
1.6 has a log posterior 187 higher.
Under [`ExactNumerics`](@ref) it is a quadrature
that is exact for split-Gaussian posteriors: the design weights are scaled by
the volume of their orthant (`Πₖ σₖ^±`) and normalised so that the
split-Gaussian reference `exp(-½ Σ (zᵢ/σᵢ^±)²)` integrates exactly. A
point on an axis (`zᵢ = 0`) stands for both sides of it and is scaled by
`(σᵢ⁺ + σᵢ⁻)/2`. The points of a [`UserDesign`](@ref) in θ are not scaled
(their weights are volumes in θ already), and for an `expert` design, whose
weights stand for the posterior itself, the estimate is `NaN`.
"""
function log_marginal_likelihood(mode::ThetaMode, configurations, numerics::Numerics; dz::Real = 0.75,
                                 design::IntegrationDesign = GridDesign())
    m = length(mode)
    ℓ = mode.log_posterior
    m == 0 && return (integration = ℓ, gaussian = ℓ)
    L = log_masses(design, configurations)
    numerics isa INLACompat && return compat_log_marginal_likelihood(mode, L, dz, design)
    half_logdet = sum(log, mode.scales)
    gaussian = ℓ + m / 2 * log(2π) + half_logdet
    design isa UserDesign && design.expert && return (integration = NaN, gaussian = gaussian)
    side_scale(z, i) = z > 0 ? mode.σplus[i] : (z < 0 ? mode.σminus[i] : (mode.σplus[i] + mode.σminus[i]) / 2)
    scaled = !(design isa UserDesign) || design.std
    scale(c) = scaled ? sum(log(side_scale(c.z[i], i)) for i in 1:m) : 0.0
    reference(c) = sum(-0.5 * (c.z[i] / side_scale(c.z[i], i))^2 for i in 1:m)
    logW = [c.log_weight + scale(c) for c in configurations]
    numerator = logsumexp(logW .+ [c.log_posterior - ℓ for c in configurations])
    denominator = logsumexp(logW .+ reference.(configurations))
    log_reference_integral = m / 2 * log(2π) + sum(log((mode.σplus[i] + mode.σminus[i]) / 2) for i in 1:m)
    return (integration = ℓ + half_logdet + log_reference_integral + numerator - denominator, gaussian = gaussian)
end

corrected_mlik(mlik, c) = iszero(c) ? mlik : (integration = mlik.integration + c, gaussian = mlik.gaussian + c)

# Both estimates as approx-inference.c computes them: ½ log|Σ| as -½ Σ log λᵢ
# of the Hessian's eigenvalues (fused, libamath's log), the weights
# exp(Lⱼ - M) summed in design order and times dz. An explicit CCD (R-INLA's
# int.strategy = "ccd") integrates the Gaussian with the skewness corrections
# instead, -½ Σ (log λᵢ + ½ (log σᵢ⁺² + log σᵢ⁻²)), which is the Gaussian
# estimate when the corrections are scaled to σᵢ⁺σᵢ⁻ = 1 (R-INLA's
# hessian.correct.skewness.only, the default).
function compat_log_marginal_likelihood(mode::ThetaMode, L::AbstractVector{Float64}, dz::Real,
                                        design::IntegrationDesign = GridDesign())
    ℓ = mode.log_posterior
    gaussian = fma(0.5 * length(mode), LOG_2PI, ℓ)
    log_jacobian = 0.0
    for λ in mode.eigenvalues
        gaussian = fma(-0.5, amath_log(λ), gaussian)
        log_jacobian = fma(-0.5, amath_log(λ), log_jacobian)
    end
    if design isa CCDDesign
        integration = fma(0.5 * length(mode), LOG_2PI, ℓ)
        for (λ, σp, σm) in zip(mode.eigenvalues, mode.σplus, mode.σminus)
            corrections = amath_log(σp * σp) + amath_log(σm * σm)
            integration = fma(-0.5, fma(0.5, corrections, amath_log(λ)), integration)
        end
        return (integration = integration, gaussian = gaussian)
    end
    M = maximum(L)
    integral = 0.0
    for l in L
        integral += amath_exp(l - M)
    end
    integral *= dz
    return (integration = (amath_log(integral) + log_jacobian) + ℓ, gaussian = gaussian)
end

"""
    ThetaPosterior

The result of the θ stage: the mode, the evaluated design, the mixing weights
(pruned at 0.999 and 0.975), the marginals of the hyperparameters on the
internal scale (as [`INLADensity`](@ref) objects of `θₖ`, with their
transforms to the user scale and names) and the log marginal likelihood.

`best_θ` is the best `θ` evaluated, including the design's points (R-INLA's
`mode\$theta`); it is `mode.θ` unless a design point beat the mode, as it
can under `control_mode` without restart. `latent_mode` is the latent mode
of the best `θ` before the design (R-INLA's `mode\$x`, without the
predictor). With them `control_mode` continues from a fit ([`inla`](@ref)).
`control` is the fit's [`ControlINLA`](@ref), and `opt_directions` R-INLA's
final basis of the optimiser's directions (`misc\$opt.directions`), or
`nothing` without [`INLAOptimizer`](@ref)'s directions.
"""
struct ThetaPosterior
    mode::ThetaMode
    design::IntegrationDesign
    configurations::Vector{ThetaConfiguration}
    weights::Vector{Float64}
    predictor_weights::Vector{Float64}
    marginals::Vector{INLADensity}
    transforms::Vector{HyperTransform}
    names::Vector{String}
    log_marginal_likelihood::@NamedTuple{integration::Float64, gaussian::Float64}
    numerics::Numerics
    best_θ::Vector{Float64}
    latent_mode::Vector{Float64}
    control::ControlINLA
    opt_directions::Union{Nothing, Matrix{Float64}}
end

"""
    theta_posterior(model; numerics = ExactNumerics(), design = GridDesign(), cmin = -Inf,
                    control = ControlINLA(), interpolator = theta_interpolator(control, design, ntheta(model)),
                    dz = control.dz, numint = NumInt(control), restarts = numerics isa INLACompat ? 0 : 3,
                    kwargs...)

Find the mode of `π(θ | y)` ([`find_theta_mode`](@ref), with `control` and
`kwargs`), evaluate the integration design, and build the marginals of the
hyperparameters (by `interpolator`, see [`theta_marginal`](@ref)) and the
marginal likelihood, as a [`ThetaPosterior`](@ref). `control`
([`ControlINLA`](@ref)) is R-INLA's `control.inla`.

If a design point beats the mode by more than `10⁻³` in `log π̃`, the mode
search stopped short (e.g. at a local mode) and restarts from that point, at
most `restarts` times. R-INLA does not restart, nor does
[`INLACompat`](@ref).
"""
theta_posterior(model::LatentGaussianModel; numerics::Numerics = ExactNumerics(), kwargs...) =
    with_numerics(() -> scoped_theta_posterior(model; numerics, kwargs...), numerics)

function scoped_theta_posterior(model::LatentGaussianModel; numerics::Numerics = ExactNumerics(),
                                design::IntegrationDesign = GridDesign(), cmin::Real = -Inf,
                                control::ControlINLA = ControlINLA(),
                                interpolator::Symbol = theta_interpolator(control, design, ntheta(model)),
                                dz::Real = control.dz, numint::NumInt = NumInt(control),
                                restarts::Integer = numerics isa INLACompat ? 0 : 3, kwargs...)
    search = Base.structdiff(values(kwargs), NamedTuple{(:θ0, :x0)})
    mode, lp = find_theta_mode(model; numerics = numerics, cmin = cmin, control = control, kwargs...)
    tp = theta_posterior(lp, mode; design = design, interpolator = interpolator, dz = dz, numint = numint)
    for _ in 1:restarts
        best = argmax(c -> c.log_posterior, tp.configurations)
        best.log_posterior > tp.mode.log_posterior + 1e-3 || break
        mode, lp = find_theta_mode(model; numerics = numerics, cmin = cmin, control = control, search..., θ0 = best.θ,
                                   x0 = best.laplace.mode)
        tp = theta_posterior(lp, mode; design = design, interpolator = interpolator, dz = dz, numint = numint)
    end
    return tp
end

theta_posterior(lp::LogPosterior, mode::ThetaMode; kwargs...) =
    with_numerics(() -> lp_theta_posterior(lp, mode; kwargs...), lp.numerics)

function lp_theta_posterior(lp::LogPosterior, mode::ThetaMode; design::IntegrationDesign = GridDesign(),
                            interpolator::Symbol = theta_interpolator(lp.control, design, length(mode)),
                            dz::Real = lp.control.dz, numint::NumInt = NumInt(lp.control))
    model = lp.model
    m = length(mode)
    design = m == 0 ? EmpiricalBayes() : design
    latent_mode = lp.best_mode === nothing ? nothing : copy(lp.best_mode)
    configurations = explore_design(lp, mode, design)
    latent_mode === nothing && (latent_mode = copy(first(configurations).laplace.mode))
    best_θ = isempty(lp.best_θ) ? copy(mode.θ) : copy(lp.best_θ)
    marginals = INLADensity[theta_marginal(k, mode, configurations, interpolator, lp.numerics; dz, numint)
                            for k in 1:m]
    transforms = HyperTransform[model.hyper[c][j].transform for (c, j) in model.free]
    return ThetaPosterior(mode, design, configurations, mixing_weights(configurations, 0.999, lp.numerics, design),
                          mixing_weights(configurations, 0.975, lp.numerics, design), marginals, transforms,
                          theta_names(model),
                          corrected_mlik(log_marginal_likelihood(mode, configurations, lp.numerics; dz = dz, design = design),
                                         compat_constant_correction(model, lp.numerics)),
                          lp.numerics, best_θ, latent_mode, lp.control, lp.directions)
end
