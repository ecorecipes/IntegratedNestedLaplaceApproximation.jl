# R-INLA's representation of marginal densities (GMRFLib_density_tp) and the
# summaries computed from it. Docs: docs/src/guide/numerics.md.

# Constants of GMRFLib's density code.
const INLA_INTEGRATION_POINTS = 45          # GMRFLib_INT_NUM_POINTS
const INLA_INTEGRATION_FINE = 3 * 45 - 2    # each interval split in thirds
const INLA_INTEGRATION_LIMIT = 5.0          # GMRFLib_DENSITY_INTEGRATION_LIMIT
const INLA_GHQ_POINTS = 15                  # GMRFLib_INT_GHQ_POINTS
const LOG_INV_SQRT_2PI = -0.918938533204672741780329736407
const SIMPSON_WEIGHTS = [i == 1 || i == INLA_INTEGRATION_FINE ? 1.0 : (iseven(i) ? 4.0 : 2.0)
                         for i in 1:INLA_INTEGRATION_FINE]

"""
Knots (in standardised units) at which a mixture of Gaussians is tabulated.
"""
const MIXTURE_KNOTS = [-5.0, -4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.25, -1.0, -0.75, -0.5, -0.25, -0.125, 0.0,
                       0.125, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]

"""
Probabilities at which R-INLA tabulates marginal densities (`marginals.*`).
"""
const LAYOUT_PROBABILITIES = [0.00001, 0.0001, 0.001, 0.01, 0.025, 0.05, 0.10, 0.15, 0.2, 0.25, 0.30, 0.35, 0.375,
                              0.40, 0.425, 0.45, 0.46, 0.47, 0.475, 0.48, 0.49, 0.50, 0.51, 0.52, 0.525, 0.53, 0.54,
                              0.55, 0.575, 0.60, 0.625, 0.65, 0.70, 0.75, 0.80, 0.85, 0.9, 0.95, 0.975, 0.99, 0.999,
                              0.9999, 0.99999]

"""
    INLADensity

A marginal as R-INLA represents it: the density of the standardised
`Z = (X - std_mean)/std_sd` is Gaussian ([`GaussianINLADensity`](@ref)) or a
spline-corrected Gaussian ([`SplineINLADensity`](@ref)). Its summaries are
those R-INLA reports, under [`INLACompat`](@ref).
"""
abstract type INLADensity end

"""
    GaussianINLADensity(mean, sd, std_mean, std_sd)

`Z = (X - std_mean)/std_sd ~ N(mean, sd²)`.
"""
struct GaussianINLADensity <: INLADensity
    mean::Float64
    sd::Float64
    std_mean::Float64
    std_sd::Float64
end

"""
    SplineINLADensity

R-INLA's SCGAUSSIAN: `log f(z) = s(z) - z²/2 - log K` with `s` a natural cubic
spline. Its moments, mode and quantile function come from R-INLA's
tabulation (45 points, linear in `log f` on thirds, Simpson's rule), see
[`spline_density`](@ref). `numerics` chose its splines.
"""
struct SplineINLADensity{C, Q, N <: Numerics} <: INLADensity
    correction::GMRFLibSpline{C}
    log_norm_const::Float64
    mean::Float64
    sd::Float64
    skewness::Float64
    zmin::Float64
    zmax::Float64
    std_mean::Float64
    std_sd::Float64
    mode::Float64
    quantile::GMRFLibSpline{Q}
    numerics::N
end

# GMRFLib_density_std2user and _user2std, and the user-scale moments as
# GMRFLib_init_density stores them.
std_to_user(d::INLADensity, z) = fma(z, d.std_sd, d.std_mean)
user_to_std(d::INLADensity, x) = (x - d.std_mean) / d.std_sd

user_mean(d::INLADensity) = fma(d.std_sd, d.mean, d.std_mean)
user_sd(d::INLADensity) = d.std_sd * d.sd
user_mode(d::GaussianINLADensity) = user_mean(d)
user_mode(d::SplineINLADensity) = fma(d.std_sd, d.mode, d.std_mean)

integration_range(d::GaussianINLADensity) =
    (fma(-INLA_INTEGRATION_LIMIT, d.sd, d.mean), fma(INLA_INTEGRATION_LIMIT, d.sd, d.mean))
integration_range(d::SplineINLADensity) = (d.zmin, d.zmax)

"""
    std_logpdf(d, z)

Log density of the standardised variable at `z`, or at each point of the
vector `z` (`GMRFLib_evaluate_nlogdensity`: the spline correction is
evaluated directly when all points lie within its knots, and extrapolated
otherwise, which rounds differently). Beyond the knots, R-INLA extrapolates
the correction linearly; under [`ExactNumerics`](@ref), which integrates
the tails, its slope is bounded so that the density decreases outwards
([`tail_correction`](@ref)).
"""
function std_logpdf(d::GaussianINLADensity, z::Real)
    c1 = LOG_INV_SQRT_2PI - amath_log(d.sd)
    c2 = -0.5 / (d.sd * d.sd)
    δ = z - d.mean
    return fma(c2 * δ, δ, c1)
end
std_logpdf(d::GaussianINLADensity, z::AbstractVector) = [std_logpdf(d, zi) for zi in z]
function std_logpdf(d::SplineINLADensity, z::Real)
    s, c, x = d.correction, d.log_norm_const, Float64(z)
    s.xmin <= x <= s.xmax && return evaluate(s.spline, x) + fma(x * x, -0.5, -c)
    return (tail_correction(s, x, d.numerics) - 0.5 * (x * x)) - c
end
function std_logpdf(d::SplineINLADensity, z::AbstractVector)
    s, c = d.correction, d.log_norm_const
    if all(x -> s.xmin <= x <= s.xmax, z)
        return [evaluate(s.spline, x) + fma(x * x, -0.5, -c) for x in z]
    end
    return [(tail_correction(s, Float64(x), d.numerics) - 0.5 * (x * x)) - c for x in z]
end

"""
    tail_correction(s, z, numerics)

The correction `s` of a [`SplineINLADensity`](@ref) at `z`, extrapolated
linearly beyond its knots as R-INLA does ([`GMRFLibSpline`](@ref)). The
log density `s(z) - z²/2` then rises beyond the last knot `zₘₐₓ` while
`z` is below the slope, which happens when the log densities at the last
knots are floored (as at the far configurations of a grid, whose densities
underflow). Under [`ExactNumerics`](@ref) the slope is bounded by the end
knot, `zₘₐₓ` on the right and `zₘᵢₙ` on the left, so that the density
decreases outwards from it.
"""
tail_correction(s::GMRFLibSpline, z::Float64, ::INLACompat) = s(z)
function tail_correction(s::GMRFLibSpline, z::Float64, ::Numerics)
    extrapolated = s(z)
    s.xmin <= z <= s.xmax && return extrapolated
    edge = z > s.xmax ? s.xmax : s.xmin
    value = evaluate(s.spline, edge)
    slope = (extrapolated - value) / (z - edge)
    (z > edge ? slope <= edge : slope >= edge) && return extrapolated
    return fma(z - edge, edge, value)
end

"""
    std_quantile(d, p)

Quantile of the standardised variable (R-INLA's `Pinv`; for a Gaussian, with
the normal quantile function R-INLA's GSL computes, Wichura's AS 241,
[`normal_quantile`](@ref)).
"""
std_quantile(d::GaussianINLADensity, p) = fma(d.sd, normal_quantile(Float64(p)), d.mean)
std_quantile(d::SplineINLADensity, p) = d.quantile(p)

"""
    spline_density(z, logdens, std_mean, std_sd, numerics)

R-INLA's `GMRFLib_density_create` for a spline-corrected Gaussian from points
`(z, log f(z))` of the standardised density: knots are sorted, near-ties (√ε
relative) merged, infinite values dropped, and the correction
`s = log f + z²/2` interpolated by a natural cubic spline (GSL's under
[`INLACompat`](@ref), see [`GMRFLibSpline`](@ref)). A single point gives
N(0, 1).

The tabulation then fixes `log K`, the moments, the mode and the quantile
function. On 45 equispaced points over the knot range, `log f` is
interpolated linearly onto thirds (133 points) and integrated by Simpson's
rule. The mode is the vertex of the parabola through `f` at the three points
around the maximum. The quantile function is a Steffen spline in `logit p` of
the trapezoidal CDF at every third point. Afterwards the integration range
becomes the mean ± 5 sd.
"""
function spline_density(z::AbstractVector, logdens::AbstractVector, std_mean::Real, std_sd::Real, numerics::Numerics)
    z, ℓ = Vector{Float64}(z), Vector{Float64}(logdens)
    if !issorted(z)
        p = sortperm(z)
        z, ℓ = z[p], ℓ[p]
    end
    z, ℓ = unique_relative(z, ℓ, GSL_SQRT_DBL_EPSILON)
    ℓ = ℓ .- gmrflib_max(ℓ)
    length(z) == 1 && return GaussianINLADensity(0.0, 1.0, std_mean, std_sd)
    keep = .!isinf.(ℓ)
    z, ℓ = z[keep], ℓ[keep]
    correction = GMRFLibSpline(z, [fma(0.5, zi * zi, l) for (zi, l) in zip(z, ℓ)], numerics)
    return tabulate_spline_density(correction, z[1], z[end], Float64(std_mean), Float64(std_sd), numerics)
end

# GMRFLib_unique_relative2: collapse runs equal (gsl_fcmp at eps) to their first
# element, keeping the last of each run.
function unique_relative(x, y, eps)
    xs, ys = Float64[], Float64[]
    j = jj = 1
    n = length(x)
    while jj <= n
        while jj + 1 <= n && gsl_approx_equal(x[jj + 1], x[j], eps)
            jj += 1
        end
        push!(xs, x[jj])
        push!(ys, y[jj])
        jj += 1
        j = jj
    end
    return (xs, ys)
end

# GMRFLib_max_value and its index: the larger end point (the last on a tie),
# unless an interior value is strictly larger.
function gmrflib_argmax(x)
    n = length(x)
    n == 1 && return 1
    imax = x[1] > x[n] ? 1 : n
    for i in 2:(n - 1)
        x[i] > x[imax] && (imax = i)
    end
    return imax
end
gmrflib_max(x) = x[gmrflib_argmax(x)]

# 45 equispaced points over [lo, hi], lo + i dx.
function coarse_grid(lo, hi)
    dx = (hi - lo) / (INLA_INTEGRATION_POINTS - 1.0)
    return [fma(Float64(i), dx, lo) for i in 0:(INLA_INTEGRATION_POINTS - 1)]
end

# Points and log densities interpolated linearly onto thirds of the coarse grid.
function fine_grid(x, ℓ)
    np = length(x)
    xf, ℓf = zeros(INLA_INTEGRATION_FINE), zeros(INLA_INTEGRATION_FINE)
    third = 1.0 / 3.0
    for i in 1:(np - 1)
        k = 3 * (i - 1)
        xf[k + 1], ℓf[k + 1] = x[i], ℓ[i]
        xf[k + 2], ℓf[k + 2] = fma(2.0, x[i], x[i + 1]) * third, fma(2.0, ℓ[i], ℓ[i + 1]) * third
        xf[k + 3], ℓf[k + 3] = fma(2.0, x[i + 1], x[i]) * third, fma(2.0, ℓ[i + 1], ℓ[i]) * third
    end
    xf[end], ℓf[end] = x[np], ℓ[np]
    return (xf, ℓf)
end

# The vertex of the parabola through (x, f) at three points, as
# GMRFLib_init_density computes it.
function tabulated_mode(x, f)
    t0x2, t0x1, t1x0 = f[1] * x[3], f[1] * x[2], f[2] * x[1]
    x2t1, x0t2, x1t2 = x[3] * f[2], x[1] * f[3], x[2] * f[3]
    num = fma(-x[2], x1t2, fma(x[1], x0t2, fma(x[3], x2t1, fma(-x[1], t1x0, fma(x[2], t0x1, -(x[3] * t0x2))))))
    den = ((((t0x1 - t0x2) - t1x0) + x2t1) + x0t2) - x1t2
    return (num / den) * 0.5
end

# GMRFLib_init_density for a spline-corrected Gaussian: log f on 45 points
# (normalised to a maximum of 0), interpolated linearly onto 133, Simpson's
# rule for log K and the moments (GMRFLib's dot products), the mode, and the
# trapezoidal CDF at every third point for the quantile function.
function tabulate_spline_density(correction, zmin, zmax, std_mean, std_sd, numerics::Numerics)
    span = zmax - zmin
    x = coarse_grid(zmin, zmax)
    ℓ = if all(z -> correction.xmin <= z <= correction.xmax, x)
        [evaluate(correction.spline, z) + fma(z * z, -0.5, -0.0) for z in x]
    else
        [(correction(z) - 0.5 * (z * z)) - 0.0 for z in x]
    end
    ℓmax = gmrflib_max(ℓ)
    xf, ℓf = fine_grid(x, ℓ .- ℓmax)
    f = amath_exp.(ℓf)
    i = gmrflib_argmax(f)
    mode = (i == 1 || i == length(f)) ? xf[i] : tabulated_mode(xf[(i - 1):(i + 1)], f[(i - 1):(i + 1)])
    w = f .* SIMPSON_WEIGHTS
    x2 = xf .* xf
    m0 = gmrflib_dsum(w)
    m1 = gmrflib_ddot(w, xf) / m0
    m2 = gmrflib_ddot(w, x2) / m0
    m3 = gmrflib_ddot(w, x2 .* xf) / m0
    log_norm_const = amath_log((span / (INLA_INTEGRATION_FINE - 1.0) * m0) / 3.0) + ℓmax
    m1sq = m1 * m1
    # R-INLA's DMAX is C's fmax, which takes 0 for a NaN variance
    sd = sqrt(numerics isa INLACompat ? c_fmax(0.0, m2 - m1sq) : max(m2 - m1sq, 0.0))
    sd2 = sd * sd
    skewness = fma(-m1, m1sq, fma(-(m1 * 3.0), sd2, m3)) / (sd * sd2)
    # Trapezoidal CDF on the fine grid, kept at every third point.
    P = zeros(length(f))
    P[1] = f[1] * 0.5
    for k in 2:length(f)
        P[k] = fma(f[k - 1] + f[k], 0.5, P[k - 1])
    end
    P .*= 1.0 / fma(f[end], 0.5, P[end])
    quantile = GMRFLibSpline(P[1:3:end], xf[1:3:end], numerics; quantile = true)
    return SplineINLADensity(correction, log_norm_const, m1, sd, skewness, fma(sd, -INLA_INTEGRATION_LIMIT, m1),
                             fma(-sd, -INLA_INTEGRATION_LIMIT, m1), std_mean, std_sd, mode, quantile, numerics)
end

"""
    mixture_density(means, sds, std_means, weights, offsets = zeros(length(means));
                    std_sds = sds, scales = ones(length(means)))

R-INLA's density of a mixture of Gaussians (`GMRFLib_density_combine`) from
the components' user-scale means and sds and normalised weights, component
`k` being `(X - std_means[k])/std_sds[k] ~ N(offsets[k], scales[k]²)`
(R-INLA's VB correction shifts the standardised means separately, and that of
the variances scales them; a linear combination's component is centred at
its Laplace mode, offset by its VB-corrected mean): one component is kept
Gaussian; otherwise the mixture is tabulated at 27 fixed standardised knots
around its mean and sd and turned into a [`spline_density`](@ref). The
mixture's moments are summed in two interleaved partial sums, as R-INLA's
vectorised loop sums them.
"""
function mixture_density(means::AbstractVector, sds::AbstractVector, std_means::AbstractVector, weights::AbstractVector,
                         offsets::AbstractVector = zeros(length(means)); std_sds::AbstractVector = sds,
                         scales::AbstractVector = ones(length(means)))
    n = length(means)
    n == 1 && return GaussianINLADensity(offsets[1], scales[1], std_means[1], std_sds[1])
    m1, m2, sw = zeros(2), zeros(2), zeros(2)
    for (q, (μ, σ, p)) in enumerate(zip(means, sds, weights))
        lane = isodd(q) ? 1 : 2
        # the vectorised pairs and the scalar remainder fuse different squares
        s2 = (q < n || iseven(n)) ? fma(μ, μ, σ * σ) : fma(σ, σ, μ * μ)
        m1[lane] = fma(p, μ, m1[lane])
        m2[lane] = fma(p, s2, m2[lane])
        sw[lane] += p
    end
    total = (sw[1] + 0.0) + sw[2]
    mean = ((m1[1] + 0.0) + m1[2]) / total
    # R-INLA's DMAX is C's fmax: a NaN variance (a component's negative one) gives sd 0
    sd = sqrt(c_fmax(0.0, fma(-mean, mean, ((m2[1] + 0.0) + m2[2]) / total)))
    x = [fma(sd, k, mean) for k in MIXTURE_KNOTS]
    dens = zeros(length(x))
    for (σ, m, p, o, t) in zip(std_sds, std_means, weights, offsets, scales)
        a, b = 1.0 / σ, -m / σ
        c = p / σ
        c1, c2 = LOG_INV_SQRT_2PI - amath_log(t), -0.5 / (t * t)
        for (i, xi) in enumerate(x)
            z = fma(a, xi, b) - o
            dens[i] = fma(c, amath_exp(fma(c2 * z, z, c1)), dens[i])
        end
    end
    logdens = amath_log.(dens)
    any(!isfinite, logdens) && (logdens[.!isfinite.(logdens)] .= -floatmax(Float32))
    return spline_density(MIXTURE_KNOTS, logdens, mean, sd, INLACompat())
end
