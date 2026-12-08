# Exact summaries of marginal densities (ExactNumerics): adaptive quadrature
# over the whole line, quantiles by root finding and modes by maximisation,
# instead of R-INLA's 45-point tabulation (docs/src/design.md, "Two numerics").

"""
    exact_summary(d, F = nothing; quantiles = (0.025, 0.5, 0.975), kld = true)

The summary of the density `d` (see [`tabulated_summary`](@ref)) computed
exactly: moments of `X` (or `F(X)`) by adaptive Gauss–Kronrod quadrature
over the real line, quantiles by solving `P(X ≤ x) = p`, and the mode by
maximising the density of `X` (or of `F(X)`). `kld` is the symmetric
Kullback–Leibler divergence between `d` and the Gaussian with its exact
mean and variance; with `kld = false` it is not computed (`NaN`), for a
summary that leaves it out.
"""
function exact_summary(d::GaussianINLADensity, F = nothing; quantiles = (0.025, 0.5, 0.975), kld::Bool = true)
    μ, σ = user_mean(d), user_sd(d)
    if F === nothing
        return (mean = μ, sd = σ, quantiles = [μ + σ * quantile(Normal(), p) for p in quantiles], mode = μ,
                kld = 0.0)
    end
    logf(x) = -0.5 * ((x - μ) / σ)^2
    return mapped_summary(logf, μ, σ, F, quantiles, x -> μ + σ * quantile(Normal(), x), 0.0)
end

function exact_summary(d::SplineINLADensity, F = nothing; quantiles = (0.025, 0.5, 0.975), kld::Bool = true)
    lo, hi = std_to_user(d, d.correction.xmin), std_to_user(d, d.correction.xmax)
    logf(x) = std_logpdf(d, user_to_std(d, x))
    center = std_to_user(d, d.mean)
    breaks = (-Inf, lo, center, hi, Inf)
    K = integrate(x -> exp(logf(x)), breaks)
    m = integrate(x -> weighted(identity, logf, x), breaks) / K
    v = integrate(x -> weighted(t -> (t - m)^2, logf, x), breaks) / K
    cdf(x) = spline_cdf(logf, breaks, K, x)
    q(p) = solve_cdf(cdf, x -> exp(logf(x)) / K, p, m, sqrt(v))
    divergence = kld ? symmetric_kld(logf, K, m, sqrt(v), breaks) : NaN
    if F === nothing
        mode = maximise(logf, m, sqrt(v))
        return (mean = m, sd = sqrt(v), quantiles = [q(p) for p in quantiles], mode = mode, kld = divergence)
    end
    return mapped_summary(logf, m, sqrt(v), F, quantiles, q, divergence; breaks = breaks)
end

integrate(f, breaks; atol = 0.0) = first(quadgk(f, breaks...; rtol = 1e-12, atol = atol))

# P(X ≤ x) for the density exp(logf)/K, whose normalising constant K was
# integrated over `breaks` (from -∞ to ∞): the density, zero beyond x,
# integrated over the same breaks and x, so that QuadGK maps the line onto
# its nodes as it did for K. Integrating from -∞ to x instead maps the
# interval from x: for x far beyond the density's tabulated range, the mass
# then lies in a sliver of the mapped interval that the nodes miss, and the
# integral is too small.
function spline_cdf(logf, breaks, K, x)
    points = sort!(unique!(push!(collect(Float64, breaks), x)))
    return integrate(t -> t <= x ? exp(logf(t)) : 0.0, points) / K
end

# g(x) e^{logf(x)}, zero where the density underflows (g may overflow there).
weighted(g, logf, x) = (e = exp(logf(x)); e == 0 ? 0.0 : g(x) * e)

# Summary of F(X) for X with (unnormalised) log density `logf`, mean ≈ μ and
# sd ≈ σ, and quantile function `q`.
function mapped_summary(logf, μ, σ, F, quantiles, q, kld; breaks = (-Inf, μ, Inf))
    K = integrate(x -> exp(logf(x)), breaks)
    mean = integrate(x -> weighted(t -> map_value(F, t), logf, x), breaks) / K
    var = integrate(x -> weighted(t -> (map_value(F, t) - mean)^2, logf, x), breaks) / K
    increasing = map_increasing(F)
    qs = [map_value(F, q(increasing ? p : 1 - p)) for p in quantiles]
    xmode = maximise(x -> logf(x) - map_log_derivative(F, x), μ, σ)
    return (mean = mean, sd = sqrt(var), quantiles = qs, mode = map_value(F, xmode), kld = kld)
end

# Solve cdf(x) = p by safeguarded Newton steps from a bracket around μ ± 10σ,
# widened by 10σ at a time.
function solve_cdf(cdf, pdf, p, μ, σ)
    a = bracket_end(x -> cdf(x) > p, μ - 10σ, -10σ, p)
    b = bracket_end(x -> cdf(x) < p, μ + 10σ, 10σ, p)
    x = μ + σ * quantile(Normal(), p)
    x = clamp(x, a, b)
    for _ in 1:100
        fx = cdf(x) - p
        fx > 0 ? (b = x) : (a = x)
        step = fx / pdf(x)
        xnew = x - step
        (isfinite(xnew) && a < xnew < b) || (xnew = (a + b) / 2)
        abs(xnew - x) <= 1e-14 * max(abs(x), σ) && return xnew
        x = xnew
    end
    return x
end

# An end of the bracket of the p-quantile: x, moved by `step` while `beyond(x)`.
function bracket_end(beyond, x, step, p)
    for _ in 1:100
        beyond(x) || return x
        x += step
    end
    error("the $p-quantile cannot be bracketed: the distribution function does not reach $p within 1000 sds " *
          "of the mean")
end

# The maximiser of a unimodal `g` near μ (scale σ): grid search over
# μ ± 8σ, moved by 8σ while the maximum is at an end, then golden-section
# refinement.
function maximise(g, μ, σ)
    xs = range(μ - 8σ, μ + 8σ; length = 401)
    i = argmax([g(x) for x in xs])
    for _ in 1:100
        1 < i < length(xs) && break
        xs = xs .+ (i == 1 ? -8σ : 8σ)
        i = argmax([g(x) for x in xs])
    end
    return golden_section(g, xs, i, σ)
end

# The maximiser of `g` between the neighbours of the grid point xs[i], by
# golden sections to a relative width of 10⁻¹².
function golden_section(g, xs, i, σ)
    a, b = xs[max(1, i - 1)], xs[min(length(xs), i + 1)]
    φ = (sqrt(5) - 1) / 2
    c, d = b - φ * (b - a), a + φ * (b - a)
    gc, gd = g(c), g(d)
    while b - a > 1e-12 * max(abs(a), abs(b), σ)
        if gc > gd
            b, d, gd = d, c, gc
            c = b - φ * (b - a)
            gc = g(c)
        else
            a, c, gc = c, d, gd
            d = a + φ * (b - a)
            gd = g(d)
        end
    end
    return (a + b) / 2
end

# Symmetric KL divergence between the density f = exp(logf)/K and
# g = N(m, s²), ½∫ (f - g)(log f - log g): one quadrature of the sum of the
# two divergences' integrands, each zero where its density underflows, with
# one evaluation of logf at each node. The sum is never negative, but it
# vanishes for near-Gaussian densities, where a relative tolerance alone
# would never be met.
function symmetric_kld(logf, K, m, s, breaks)
    lg(x) = -0.5 * ((x - m) / s)^2 - log(s) + LOG_INV_SQRT_2PI
    function integrand(x)
        l, g = logf(x) - log(K), lg(x)
        ef, eg = exp(l), exp(g)
        return (ef == 0 ? 0.0 : ef * (l - g)) + (eg == 0 ? 0.0 : (g - l) * eg)
    end
    return max(0.0, integrate(integrand, breaks; atol = 1e-12) / 2)
end

"""
    summarise(d, F, numerics; quantiles = (0.025, 0.5, 0.975), kld = true)

The summary of the marginal `d` (of `F(X)` for a monotone map `F`, or of `X`
for `F = nothing`): R-INLA's tabulated summary ([`tabulated_summary`](@ref))
for an [`INLADensity`](@ref) under [`INLACompat`](@ref), the exact summary
([`exact_summary`](@ref)) otherwise, without its `kld` for `kld = false`.
"""
summarise(d::INLADensity, F, ::INLACompat; quantiles = (0.025, 0.5, 0.975), kld::Bool = true) =
    tabulated_summary(d, F; quantiles = quantiles)
summarise(d, F, ::Numerics; quantiles = (0.025, 0.5, 0.975), kld::Bool = true) =
    exact_summary(d, F; quantiles = quantiles, kld = kld)
