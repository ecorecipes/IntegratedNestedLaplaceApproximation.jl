# Summaries of R-INLA density objects on the user scale or under a monotone
# map (inla_integrate_func and inla_output_detail). Docs:
# docs/src/guide/numerics.md.

# A monotone map F applied to a marginal before summarising it: a
# hyperparameter's HyperTransform (internal to user scale), or an InverseLink
# for fitted values. Maps implement map_value(F, x),
# map_log_derivative(F, x) = log|F′(x)| and map_increasing(F).
map_value(t::HyperTransform, x) = to_user(t, x)
map_log_derivative(t::HyperTransform, x) = log_jacobian(t, x)
map_increasing(::HyperTransform) = true

"""
    gmrflib_ghq(n; compiled = false)

GMRFLib's Gauss–Hermite rule for the kernel `exp(-x²/2)/√(2π)` (nodes in
increasing order, weights summing to one; [`gauss_hermite_rule`](@ref)):
with `compiled` (INLACompat), the nodes and weights R-INLA's build computes,
stored as numbers for the numbers of points R-INLA uses; otherwise, and for
other numbers of points, the Golub–Welsch rule.
"""
gmrflib_ghq(n::Integer; compiled::Bool = false) = compiled ? gauss_hermite_rule(n, INLACompat()) : gauss_hermite_rule(n)

const GHQ15 = gmrflib_ghq(INLA_GHQ_POINTS)
const GHQ15_COMPILED = gmrflib_ghq(INLA_GHQ_POINTS; compiled = true)

# The 15-point rule: R-INLA's under INLACompat.
ghq15(numerics) = numerics isa INLACompat ? GHQ15_COMPILED : GHQ15

# R-INLA's map functions as its summaries evaluate them: F(x) and F′(x),
# with libamath's exp, for map_exp (precisions, ranges, the log link),
# map_exp_scale (exp(s x) and exp(s x)·s), map_probability, map_rho,
# map_phi (with a range), map_group_rho, map_beta and map_interval (range
# transforms), map_dof (`a + exp(x)`) and map_H (the Hurst parameter), and
# otherwise from the map's value and log-derivative.
rinla_map(F, x) = map_value(F, x)
rinla_map_derivative(F, x) = exp(map_log_derivative(F, x))
rinla_map(::LogTransform, x) = amath_exp(x)
rinla_map_derivative(::LogTransform, x) = amath_exp(x)
rinla_map(t::ScaledLogTransform, x) = amath_exp(t.scale * x)
rinla_map_derivative(t::ScaledLogTransform, x) = amath_exp(t.scale * x) * t.scale
rinla_map(::LogitTransform, x) = (e = amath_exp(x); e / (1.0 + e))
rinla_map_derivative(::LogitTransform, x) = (e = amath_exp(x); e / ((1.0 + e) * (1.0 + e)))
rinla_map(::CorrelationTransform, x) = 2.0 / (1.0 + amath_exp(-x)) - 1.0
rinla_map_derivative(::CorrelationTransform, x) = (e = amath_exp(x); 2.0 * e / ((1.0 + e) * (1.0 + e)))
rinla_map(t::ExchangeableTransform, x) = (e = amath_exp(x); (e - 1.0) / (e + t.n - 1.0))
rinla_map_derivative(t::ExchangeableTransform, x) = (e = amath_exp(x); (e * t.n) / ((e + t.n - 1.0) * (e + t.n - 1.0)))
rinla_map(t::ScaledCorrelationTransform, x) = (e = amath_exp(x); t.range * (2.0 * (e / (1.0 + e)) - 1.0))
rinla_map(::PACFTransform, x) = inla_ar_pacf(x)
rinla_map_derivative(::PACFTransform, x) = (e = amath_exp(x); (e + e) / ((1.0 + e) * (1.0 + e)))
rinla_map_derivative(t::ScaledCorrelationTransform, x) = (e = amath_exp(x); ((t.range * 2.0) * e) / ((1.0 + e) * (1.0 + e)))
rinla_map(t::ShiftedLogTransform, x) = t.lower + amath_exp(x)
rinla_map(::HurstTransform, x) = (e = amath_exp(x); 0.5 + 0.5 * e / (1.0 + e))
rinla_map_derivative(::HurstTransform, x) = (e = amath_exp(x); 0.5 * e / ((1.0 + e) * (1.0 + e)))
rinla_map_derivative(::ShiftedLogTransform, x) = amath_exp(x)
function rinla_map(t::RangeTransform, x)
    t.low == t.high && return x
    isinf(t.high) && return t.low + amath_exp(x)
    return t.low + (t.high - t.low) * amath_exp(x) / (1.0 + amath_exp(x))
end
function rinla_map_derivative(t::RangeTransform, x)
    t.low == t.high && return 1.0
    isinf(t.high) && return amath_exp(x)
    e = amath_exp(x)
    return (t.high - t.low) * e / ((1.0 + e) * (1.0 + e))
end

"""
    inla_moments(d, map = nothing)

R-INLA's mean and sd of the marginal `d` on the user scale, or of `F(X)` for
a monotone map `F` (`inla_integrate_func`), and the mode. Without a map they
are the tabulated values. With a map, a Gaussian is integrated with 15-point
Gauss–Hermite quadrature, and a spline density by Simpson's rule on its
45→133-point grid over the mean ± 5 sd; the mode is
[`mapped_mode`](@ref)'s.
"""
function inla_moments(d::INLADensity, F = nothing)
    F === nothing && return (user_mean(d), user_sd(d), user_mode(d))
    if d isa GaussianINLADensity
        xp, wp = GHQ15_COMPILED
        μ, σ = user_mean(d), user_sd(d)
        m1 = m2 = 0.0
        for i in eachindex(xp)
            f = rinla_map(F, fma(σ, xp[i], μ))
            t = wp[i] * f
            m1 += t
            m2 = fma(t, f, m2)
        end
        return (m1, sqrt(c_fmax(0.0, fma(-m1, m1, m2))), mapped_mode(d, F))
    end
    lo, hi = integration_range(d)
    xp = coarse_grid(lo, hi)
    xf, ℓf = fine_grid(xp, std_logpdf(d, xp))
    w = amath_exp.(ℓf) .* SIMPSON_WEIGHTS
    fx = [rinla_map(F, std_to_user(d, x)) for x in xf]
    m0 = gmrflib_dsum(w)
    m1, m2 = gmrflib_ddot(w, fx) / m0, gmrflib_ddot(w, fx .* fx) / m0
    # R-INLA's DMAX is C's fmax, which takes 0 for a NaN variance
    return (m1, sqrt(c_fmax(0.0, fma(-m1, m1, m2))), mapped_mode(d, F))
end

"""
    mapped_mode(d, F)

The mode of `F(X)` for `X` with the marginal density `d` and a monotone map
`F`: `F(x̂)`, where `x̂` maximises `log f(x) - log|F′(x)|`, the log density of
`F(X)` at `F(x)`, as R-INLA with the fixes of the fork `ecorecipes/r-inla`
computes it (`inla_mapped_mode`, inla.c; `compat_mode_search`). Under an
identity map it is the tabulated mode of `X`. (R-INLA's own takes the
vertex of a parabola through three of the points it integrates on, for a
Gaussian its 15 Gauss–Hermite nodes, refined by Newton steps on a spline
through them, which can be far off: for `exp(N(0, 1))`, 0.565 against
`exp(-1)` (`COMPUTE_MODE`, hrue/r-inla#130 item 15).)
"""
function mapped_mode(d::INLADensity, F)
    F isa Union{IdentityTransform, InverseLink{IdentityLink}} && return user_mode(d)
    gaussian = d isa GaussianINLADensity
    point(t) = gaussian ? fma(t, user_sd(d), user_mean(d)) : std_to_user(d, t)
    g(t) = (gaussian ? -0.5 * (t * t) : std_logpdf(d, t)) - amath_log(abs(rinla_map_derivative(F, point(t))))
    t = compat_mode_search(g)
    return rinla_map(F, isnan(t) ? user_mode(d) : point(t))
end

"""
    compat_mode_search(g)

The maximiser of `g(t)` as R-INLA with the fixes searches for the mode of a
mapped marginal over the standardised coordinate `t` (`inla_mapped_mode`,
inla.c): the first largest value on the grid `t = (k - 200 + 200s)/25`,
`k = 0, …, 400`, with the shift `s` moved by ±1 while that value is at an
end (at most 100 times), then golden-section search between its neighbours
to `10⁻¹²` relative (at most 200 steps), in R-INLA's arithmetic (`fma` where
its build fuses). `NaN` if no value exceeds `-Inf`.
"""
function compat_mode_search(g)
    grid(k, shift) = Float64(k - 200 + 200 * shift) / 25.0
    function grid_argmax(shift)
        imax, gmax = -1, -Inf
        for k in 0:400
            v = g(grid(k, shift))
            if v > gmax
                gmax, imax = v, k
            end
        end
        return imax
    end
    shift = 0
    imax = grid_argmax(shift)
    for _ in 1:100
        (imax < 0 || 0 < imax < 400) && break
        shift += imax == 0 ? -1 : 1
        imax = grid_argmax(shift)
    end
    imax < 0 && return NaN
    φ = 0.6180339887498949                       # (√5 - 1)/2
    a, b = grid(max(imax - 1, 0), shift), grid(min(imax + 1, 400), shift)
    c, d = fma(-φ, b - a, b), fma(φ, b - a, a)
    gc, gd = g(c), g(d)
    for _ in 1:200
        b - a > 1e-12 * max(1.0, max(abs(a), abs(b))) || break
        if gc > gd
            b, d, gd = d, c, gc
            c = fma(-φ, b - a, b)
            gc = g(c)
        else
            a, c, gc = c, d, gd
            d = fma(φ, b - a, a)
            gd = g(d)
        end
    end
    return 0.5 * (a + b)
end

"""
    inla_quantiles(d, p, map = nothing)

Quantiles of `X` (or of `F(X)`) at probabilities `p`, from the standardised
quantile function (with `1 - p` for a decreasing map).
"""
function inla_quantiles(d::INLADensity, p, F = nothing)
    increasing = F === nothing || map_increasing(F)
    return [(x = std_to_user(d, inla_std_quantile(d, increasing ? pk : 1.0 - pk)); F === nothing ? x : rinla_map(F, x))
            for pk in p]
end

"""
    inla_probability(d, c, map = nothing)

`P(X ≤ c)` (or `P(F(X) ≤ c)`) as the inverse of [`inla_quantiles`](@ref): the
largest probability whose quantile is at most `c`, found by bisection in
`logit p`, so that the probability at a reported quantile is its level
(0 and 1 beyond the quantiles of `p = e^{∓40}`). R-INLA's own probabilities
(`GMRFLib_density_P`) solve this by a Newton iteration whose step is wrong
for its spline densities.
"""
function inla_probability(d::INLADensity, c::Real, F = nothing)
    q(t) = only(inla_quantiles(d, (1.0 / (1.0 + exp(-t)),), F))
    lo, hi = -40.0, 40.0
    q(lo) > c && return 0.0
    q(hi) <= c && return 1.0
    while true
        mid = (lo + hi) / 2
        lo < mid < hi || break
        q(mid) <= c ? (lo = mid) : (hi = mid)
    end
    return 1.0 / (1.0 + exp(-lo))
end

# The standardised quantile under INLACompat, a Gaussian's with GSL's normal
# quantile (gsl_cdf_ugaussian_Pinv, numerical_libraries).
inla_std_quantile(d::INLADensity, p) = std_quantile(d, p)
inla_std_quantile(d::GaussianINLADensity, p) = fma(d.sd, gsl_cdf_ugaussian_Pinv(Float64(p)), d.mean)

"""
    inla_kld(d)

R-INLA's `kld` column: the symmetric Kullback–Leibler divergence between
`N(std_mean, std_sd²)` (the exact mixture moments) and the Gaussian with the
tabulated user mean and sd (`mkld_sym`, in its compiled order of operations).
"""
function inla_kld(d::INLADensity)
    a_m, a_s = fma(d.std_sd, 0.0, d.std_mean), d.std_sd * 1.0
    b_m, b_s = user_mean(d), user_sd(d)
    v = b_s * b_s
    t = fma(a_m, a_m, -fma(b_m, a_m + a_m, fma(v, 2.0 * amath_log(a_s / b_s), -(b_m * b_m))))
    kl_ab = fma(t * (1.0 / v), 0.5, ((a_s * a_s - v) / v) * 0.5)
    u = a_s * a_s
    t = fma(b_m + b_m, a_m, fma(-a_m, a_m, (2.0 * amath_log(b_s / a_s)) * u)) - b_m * b_m
    kl_ba = fma(-(t * (1.0 / u)), 0.5, ((b_s * b_s - u) / u) * 0.5)
    return c_fmax((kl_ba + kl_ab) * 0.5, 0.0)            # DMAX, C's fmax: zero for NaN too
end

"""
    inla_marginal_grid(d, map = nothing)

R-INLA's tabulated marginal: `(x, density)` at the quantiles of
[`LAYOUT_PROBABILITIES`](@ref), on the user scale or mapped by `F` (with the
density divided by `|F′|`).
"""
function inla_marginal_grid(d::INLADensity, F = nothing)
    z = [inla_std_quantile(d, p) for p in LAYOUT_PROBABILITIES]
    x = [std_to_user(d, zi) for zi in z]
    dens = amath_exp.(std_logpdf(d, z)) ./ d.std_sd
    F === nothing && return (x = x, density = dens)
    return (x = [rinla_map(F, xi) for xi in x],
            density = [dens[i] / abs(rinla_map_derivative(F, x[i])) for i in eachindex(x)])
end

"""
    tabulated_summary(d, map = nothing; quantiles = (0.025, 0.5, 0.975))

R-INLA's summary row for a marginal `d` (of `map(X)` for a monotone map),
`(mean, sd, quantiles, mode, kld)`, as R-INLA's program computes it from its
tabulation of the density (`inla_integrate_func` and `inla_output_detail`;
see [`inla_moments`](@ref), [`inla_quantiles`](@ref) and
[`inla_kld`](@ref)). [`exact_summary`](@ref) computes it exactly.
"""
function tabulated_summary(d::INLADensity, F = nothing; quantiles = (0.025, 0.5, 0.975))
    mean, sd, mode = inla_moments(d, F)
    return (mean = mean, sd = sd, quantiles = inla_quantiles(d, collect(quantiles), F), mode = mode, kld = inla_kld(d))
end
