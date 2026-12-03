# R-INLA's Matérn covariance functions (inla.matern.cov and
# inla.matern.cov.s2, rinla/R/spde.common.R): under INLACompat in R's
# arithmetic, as R computes them (R's `^`, gamma, besselK and qnorm from R's
# nmath, the C library's exp, log, cos and sin, GSL's Legendre polynomials,
# through the hooks; with INLACompatGPL R's bit for bit), otherwise in
# Julia's. Docs: docs/src/guide/spatial.md.

# The functions R's code calls, as R computes them under INLACompat, or
# Julia's.
function matern_r_ops(numerics::Numerics)
    if numerics isa INLACompat
        ops = predictor_ops(numerics)
        return (pow = ops.pow, exp = ops.exp, log = ops.log, cos = ops.cos, sin = ops.sin,
                gamma = x -> rmath_call(:gammafn, Float64(x)),
                besselk = (ν, x) -> rmath_call(:bessel_k, Float64(x), Float64(ν), 1.0),
                qnorm = p -> rmath_call(:qnorm, Float64(p), 0.0, 1.0, true, false),
                qchisq = (p, k) -> rmath_call(:qchisq, Float64(p), Float64(k), true, false),
                legendre = (l, x) -> gsl_sf_legendre_Pl(l, x),
                besselj = (ν, x) -> rmath_call(:bessel_j, Float64(x), Float64(ν)))
    end
    return (pow = ^, exp = exp, log = log, cos = cos, sin = sin, gamma = gamma, besselk = besselk,
            qnorm = p -> quantile(Normal(), p), qchisq = (p, k) -> quantile(Chisq(k), p),
            legendre = legendre_polynomial, besselj = besselj)
end

"""
    matern_cov(ν, κ, x; d = 1, corr = false, norm_corr = false, theta = nothing, epsilon = 1e-8,
               numerics = ExactNumerics())

R-INLA's `inla.matern.cov(nu, kappa, x, d, corr)`: the Matérn covariance
function on ℝᵈ of smoothness `ν` and scale `κ` at the distances `x`, that
of the SPDE model `(κ² - Δ)^{α/2} u = W` with `α = ν + d/2` and `τ = 1`,

    C(x) = 2^{1-ν} / (Γ(ν + d/2) (4π)^{d/2} κ^{2ν}) (κ|x|)^ν K_ν(κ|x|),

or with `corr` the correlation `2^{1-ν}/Γ(ν) (κ|x|)^ν K_ν(κ|x|)`. Below
`κ|x| < epsilon` the function is extrapolated from `epsilon` (as
`1 - b (κ|x|)^{2 min(ν, 1)}`), as R-INLA does. `ν = 0` (the limiting case;
covariance only) and `ν < 0` take R-INLA's formulas; with `corr` and
`ν ≤ 0`, the correlation is `1 - κ|x|/ε` below `ε` and zero beyond. (There
R-INLA assigns the values `1 - κ|x|/ε` of all the distances in turn, a bug,
right only when the distances below `ε` come first.)

With `theta`, the oscillating model of spectral density

    S(w) = 1 / ((2π)^d (κ⁴ + 2κ² cos(πθ) |w|² + |w|⁴)^{(ν + d/2)/2}),

R-INLA's `inla.matern.cov(..., theta)`: its covariance by R-INLA's Riemann
sum of the inverse Fourier transform over 10000 frequencies up to
`1000/max|x|` (with `cos(|x|w)` for `d = 1`, else with `w J₀(|x|w)`, as for
`d = 2`; R-INLA warns that larger `d` are not implemented), divided by its
value at the first distance with `norm_corr` (approximate correlations, for
`x[1] = 0`). `corr` and `epsilon` apply to the Matérn model only.

Under [`INLACompat`](@ref) the values are R's: R's `^`, `gamma` and
`besselK` (and the C library's `cos` and R's `besselJ` for the oscillating
models), with INLACompatGPL bit for bit (or with `INLACompat(fallbacks =
true)` the package's functions).
"""
function matern_cov(ν::Real, κ::Real, x::AbstractVector{<:Real}; d::Integer = 1, corr::Bool = false,
                    norm_corr::Bool = false, theta::Union{Nothing, Real} = nothing, epsilon::Real = 1.0e-8,
                    numerics::Numerics = ExactNumerics())
    theta === nothing || return with_numerics(() -> oscillating_cov_values(ν, κ, x, d, theta, norm_corr, numerics),
                                              numerics)
    return with_numerics(() -> matern_cov_values(ν, κ, x, d, corr, epsilon, numerics), numerics)
end

# inla.matern.cov's oscillating models: the spectral density on 10000
# frequencies w (R's seq), summed as R sums it, frequency by frequency.
function oscillating_cov_values(ν::Real, κ::Real, x::AbstractVector{<:Real}, d::Integer, θ::Real, norm_corr::Bool,
                                numerics::Numerics)
    f = matern_r_ops(numerics)
    ν, κ = Float64(ν), Float64(κ)
    d > 2 && @warn "Dimension > 2 not implemented for oscillating models."
    y = [abs(Float64(xi)) for xi in x]
    w = r_seq(0.0, 1000 / maximum(y), 10000)
    dw = w[2] - w[1]
    oscillation = 2 * f.pow(κ, 2.0) * f.cos(pi * Float64(θ))
    front = 1 / f.pow(2 * pi, Float64(d))
    spectrum = [front / f.pow((f.pow(κ, 4.0) + oscillation * f.pow(wk, 2.0)) + f.pow(wk, 4.0), (ν + d / 2) / 2)
                for wk in w]
    c = d == 1 ? [0.0 * yi + spectrum[1] * dw for yi in y] : [0.0 * yi for yi in y]
    for k in 2:length(w)
        if d == 1
            c .= c .+ [((2 * f.cos(yi * w[k])) * spectrum[k]) * dw for yi in y]
        else
            c .= c .+ [((w[k] * f.besselj(0.0, yi * w[k])) * spectrum[k]) * dw for yi in y]
        end
    end
    return norm_corr ? c .* (1 / c[1]) : c
end

function matern_cov_values(ν::Real, κ::Real, x::AbstractVector{<:Real}, d::Integer, corr::Bool, epsilon::Real,
                           numerics::Numerics)
    f = matern_r_ops(numerics)
    ν, κ, ε = Float64(ν), Float64(κ), Float64(epsilon)
    y = [κ * abs(Float64(xi)) for xi in x]
    ok = y .>= ε
    c = zeros(length(y))
    exponent = ν < 1 ? 2 * ν : 2.0
    if corr
        if ν <= 0
            c[.!ok] .= 1 .- y[.!ok] ./ ε
            return c
        end
        scale = f.pow(2.0, 1 - ν) / f.gamma(ν)
        for i in findall(ok)
            c[i] = scale * f.pow(y[i], ν) * f.besselk(ν, y[i])
        end
        if !all(ok)
            b = (1 - scale * f.pow(ε, ν) * f.besselk(ν, ε)) / f.pow(ε, exponent)
            c[.!ok] .= [1 - b * f.pow(yi, exponent) for yi in y[.!ok]]
        end
        return c
    end
    four_pi = f.pow(4 * pi, d / 2)
    front = f.pow(2.0, 1 - ν) / f.gamma(ν + d / 2) / four_pi / f.pow(κ, 2 * ν)
    for i in findall(ok)
        c[i] = front * f.pow(y[i], ν) * f.besselk(ν, y[i])
    end
    all(ok) && return c
    if ν > 0
        variance = f.gamma(ν) / f.gamma(ν + d / 2) / four_pi / f.pow(κ, 2 * ν)
        scale = f.pow(2.0, 1 - ν) / f.gamma(ν)
        b = (1 - scale * f.pow(ε, ν) * f.besselk(ν, ε)) / f.pow(ε, exponent)
        c[.!ok] .= [variance * (1 - b * f.pow(yi, exponent)) for yi in y[.!ok]]
    elseif ν == 0
        euler = 0.577215664901484
        c[.!ok] .= [2 / f.gamma(d / 2) / four_pi * (-f.log(yi / 2) - euler) for yi in y[.!ok]]
    else
        at_zero = f.pow(2.0, 1 - ν) / f.gamma(ν + d / 2) / four_pi / f.pow(κ, 2 * ν) * f.gamma(ν) * f.pow(2.0, ν - 1)
        at_epsilon = f.pow(2.0, 1 - ν) / f.gamma(ν + d / 2) / four_pi / f.pow(κ, 2 * ν) * f.pow(ε, ν) * f.besselk(ν, ε)
        c[.!ok] .= [at_zero * (1 - yi / ε) + at_epsilon * (yi / ε) for yi in y[.!ok]]
    end
    return c
end

"""
    matern_cov_s2(ν, κ, x; norm_corr = false, theta = 0, freq_max = 40, numerics = ExactNumerics())

R-INLA's `inla.matern.cov.s2(nu, kappa, x, norm.corr, theta, freq.max)`:
the covariance function on the unit sphere, at geodesic distances `x`, of
the model whose spectral coefficients are

    S(k) = (2k + 1) / (4π (κ⁴ + 2κ² cos(πθ) k(k+1) + k²(k+1)²)^{(ν+1)/2}),

summed with the Legendre polynomials `P_k(cos x)` over `k = 0, …, freq_max`.
With `norm_corr`, divided by its value at the first distance (R-INLA's
normalisation, meant for `x[1] = 0`).

Under [`INLACompat`](@ref) the values are R's: R's `^`, the C library's
`cos` and GSL's Legendre polynomials (`gsl_sf_legendre_Pl`, the R package
gsl's), with INLACompatGPL bit for bit.
"""
function matern_cov_s2(ν::Real, κ::Real, x::AbstractVector{<:Real}; norm_corr::Bool = false, theta::Real = 0,
                       freq_max::Integer = 40, numerics::Numerics = ExactNumerics())
    return with_numerics(() -> matern_cov_s2_values(ν, κ, x, norm_corr, theta, freq_max, numerics), numerics)
end

function matern_cov_s2_values(ν::Real, κ::Real, x::AbstractVector{<:Real}, norm_corr::Bool, theta::Real,
                              freq_max::Integer, numerics::Numerics)
    f = matern_r_ops(numerics)
    ν, κ = Float64(ν), Float64(κ)
    y = [f.cos(abs(Float64(xi))) for xi in x]
    oscillation = f.cos(pi * Float64(theta))
    spectrum = [1 / f.pow(f.pow(κ, 4.0) + 2 * f.pow(κ, 2.0) * oscillation * w * (w + 1) +
                          f.pow(Float64(w), 2.0) * f.pow(Float64(w + 1), 2.0), (ν + 1) / 2) / (4 * pi)
                for w in 0:freq_max]
    c = zeros(length(y))
    for k in 0:freq_max
        c .= c .+ (2 * k + 1) .* spectrum[k + 1] .* [f.legendre(k, yi) for yi in y]
    end
    return norm_corr ? c .* (1 / c[1]) : c
end

# The Legendre polynomial P_l(x) by its three-term recurrence.
function legendre_polynomial(l::Integer, x::Real)
    l == 0 && return one(float(x))
    previous, current = one(float(x)), float(x)
    for k in 1:(l - 1)
        previous, current = current, ((2k + 1) * x * current - k * previous) / (k + 1)
    end
    return current
end
