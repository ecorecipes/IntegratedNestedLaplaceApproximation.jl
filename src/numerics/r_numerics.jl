# R's numerical building blocks behind R-INLA's marginal utilities, the tables
# of PC priors that R-INLA computes in R, and inlabru's line search: cubic
# interpolating splines (stats::splinefun and spline, methods "fmm" and
# "hyman"), optimize() (Brent's fmin), the digits of as.character(), gamma(),
# seq(), mean(), sum(), cumsum(), and complex division and multiplication.
# Docs: docs/src/guide/inla.md, docs/src/guide/bru.md.
#
# The splines, optimize() and as.character() are hooks (INLACompatGPL.jl/notes/DESIGN.md): R's own
# code, ported step for step in INLACompatGPL, which reproduces R bit for bit
# once it is loaded, and otherwise the package's implementations from the
# public-domain and published sources R's derive from (fmm_splines.jl,
# brent.jl), which agree with R to rounding. gamma() is R-INLA's Rmath
# (`rmath_gammafn`). seq(), mean(), sum() and cumsum() are R's documented
# arithmetic, the same for both: R's compiled C (R 4.6 built with clang) fuses
# a*b + c into one rounding wherever an expression allows it, which the fma
# calls reproduce; R-level vector arithmetic is not fused. R's exp, log and
# x^0.5 come from the C library, which the callers take from system_libm.jl.

"""
    RSpline(x, y, b, c, d[, backend])

A cubic spline as R stores it: on `[xᵢ, xᵢ₊₁]` the value is
`yᵢ + t(bᵢ + t(cᵢ + t dᵢ))` with `t = u - xᵢ`, and the end pieces extend
beyond the knots. Calling it on a vector evaluates it as R's `spline_eval`
does ([`r_spline_eval`](@ref)): the interval found for one point is kept for
the next one while it still contains it, so a point on a knot can be
evaluated from the interval on its left. Calling it on a number starts
afresh, as R does for a scalar. It is evaluated with the backend its
coefficients were computed with (`gpl_backend()` by default).
"""
struct RSpline
    x::Vector{Float64}
    y::Vector{Float64}
    b::Vector{Float64}
    c::Vector{Float64}
    d::Vector{Float64}
    backend::Union{MITBackend, GPLBackend}
end
RSpline(x, y, b, c, d) = RSpline(x, y, b, c, d, gpl_backend())

(s::RSpline)(u::AbstractVector{<:Real}) = r_spline_eval(s.backend, s.x, s.y, s.b, s.c, s.d, convert(Vector{Float64}, u))
(s::RSpline)(u::Real) = only(s([Float64(u)]))

"""
    r_spline_eval(x, y, b, c, d, u)

The values at the points `u` of the spline with knots `x` and coefficients
`(y, b, c, d)` (see [`RSpline`](@ref)), as R's `spline_eval` computes them:
R's, ported in INLACompatGPL, or else the package's [`spline_values`](@ref)
(FMM's SEVAL, from which R's derives: the same intervals, without R's fused
multiply-adds).
"""
r_spline_eval(x, y, b, c, d, u) = r_spline_eval(gpl_backend(), x, y, b, c, d, u)
r_spline_eval(::MITBackend, x, y, b, c, d, u) = spline_values(x, y, b, c, d, u)

"""
    r_spline_coefficients(x, y, method)

The coefficients `(b, c, d)` of R's `splinefun(x, y, method)` for increasing
`x`: `:fmm`, the spline with Forsythe, Malcolm and Moler's end conditions,
`:natural`, the natural spline, or `:hyman`, the fmm spline's slopes
filtered as Hyman (1983) proposes for monotone `y`. R's, ported in
INLACompatGPL, or else the package's ([`fmm_spline_coefficients`](@ref),
[`natural_spline_coefficients`](@ref), [`hyman_slopes`](@ref),
[`hermite_coefficients`](@ref)), which agree with R's to rounding. (R
evaluates a natural spline left of its first knot as a straight line, which
[`r_spline_eval`](@ref) does not.)
"""
r_spline_coefficients(x, y, method::Symbol) = r_spline_coefficients(gpl_backend(), x, y, method)
function r_spline_coefficients(::MITBackend, x, y, method::Symbol)
    method === :natural && return natural_spline_coefficients(x, y)
    b, c, d = fmm_spline_coefficients(x, y)
    method === :fmm && return b, c, d
    b = hyman_slopes(x, y, b)
    return (b, hermite_coefficients(x, y, b)...)
end

"""
    r_spline_derivative(s::RSpline)

The first derivative of `s` as R's `splinefun(...)(x, deriv = 1)` evaluates
it: the same evaluation with the coefficients `(b, 2c, 3d, 0)`.
"""
r_spline_derivative(s::RSpline) = RSpline(s.x, s.b, 2 .* s.c, 3 .* s.d, zeros(length(s.x)), s.backend)

"""
    r_splinefun(x, y; method = :fmm)

R's `splinefun(x, y, method)` for `:fmm` or `:hyman` (`y` monotone), an
[`RSpline`](@ref): the points are sorted and tied abscissae collapsed to the
mean of their values first (`regularize.values`), and the coefficients are
[`r_spline_coefficients`](@ref).
"""
function r_splinefun(x::AbstractVector{<:Real}, y::AbstractVector{<:Real}; method::Symbol = :fmm)
    method in (:fmm, :hyman) || throw(ArgumentError("method must be :fmm or :hyman, not :$method"))
    xs, ys = regularize_values(Float64.(x), Float64.(y))
    length(xs) >= 2 || throw(ArgumentError("a spline needs at least two points"))
    if method === :hyman
        dy = diff(ys)
        (all(>=(0), dy) || all(<=(0), dy)) || throw(ArgumentError("'y' must be increasing or decreasing"))
    end
    backend = gpl_backend()
    return RSpline(xs, ys, r_spline_coefficients(backend, xs, ys, method)..., backend)
end

function regularize_values(x::Vector{Float64}, y::Vector{Float64})
    if !issorted(x)
        o = sortperm(x; alg = Base.Sort.DEFAULT_STABLE)
        return regularize_values(x[o], y[o])
    end
    allunique(x) && return x, y
    ux = unique(x)
    return ux, [r_mean(y[x .== u]) for u in ux]
end

"""
    r_spline(x, y; n, xmin, xmax, method = :fmm)

R's `spline()`: the spline through `(x, y)` evaluated at `n` points from
`xmin` to `xmax` (R's `seq.int`).
"""
function r_spline(x, y; n::Integer, xmin::Real, xmax::Real, method::Symbol = :fmm)
    xout = r_seq_int(Float64(xmin), Float64(xmax), n)
    return xout, r_splinefun(x, y; method)(xout)
end

"""
    r_seq_int(from, to, n)

R's `seq.int(from, to, length.out = n)` (compiled C: fused multiply-adds).
"""
function r_seq_int(from::Float64, to::Float64, n::Integer)
    n == 1 && return [from]
    by = (to - from) / (n - 1)
    return [i == 0 ? from : i == n - 1 ? to : fma(Float64(i), by, from) for i in 0:(n - 1)]
end

"""
    r_seq(from, to, n)

R's `seq(from, to, length.out = n)` (`seq.default`, R arithmetic).
"""
function r_seq(from::Float64, to::Float64, n::Integer)
    n <= 2 && return [from, to][1:n]
    from == to && return fill(from, n)
    by = (to - from) / (n - 1)
    return vcat(from, [from + i * by for i in 1:(n - 2)], to)
end

"""
    r_mean(x)

R's `mean()` of doubles: the sum divided by `n`, then corrected by the mean
residual in a second pass.
"""
function r_mean(x::AbstractVector{Float64})
    n = length(x)
    s = 0.0
    for xi in x
        s += xi
    end
    s /= n
    if isfinite(s)
        t = 0.0
        for xi in x
            t += xi - s
        end
        s += t / n
    end
    return s
end

# R's cumsum(): sequential accumulation (Julia's cumsum is pairwise).
function r_cumsum(x::AbstractVector{Float64})
    out = similar(x)
    s = 0.0
    for (i, xi) in enumerate(x)
        s += xi
        out[i] = s
    end
    return out
end

# R's sum(): sequential accumulation (long double is double on this platform).
function r_sum(x)
    s = 0.0
    for xi in x
        s += xi
    end
    return s
end

"""
    r_complex_divide(z, c)

R's `z / c` for a complex `z` and a double `c`: R makes `c` complex and
divides as C99 does (the algorithm of the C standard's Annex G, G.5.1, which
the compiler's runtime implements: both operands scaled by a power of two,
then `(a c + b d)/(c² + d²)` and `(b c - a d)/(c² + d²)`), not part by part.
"""
function r_complex_divide(z::Complex{Float64}, c::Float64)
    a, b = reim(z)
    d = 0.0
    k = 0
    m = max(abs(c), abs(d))
    if isfinite(m) && !iszero(m)
        k = exponent(m)
        c, d = ldexp(c, -k), ldexp(d, -k)
    end
    denom = c * c + d * d
    return complex(ldexp((a * c + b * d) / denom, -k), ldexp((b * c - a * d) / denom, -k))
end

"""
    r_complex_multiply(x, y)

R's `x * y` for complex numbers: C99's product `(ac - bd) + (ad + bc)i`, each
product rounded (not fused).
"""
r_complex_multiply(x::Complex{Float64}, y::Complex{Float64}) =
    complex(real(x) * real(y) - imag(x) * imag(y), real(x) * imag(y) + imag(x) * real(y))

"""
    brent_minimize(f, lower, upper; tol = eps()^0.25)

The minimiser of `f` on `[lower, upper]` by Brent's golden-section and
parabolic search, as R's `optimize()` finds it (inlabru's line search,
R-INLA's `inla.mmarginal` and `inla.hpdmarginal`), for
[`INLACompat`](@ref): R's `Brent_fmin`, ported step for step in
INLACompatGPL, or else [`brent_fmin`](@ref), netlib's `fmin`, from which
R's derives, without R's fused multiply-adds.
"""
brent_minimize(f, lower::Real, upper::Real; tol::Real = eps()^0.25) =
    brent_minimize(gpl_backend(), f, Float64(lower), Float64(upper), Float64(tol))
brent_minimize(::MITBackend, f, lower::Float64, upper::Float64, tol::Float64) = brent_fmin(f, lower, upper; tol = tol)

"""
    r_character_value(x)

The double that R's `as.numeric(as.character(x))` returns, for the tables
R-INLA's R code writes for its program ([`rinla_bym2_phi_table`](@ref)) and
the points of a `table:` prior ([`TablePrior`](@ref)), which R writes as text:
R's, whose `as.character` writes at most 15 significant digits, as many as
R's `scientific()` (format.c, ported in INLACompatGPL) finds in double
arithmetic, so that its rounding can carry into the last digit kept; or
else `x` correctly rounded to 15 significant digits.
"""
r_character_value(x::Float64) = r_character_value(gpl_backend(), x)
r_character_value(::MITBackend, x::Float64) =
    isfinite(x) ? Float64(round(BigFloat(x; precision = 256); sigdigits = 15)) : x

"""
    r_gammafn(x)

`Γ(x)` as R-INLA's program computes it with its Rmath (`gammafn`; the PC
prior of the Weibull's shape): [`rmath_gammafn`](@ref).
"""
r_gammafn(x::Float64) = rmath_gammafn(x)
