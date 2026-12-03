# Cubic spline interpolation written from public-domain and published sources:
# the package's own counterparts of R's splinefun, whose ports INLACompatGPL
# holds (src/numerics/r_numerics.jl chooses between them).
#
# * `fmm_spline_coefficients`: the interpolating cubic spline of Forsythe,
#   Malcolm and Moler (1977, Computer Methods for Mathematical Computations,
#   §4.4), subroutine SPLINE (netlib fmm/spline.f, public domain), whose third
#   derivatives at the ends match those of the cubics through the first and
#   the last four points;
# * `hyman_slopes`: Hyman's (1983, SIAM J. Sci. Stat. Comput. 4, 645) filter,
#   which limits the slopes at the knots so that the cubic Hermite interpolant
#   of monotone data is monotone, and `hermite_coefficients`, that interpolant;
# * `spline_values`: FMM's function SEVAL (netlib fmm/seval.f), Horner's rule
#   on the interval of each point, found by a binary search unless the
#   previous point's interval still contains it.
#
# On [xᵢ, xᵢ₊₁] a spline is yᵢ + t(bᵢ + t(cᵢ + t dᵢ)), t = u - xᵢ, and the
# coefficients at the last knot continue the last piece beyond it.

"""
    fmm_spline_coefficients(x, y) -> (b, c, d)

The coefficients of the cubic spline through `(x, y)` (`x` increasing) with
Forsythe, Malcolm and Moler's end conditions (SPLINE, netlib fmm/spline.f):
`bᵢ` is the slope at `xᵢ`, `cᵢ` half the second derivative and `dᵢ` a sixth
of the third derivative on the right. Two points give a straight line.
"""
function fmm_spline_coefficients(x::AbstractVector{Float64}, y::AbstractVector{Float64})
    n = length(x)
    b, c, d = zeros(n), zeros(n), zeros(n)
    if n < 3
        b[1] = (y[2] - y[1]) / (x[2] - x[1])
        b[2] = b[1]
        return b, c, d
    end
    nm1 = n - 1
    # The tridiagonal system for σᵢ = s″(xᵢ)/6: b the diagonal, d the
    # off-diagonal, c the right-hand side.
    d[1] = x[2] - x[1]
    c[2] = (y[2] - y[1]) / d[1]
    for i in 2:nm1
        d[i] = x[i + 1] - x[i]
        b[i] = 2 * (d[i - 1] + d[i])
        c[i + 1] = (y[i + 1] - y[i]) / d[i]
        c[i] = c[i + 1] - c[i]
    end
    # The end conditions: third derivatives from divided differences.
    b[1] = -d[1]
    b[n] = -d[nm1]
    c[1] = 0.0
    c[n] = 0.0
    if n > 3
        c[1] = c[3] / (x[4] - x[2]) - c[2] / (x[3] - x[1])
        c[n] = c[nm1] / (x[n] - x[n - 2]) - c[n - 2] / (x[nm1] - x[n - 3])
        c[1] = c[1] * d[1]^2 / (x[4] - x[1])
        c[n] = -c[n] * d[nm1]^2 / (x[n] - x[n - 3])
    end
    for i in 2:n                                  # forward elimination
        t = d[i - 1] / b[i - 1]
        b[i] = b[i] - t * d[i - 1]
        c[i] = c[i] - t * c[i - 1]
    end
    c[n] = c[n] / b[n]                            # back substitution
    for i in nm1:-1:1
        c[i] = (c[i] - d[i] * c[i + 1]) / b[i]
    end
    # The polynomial coefficients from the σᵢ.
    b[n] = (y[n] - y[nm1]) / d[nm1] + d[nm1] * (c[nm1] + 2 * c[n])
    for i in 1:nm1
        b[i] = (y[i + 1] - y[i]) / d[i] - d[i] * (c[i + 1] + 2 * c[i])
        d[i] = (c[i + 1] - c[i]) / d[i]
        c[i] = 3 * c[i]
    end
    c[n] = 3 * c[n]
    d[n] = d[nm1]
    return b, c, d
end

"""
    hyman_slopes(x, y, slopes)

Hyman's (1983) filter: the slopes at the knots, limited so that the cubic
Hermite interpolant of the monotone data `(x, y)` is monotone. With `S₋` and
`S₊` the secants on either side of a knot (an end knot takes its one secant
for both), a slope where the data increase on both sides is limited to
`[0, 3 min(S₋, S₊)]`, where they decrease to `[-3 min(|S₋|, |S₊|), 0]`, and
elsewhere (a flat secant) to the same bound with the slope's own sign.
"""
function hyman_slopes(x::AbstractVector{Float64}, y::AbstractVector{Float64}, slopes::AbstractVector{Float64})
    n = length(x)
    secant(i) = (y[i + 1] - y[i]) / (x[i + 1] - x[i])
    out = Vector{Float64}(slopes)
    for i in 1:n
        left, right = secant(max(i - 1, 1)), secant(min(i, n - 1))
        bound = 3 * min(abs(left), abs(right))
        rising = left * right > 0 ? right > 0 : out[i] >= 0
        out[i] = rising ? clamp(out[i], 0.0, bound) : clamp(out[i], -bound, 0.0)
    end
    return out
end

"""
    hermite_coefficients(x, y, slopes) -> (c, d)

The coefficients `c` and `d` of the cubic Hermite interpolant with the given
slopes at the knots: on each interval the cubic with the values and slopes
of its ends.
"""
function hermite_coefficients(x::AbstractVector{Float64}, y::AbstractVector{Float64}, slopes::AbstractVector{Float64})
    n = length(x)
    c, d = zeros(n), zeros(n)
    for i in 1:(n - 1)
        h = x[i + 1] - x[i]
        Δ = (y[i + 1] - y[i]) / h
        c[i] = (3Δ - 2slopes[i] - slopes[i + 1]) / h
        d[i] = (slopes[i] + slopes[i + 1] - 2Δ) / h^2
    end
    c[n] = c[n - 1] + 3 * d[n - 1] * (x[n] - x[n - 1])
    d[n] = d[n - 1]
    return c, d
end

"""
    natural_spline_coefficients(x, y) -> (b, c, d)

The coefficients of the natural cubic spline through `(x, y)` (`x`
increasing; [`NaturalInterpolant`](@ref IntegratedNestedLaplaceApproximation.NaturalInterpolant)),
stored as the other splines here: the last knot's continue the spline as
the straight line with its slope there.
"""
function natural_spline_coefficients(x::AbstractVector{Float64}, y::AbstractVector{Float64})
    s = NaturalInterpolant(x, y)
    return [s.b; derivative(s, x[end])], copy(s.c), [s.d; 0.0]
end

"""
    spline_values(x, y, b, c, d, u)

The spline with knots `x` and coefficients `(y, b, c, d)` at the points `u`,
by FMM's SEVAL (netlib fmm/seval.f): Horner's rule on the interval
`[xᵢ, xᵢ₊₁]` that contains the point, kept from the previous point while it
still does, and otherwise found by a binary search; the first piece extends
below `x₁`, and the coefficients at the last knot above it.
"""
function spline_values(x::AbstractVector{Float64}, y::AbstractVector{Float64}, b::AbstractVector{Float64},
                       c::AbstractVector{Float64}, d::AbstractVector{Float64}, u::AbstractVector{Float64})
    n = length(x)
    v = Vector{Float64}(undef, length(u))
    i = 1
    for (l, ul) in enumerate(u)
        i >= n && (i = 1)
        if !(x[i] <= ul <= x[i + 1])
            i, j = 1, n + 1
            while j > i + 1
                k = (i + j) ÷ 2
                ul < x[k] ? (j = k) : (i = k)
            end
        end
        t = ul - x[i]
        v[l] = y[i] + t * (b[i] + t * (c[i] + t * d[i]))
    end
    return v
end
