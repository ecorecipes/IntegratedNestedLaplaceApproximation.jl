# Interpolating splines for R-INLA's density objects under ExactNumerics,
# written from the textbook formulas: the natural cubic spline (zero second
# derivative at both ends, the tridiagonal system for the second-derivative
# coefficients solved by forward elimination; e.g. Burden & Faires, Numerical
# Analysis, §3.5, Algorithm 3.4) and Steffen's monotone cubic (Steffen 1990,
# Astron. Astrophys. 239, 443: the slopes of eq. 11 inside, the end slopes of
# section 2.2's simplest possibility, the cubic Hermite form of eqs. 2–5;
# GMRFLib's splines have these ends too). They are ExactNumerics' splines
# behind `GMRFLibSpline`, and INLACompat's without INLACompatGPL, whose ports
# of GSL's splines are INLACompat's (`gsl_interpolant`, splines.jl;
# INLACompatGPL.jl/notes/PLAN.md, decision 1).

# Knots that do not decrease or repeat, as GSL checks them (NaN passes, and
# gives NaN values).
increasing_knots(x::Vector{Float64}) = !any(i -> x[i] >= x[i + 1], 1:(length(x) - 1))

# The interval [x[i], x[i + 1]] holding t, the end ones extended.
interval_index(x::Vector{Float64}, t::Real) = clamp(searchsortedlast(x, t), 1, length(x) - 1)

"""
    NaturalInterpolant(x, y)

The natural cubic spline through the points `(x[i], y[i])`, `x` increasing:
on `[xᵢ, xᵢ₊₁]` the value is `aᵢ + bᵢt + cᵢt² + dᵢt³` with `t = u - xᵢ`, the
second derivative continuous and zero at the end knots. Two points give the
straight line. Beyond the knots the end pieces continue.
"""
struct NaturalInterpolant <: AbstractSpline
    x::Vector{Float64}
    a::Vector{Float64}
    b::Vector{Float64}
    c::Vector{Float64}
    d::Vector{Float64}
end

function NaturalInterpolant(x::AbstractVector{<:Real}, y::AbstractVector{<:Real})
    length(x) == length(y) || throw(DimensionMismatch("x and y differ in length"))
    length(x) >= 2 || throw(ArgumentError("a spline needs two knots"))
    xs, a = Vector{Float64}(x), Vector{Float64}(y)
    increasing_knots(xs) || throw(ArgumentError("the knots must increase"))
    n = length(xs) - 1                     # intervals
    h = diff(xs)
    c = zeros(n + 1)                       # c₁ = cₙ₊₁ = 0: natural ends
    m = n - 1                              # interior knots, the unknowns c₂ … cₙ
    if m >= 1
        # Row r (knot r + 1): hᵣ c_r + 2(hᵣ + hᵣ₊₁) cᵣ₊₁ + hᵣ₊₁ cᵣ₊₂ = 3(Δᵣ₊₁ - Δᵣ), Δ the secant slopes.
        diagonal = [2.0 * (h[r] + h[r + 1]) for r in 1:m]
        rhs = [3.0 * ((a[r + 2] - a[r + 1]) / h[r + 1] - (a[r + 1] - a[r]) / h[r]) for r in 1:m]
        for r in 2:m
            factor = h[r] / diagonal[r - 1]
            diagonal[r] -= factor * h[r]
            rhs[r] -= factor * rhs[r - 1]
        end
        c[m + 1] = rhs[m] / diagonal[m]
        for r in (m - 1):-1:1
            c[r + 1] = (rhs[r] - h[r + 1] * c[r + 2]) / diagonal[r]
        end
    end
    b = [(a[i + 1] - a[i]) / h[i] - h[i] * (c[i + 1] + 2.0 * c[i]) / 3.0 for i in 1:n]
    d = [(c[i + 1] - c[i]) / (3.0 * h[i]) for i in 1:n]
    return NaturalInterpolant(xs, a, b, c, d)
end

function evaluate(s::NaturalInterpolant, u::Real)
    i = interval_index(s.x, u)
    t = u - s.x[i]
    return s.a[i] + t * (s.b[i] + t * (s.c[i] + t * s.d[i]))
end

function derivative(s::NaturalInterpolant, u::Real)
    i = interval_index(s.x, u)
    t = u - s.x[i]
    return s.b[i] + t * (2.0 * s.c[i] + 3.0 * s.d[i] * t)
end

function second_derivative(s::NaturalInterpolant, u::Real)
    i = interval_index(s.x, u)
    return 2.0 * s.c[i] + 6.0 * s.d[i] * (u - s.x[i])
end

"""
    SteffenInterpolant(x, y)

Steffen's (1990) monotone cubic interpolant through `(x[i], y[i])`, `x`
increasing: a piecewise cubic Hermite interpolant whose slopes are limited so
that it is monotone wherever the data are, and has no extrema between the
knots but at data extrema. The slopes at the end knots are the end intervals'
secants. Two points give the straight line.
"""
struct SteffenInterpolant <: AbstractSpline
    x::Vector{Float64}
    y::Vector{Float64}
    slope::Vector{Float64}       # the derivative at each knot
end

function SteffenInterpolant(x::AbstractVector{<:Real}, y::AbstractVector{<:Real})
    length(x) == length(y) || throw(DimensionMismatch("x and y differ in length"))
    N = length(x)
    N >= 2 || throw(ArgumentError("a spline needs two knots"))
    xs, ys = Vector{Float64}(x), Vector{Float64}(y)
    increasing_knots(xs) || throw(ArgumentError("the knots must increase"))
    h = diff(xs)
    s = diff(ys) ./ h                                    # secant slopes
    slope = Vector{Float64}(undef, N)
    slope[1], slope[N] = s[1], s[N - 1]                 # the end intervals' secants
    for i in 2:(N - 1)                                  # eq. 11, with p of eq. 6
        p = (s[i - 1] * h[i] + s[i] * h[i - 1]) / (h[i - 1] + h[i])
        slope[i] = (sign(s[i - 1]) + sign(s[i])) * min(abs(s[i - 1]), abs(s[i]), 0.5 * abs(p))
    end
    return SteffenInterpolant(xs, ys, slope)
end

# The cubic on interval i in powers of t = u - xᵢ: y + slopeᵢ t + β t² + α t³.
function steffen_piece(s::SteffenInterpolant, i::Integer)
    h = s.x[i + 1] - s.x[i]
    secant = (s.y[i + 1] - s.y[i]) / h
    α = (s.slope[i] + s.slope[i + 1] - 2.0 * secant) / (h * h)
    β = (3.0 * secant - 2.0 * s.slope[i] - s.slope[i + 1]) / h
    return α, β
end

function evaluate(s::SteffenInterpolant, u::Real)
    i = interval_index(s.x, u)
    α, β = steffen_piece(s, i)
    t = u - s.x[i]
    return s.y[i] + t * (s.slope[i] + t * (β + t * α))
end

function derivative(s::SteffenInterpolant, u::Real)
    i = interval_index(s.x, u)
    α, β = steffen_piece(s, i)
    t = u - s.x[i]
    return s.slope[i] + t * (2.0 * β + 3.0 * α * t)
end

function second_derivative(s::SteffenInterpolant, u::Real)
    i = interval_index(s.x, u)
    α, β = steffen_piece(s, i)
    return 2.0 * β + 6.0 * α * (u - s.x[i])
end
