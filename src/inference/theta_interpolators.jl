# R-INLA's numerical interpolators of the hyperparameters' marginals
# (control.inla's `interpolator`: "ccdintegrate", "nearest", "linear",
# "quadratic", "weighted.distance"): the marginal of θₖ at 31 equally spaced
# and 19 fixed points, each the integral over the other hyperparameters of a
# density interpolated between the design's configurations, or of the
# split-Gaussian approximation ("ccdintegrate"). R-INLA's own code (MIT):
# GMRFLib_ai_marginal_one_hyperparamter and GMRFLib_ai_integrator_func
# (gmrflib/approx-inference.c) and the interpolators of
# approx-inference--classic.c, in the official binary's order of operations
# and fused multiply-adds. The integrals and two of GSL's operations are
# hooks: under INLACompat with INLACompatGPL they are R-INLA's
# (integrator.c's adaptive cubature, GPL; GSL's index of the smallest values
# and LU decomposition), otherwise the package's own. Docs:
# docs/src/guide/numerics.md.

# control.inla's interpolators that integrate over the other hyperparameters.
const INTEGRATED_INTERPOLATORS = (:ccdintegrate, :nearest, :linear, :quadratic, :weighted_distance)

"""
    NumInt(; maxfeval = 100000, relerr = 1e-5, abserr = 1e-6)
    NumInt(control::ControlINLA)

control.inla's `numint.maxfeval`, `numint.relerr` and `numint.abserr` (R-INLA's
defaults): the most evaluations of one integral over the other
hyperparameters, and its relative and absolute error tolerances (either
suffices), for the interpolators that integrate (`ccdintegrate`, `nearest`,
`linear`, `quadratic` and `weighted.distance`).
"""
Base.@kwdef struct NumInt
    maxfeval::Int = 100000
    relerr::Float64 = 1e-5
    abserr::Float64 = 1e-6
end

NumInt(control::ControlINLA) = NumInt(control.numint_maxfeval, control.numint_relerr, control.numint_abserr)

"""
    adapt_integrate(f, xmin, xmax, maxeval, abserr, relerr) -> (value, error, status)

The integral of `f` (a function of a vector, which it must not keep) over
the box from `xmin` to `xmax`, stopping when the error estimate is at most
`abserr`, or `relerr` relative to the integral, or when another subdivision
could exceed `maxeval` evaluations (0: no limit); `status` is 0 when the
tolerance is met. In no dimension it is `f(xmin)`. For
[`INLACompat`](@ref) (R-INLA's interpolated marginals of the
hyperparameters): R-INLA's adaptive cubature (gmrflib/integrator.c,
Gauss–Kronrod in one dimension, Genz and Malik's rule in more) from
INLACompatGPL, or else the package's own (`cubature`: QuadGK's Gauss–Kronrod
quadrature in one dimension, Genz and Malik's rule in more).
"""
adapt_integrate(f::F, xmin, xmax, maxeval::Integer, abserr::Real, relerr::Real) where {F} =
    adapt_integrate(gpl_backend(), f, xmin, xmax, maxeval, abserr, relerr)
adapt_integrate(::MITBackend, f::F, xmin, xmax, maxeval::Integer, abserr::Real, relerr::Real) where {F} =
    cubature(f, xmin, xmax; maxeval, abstol = abserr, reltol = relerr)

"""
    gsl_sort_smallest_index(x, k)

The indices of the `k` smallest values of `x`, in ascending order of the
values, as GSL's `gsl_sort_smallest_index` gives them (which decides the
order of equal values; R-INLA's linear and quadratic interpolators): GSL's
from INLACompatGPL under [`INLACompat`](@ref), or else the package's own
(equal values in the order of their indices).
"""
gsl_sort_smallest_index(x::AbstractVector{Float64}, k::Integer) = gsl_sort_smallest_index(gpl_backend(), x, k)
function gsl_sort_smallest_index(::MITBackend, x::AbstractVector{Float64}, k::Integer)
    p = Int[]
    for i in eachindex(x)
        (length(p) < k || x[i] < x[p[end]]) || continue
        length(p) == k && pop!(p)
        j = searchsortedlast(p, i; by = l -> x[l], lt = (a, b) -> a < b)
        insert!(p, j + 1, i)
    end
    return p
end

# The package's adaptive cubature: QuadGK's Gauss–Kronrod quadrature in one
# dimension; in more, the embedded degree-7 and degree-5 rules of Genz and
# Malik (J. Comput. Appl. Math. 6, 295-302, 1980) on boxes, the box with the
# largest error estimate halved along the axis with the largest fourth
# difference, until the error estimate is within the tolerances or the next
# halving could exceed `maxeval` evaluations (0: no limit).
function cubature(f::F, xmin, xmax; maxeval::Integer = 0, abstol::Real = 0.0, reltol::Real = 1e-8) where {F}
    n = length(xmin)
    n == 0 && return (Float64(f(Float64[])), 0.0, 0)
    lo, hi = Vector{Float64}(xmin), Vector{Float64}(xmax)
    if n == 1
        x = [0.0]
        g(t) = (x[1] = t; Float64(f(x)))
        value, error = quadgk(g, lo[1], hi[1]; rtol = reltol, atol = abstol,
                              maxevals = maxeval > 0 ? maxeval : typemax(Int))
        return (value, error, error <= max(abstol, reltol * abs(value)) ? 0 : -1)
    end
    points = 1 + 4n + 2n * (n - 1) + 2^n
    rule = GenzMalikRule(n)
    work = similar(lo)
    box(c, h) = (genz_malik_rule(f, rule, c, h, work)..., c, h)
    boxes = BinaryHeap(Base.By(b -> -b[2]), [box((lo .+ hi) ./ 2, (hi .- lo) ./ 2)])
    evaluations = points
    value, error = first(boxes)[1], first(boxes)[2]
    while !(error <= max(abstol, reltol * abs(value))) && (maxeval <= 0 || evaluations + 2points <= maxeval)
        worst = pop!(boxes)
        _, _, axis, c, h = worst
        h = copy(h)
        h[axis] /= 2
        left, right = copy(c), copy(c)
        left[axis] -= h[axis]
        right[axis] += h[axis]
        halves = (box(left, h), box(right, h))
        push!(boxes, halves[1])
        push!(boxes, halves[2])
        evaluations += 2points
        value += halves[1][1] + halves[2][1] - worst[1]
        error += halves[1][2] + halves[2][2] - worst[2]
    end
    # the totals summed afresh
    value = sum(b[1] for b in boxes.valtree)
    error = sum(b[2] for b in boxes.valtree)
    return (value, error, error <= max(abstol, reltol * abs(value)) ? 0 : -1)
end

# Genz and Malik's rule on [-1, 1]ⁿ: its abscissae λ, the weights of the
# degree-7 rule and of the embedded degree-5 rule, by orbit (the centre, ±λ₂
# and ±λ₃ on the axes, (±λ₄, ±λ₄) on pairs of axes, (±λ₅, …, ±λ₅)).
struct GenzMalikRule
    w7::NTuple{5, Float64}
    w5::NTuple{4, Float64}
end
function GenzMalikRule(n::Integer)
    return GenzMalikRule(((12824 - 9120n + 400n^2) / 19683, 980 / 6561, (1820 - 400n) / 19683, 200 / 19683,
                          6859 / 19683 / 2^n),
                         ((729 - 950n + 50n^2) / 729, 245 / 486, (265 - 100n) / 1458, 25 / 729))
end

function genz_malik_rule(f::F, rule::GenzMalikRule, c::Vector{Float64}, h::Vector{Float64},
                         x::Vector{Float64}) where {F}
    n = length(c)
    λ2, λ3, λ4, λ5 = sqrt(9 / 70), sqrt(9 / 10), sqrt(9 / 10), sqrt(9 / 19)
    copyto!(x, c)
    centre = f(x)
    s2 = s3 = 0.0
    axis, largest = 1, -Inf
    for i in 1:n
        pair(λ) = (x[i] = c[i] - λ * h[i]; a = f(x); x[i] = c[i] + λ * h[i]; b = f(x); x[i] = c[i]; a + b)
        a2, a3 = pair(λ2), pair(λ3)
        s2 += a2
        s3 += a3
        difference = abs(a2 - 2 * centre - (λ2 / λ3)^2 * (a3 - 2 * centre))
        difference > largest && ((axis, largest) = (i, difference))
    end
    s4 = 0.0
    for i in 1:(n - 1), j in (i + 1):n, si in (-1, 1), sj in (-1, 1)
        x[i] = c[i] + si * λ4 * h[i]
        x[j] = c[j] + sj * λ4 * h[j]
        s4 += f(x)
        x[i], x[j] = c[i], c[j]
    end
    s5 = 0.0
    for corner in 0:(2^n - 1)
        for i in 1:n
            x[i] = c[i] + (isodd(corner >> (i - 1)) ? -λ5 : λ5) * h[i]
        end
        s5 += f(x)
    end
    volume = prod(2 .* h)
    w, v = rule.w7, rule.w5
    i7 = volume * (w[1] * centre + w[2] * s2 + w[3] * s3 + w[4] * s4 + w[5] * s5)
    i5 = volume * (v[1] * centre + v[2] * s2 + v[3] * s3 + v[4] * s4)
    return (i7, abs(i7 - i5), axis)
end

# GMRFLib_interpolator_distance2: the squared distance, fused.
function interpolator_distance2(z::AbstractVector{Float64}, Z::Matrix{Float64}, i::Int)
    d = 0.0
    for k in eachindex(z)
        t = z[k] - Z[k, i]
        d = fma(t, t, d)
    end
    return d
end

# GMRFLib_interpolator_nearest: the value of the nearest configuration (the
# first of equally near ones).
function interpolate_nearest(z, Z::Matrix{Float64}, y::Vector{Float64})
    imin, dist = 1, 0.0
    for i in axes(Z, 2)
        d = interpolator_distance2(z, Z, i)
        if d < dist || i == 1
            dist, imin = d, i
        end
    end
    return y[imin]
end

# GMRFLib_interpolator_wdistance: Shepard's weights exp(-2.77258 d/dz).
function interpolate_wdistance(z, Z::Matrix{Float64}, y::Vector{Float64}, dz::Float64, exp_::E) where {E}
    idz2 = 1.0 / (dz * dz)
    wsum = value = 0.0
    for i in axes(Z, 2)
        d2 = interpolator_distance2(z, Z, i)
        d2 < 0.0 && return y[i]
        w = exp_(-2.77258 * sqrt(d2 * idz2))
        wsum += w
        value = fma(y[i], w, value)
    end
    return value / wsum
end

const FLT_EPSILON = Float64(eps(Float32))

# GMRFLib_interpolator_linear and _quadratic: the plane (with the curvature
# of the standard normal, dz², for `quadratic`) through the ndim + 1 nearest
# configurations (by GSL's index of the smallest), FLT_EPSILON on the
# diagonal of its system, solved by LU decomposition, the value kept between
# the configurations' values.
function interpolate_plane(z, Z::Matrix{Float64}, y::Vector{Float64}, dz::Float64, quadratic::Bool, backend,
                           distances::Vector{Float64}, A::Matrix{Float64} = zeros(length(z) + 1, length(z) + 1),
                           b::Vector{Float64} = zeros(length(z) + 1))
    n = length(z)
    m = n + 1
    for i in axes(Z, 2)
        distances[i] = interpolator_distance2(z, Z, i)
    end
    nearest = gsl_sort_smallest_index(backend, distances, m)
    fill!(A, 0.0)
    ymin = ymax = 0.0
    for i in 1:m
        ii = nearest[i]
        correction = 0.0
        for j in 1:n
            A[i, j] = Z[j, ii]
            if quadratic
                t = Z[j, ii] * dz
                correction += 0.5 * (t * t)
            end
        end
        A[i, m] = 1.0
        A[i, i] += FLT_EPSILON
        b[i] = y[ii] + correction
        ymin, ymax = i == 1 ? (y[ii], y[ii]) : (c_fmin(ymin, y[ii]), c_fmax(ymax, y[ii]))
    end
    solution = solve_plane(backend, A, b)
    value = 0.0
    if quadratic
        # GCC vectorises pairs of terms (each sol·z rounded) and fuses a last odd one
        for i in 1:n
            t = z[i] * dz
            h = (t * t) * 0.5
            term = isodd(n) && i == n ? fma(z[i], solution[i], -h) : solution[i] * z[i] - h
            value += term
        end
    else
        for i in 1:n
            value = fma(solution[i], z[i], value)
        end
        # gsl_vector_max and _min of b, R-INLA's linear bound
        ymin, ymax = gsl_vector_min(b), gsl_vector_max(b)
    end
    value += solution[m]
    return c_fmin(c_fmax(value, ymin), ymax)
end

# The plane's system: by GSL's LU decomposition (the hooks), or, for the
# package's own computations, by Gaussian elimination with partial pivoting
# (a few unknowns, many systems: without LAPACK's overhead).
function solve_plane(backend, A::Matrix{Float64}, b::Vector{Float64})
    if !(backend isa MITBackend)
        LU, p = gsl_lu_decomp!(backend, A)
        return gsl_lu_solve(backend, LU, p, b)
    end
    n = length(b)
    x = copy(b)
    for j in 1:n
        pivot = j
        for i in (j + 1):n
            abs(A[i, j]) > abs(A[pivot, j]) && (pivot = i)
        end
        if pivot != j
            for k in j:n
                A[j, k], A[pivot, k] = A[pivot, k], A[j, k]
            end
            x[j], x[pivot] = x[pivot], x[j]
        end
        for i in (j + 1):n
            l = A[i, j] / A[j, j]
            for k in (j + 1):n
                A[i, k] -= l * A[j, k]
            end
            x[i] -= l * x[j]
        end
    end
    for j in n:-1:1
        t = x[j]
        for k in (j + 1):n
            t -= A[j, k] * x[k]
        end
        x[j] = t / A[j, j]
    end
    return x
end

# GSL's gsl_vector_max and _min: the first NaN, or the largest (smallest) value.
function gsl_vector_max(v::AbstractVector{Float64})
    max = v[1]
    for x in v
        x > max && (max = x)
        isnan(x) && return x
    end
    return max
end
function gsl_vector_min(v::AbstractVector{Float64})
    min = v[1]
    for x in v
        x < min && (min = x)
        isnan(x) && return x
    end
    return min
end

"""
    integrated_theta_marginal(k, mode, configurations, interpolator, numerics; dz = 0.75, numint = NumInt())

R-INLA's marginal of `θₖ` by one of its numerical interpolators, as a
[`SplineINLADensity`](@ref) of `t = (θₖ - θ*ₖ)/sₖ`
(`GMRFLib_ai_marginal_one_hyperparamter`): at 31 values of
`θₖ` equally spaced from `θ*ₖ - 6σₖ⁻sₖ` to `θ*ₖ + 6σₖ⁺sₖ` and at 19 fixed `t`,
the integral, over the box `θ*ᵢ ± 6σᵢ^±sᵢ` of the other hyperparameters
([`adapt_integrate`](@ref), with `numint`'s tolerances, the absolute one
scaled with `exp(-t²/2)`, as the integral falls off), of

* `:ccdintegrate`: the split Gaussian `exp(-½ Σᵢ (zᵢ/σᵢ^±)²)`;
* `:nearest`: `π̃(θ | y)` at the nearest configuration of the design (in `z`);
* `:linear`: the plane through the `m + 1` nearest configurations' `log π̃`;
* `:quadratic`: the same with the curvature of the standard normal (`dz²`);
* `:weighted_distance`: Shepard's interpolation of `log π̃` with weights
  `exp(-2.77258 |z - zⱼ|/dz)`.

`z` are the standardised coordinates ([`ThetaMode`](@ref)); `log π̃` is
relative to the mode's. A point whose integral is not positive (the cubature's
first estimate can be negative) is left out. The official R-INLA took the
absolute tolerance as it is, so that its integrals in the tails stopped at
their first estimate, and floored them at `DBL_MIN`, which could make a
marginal degenerate; the package follows R-INLA with the fixes (fix/118-ccdintegrate-tail-tolerance).
"""
function integrated_theta_marginal(k::Integer, mode::ThetaMode, configurations, interpolator::Symbol,
                                   numerics::Numerics = ExactNumerics(); dz::Real = 0.75, numint::NumInt = NumInt())
    interpolator in INTEGRATED_INTERPOLATORS || throw(ArgumentError("unknown interpolator $interpolator"))
    m = length(mode)
    Z = reduce(hcat, (c.z for c in configurations); init = zeros(m, 0))
    y = [c.log_posterior - mode.log_posterior for c in configurations]
    if numerics isa INLACompat
        return integrated_marginal(Int(k), mode, Z, y, interpolator, Float64(dz), numint, numerics,
                                   gpl_backend(numerics), amath_exp, amath_log)
    end
    return integrated_marginal(Int(k), mode, Z, y, interpolator, Float64(dz), numint, numerics, MITBackend(), exp,
                               log)
end

# GMRFLib_ai_integrator_func: the density at the other hyperparameters `x`
# with θₖ fixed (`fixed[]`), through their z, with its buffers.
struct InterpolatedDensity{B, E}
    mode::ThetaMode
    k::Int
    others::Vector{Int}
    Z::Matrix{Float64}
    y::Vector{Float64}
    interpolator::Symbol
    dz::Float64
    backend::B
    exp::E
    fixed::Base.RefValue{Float64}
    θ::Vector{Float64}
    z::Vector{Float64}
    distances::Vector{Float64}
    A::Matrix{Float64}
    b::Vector{Float64}
end

function (f::InterpolatedDensity)(x::AbstractVector{Float64})
    mode, θ, z = f.mode, f.θ, f.z
    for (j, i) in enumerate(f.others)
        θ[i] = x[j]
    end
    θ[f.k] = f.fixed[]
    # z(θ) as z_from_theta computes it, in place
    for i in eachindex(z)
        t = 0.0
        for j in eachindex(θ)
            t = fma(mode.directions[j, i], θ[j] - mode.θ[j], t)
        end
        z[i] = t * mode.sqrt_eigenvalues[i]
    end
    interpolator = f.interpolator
    value = if interpolator === :nearest
        interpolate_nearest(z, f.Z, f.y)
    elseif interpolator === :weighted_distance
        interpolate_wdistance(z, f.Z, f.y, f.dz, f.exp)
    elseif interpolator === :ccdintegrate
        v = 0.0
        for i in eachindex(z)
            q = z[i] / (z[i] > 0 ? mode.σplus[i] : mode.σminus[i])
            v = fma(-0.5, q * q, v)
        end
        v
    else
        interpolate_plane(z, f.Z, f.y, f.dz, interpolator === :quadratic, f.backend, f.distances, f.A, f.b)
    end
    return f.exp(value)
end

function integrated_marginal(k::Int, mode::ThetaMode, Z::Matrix{Float64}, y::Vector{Float64}, interpolator::Symbol,
                             dz::Float64, numint::NumInt, numerics::Numerics, backend::B, exp_::E,
                             log_::L) where {B, E, L}
    m = length(mode)
    Σ = covariance(mode)
    s = [sqrt(Σ[i, i]) for i in 1:m]
    θmode = mode.θ
    lo = [fma(-(6.0 * mode.σminus[i]), s[i], θmode[i]) for i in 1:m]
    hi = [fma(6.0 * mode.σplus[i], s[i], θmode[i]) for i in 1:m]
    others = [i for i in 1:m if i != k]
    density = InterpolatedDensity(mode, k, others, Z, y, interpolator, dz, backend, exp_, Ref(0.0), zeros(m), zeros(m),
                                  zeros(size(Z, 2)), zeros(m + 1, m + 1), zeros(m + 1))
    extra = (-15.0, -10.0, -7.0, -5.0, -3.0, -2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0,
             15.0)
    fixed = [[lo[k] + (i * (hi[k] - lo[k])) / 30.0 for i in 0:30]; [fma(e, s[k], θmode[k]) for e in extra]]
    t = [[(f - θmode[k]) / s[k] for f in fixed[1:31]]; collect(extra)]
    logdens = map(fixed, t) do f, tf
        density.fixed[] = f
        abserr = numint.abserr * exp_(-0.5 * (tf * tf))
        value, _, _ = adapt_integrate(backend, density, lo[others], hi[others], numint.maxfeval, abserr, numint.relerr)
        value > 0.0 ? log_(value) : -Inf
    end
    return spline_density(t, logdens, θmode[k], s[k], numerics)
end
