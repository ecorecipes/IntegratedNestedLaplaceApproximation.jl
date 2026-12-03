# Brent's minimiser, from the public-domain `fmin.f` of Forsythe, Malcolm and
# Moler (Computer Methods for Mathematical Computations, 1977; netlib/fmm),
# itself Brent's ALGOL procedure `localmin` (Algorithms for Minimization
# without Derivatives, 1973, ch. 5): ExactNumerics' (`hpd_interval`, the bru line
# search), and INLACompat's `brent_minimize` without INLACompatGPL, whose port
# of R's `optimize()` (which derives from `fmin.f`) it replaces.

"""
    brent_fmin(f, a, b; tol = eps()^0.25)

An approximation to the minimiser of `f` on `[a, b]` by golden-section search
and successive parabolic interpolation (Brent 1973), as `fmin.f` computes
it, in plain double arithmetic. `f` is never evaluated at two points closer
than `√ϵ |x| + tol/3`, `ϵ` the unit roundoff; for a unimodal `f` the result is
within `3√ϵ |x| + tol` of the minimiser.
"""
function brent_fmin(f, ax::Real, bx::Real; tol::Real = eps()^0.25)
    golden = 0.5 * (3.0 - sqrt(5.0))           # the squared inverse of the golden ratio
    rooteps = sqrt(eps() / 2.0)               # √ of the unit roundoff, as fmin.f finds it
    a, b = Float64(ax), Float64(bx)
    v = a + golden * (b - a)
    w = x = v
    d = e = 0.0
    fx = Float64(f(x))
    fv = fw = fx
    while true
        xm = 0.5 * (a + b)
        tol1 = rooteps * abs(x) + tol / 3.0
        tol2 = 2.0 * tol1
        abs(x - xm) <= tol2 - 0.5 * (b - a) && return x
        parabolic = false
        if abs(e) > tol1
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = 2.0 * (q - r)
            q > 0.0 && (p = -p)
            q = abs(q)
            r = e
            e = d
            if abs(p) < abs(0.5 * q * r) && p > q * (a - x) && p < q * (b - x)
                d = p / q                       # a parabolic interpolation step
                u = x + d
                (u - a < tol2 || b - u < tol2) && (d = copysign(tol1, xm - x))
                parabolic = true
            end
        end
        if !parabolic                           # a golden-section step
            e = x >= xm ? a - x : b - x
            d = golden * e
        end
        u = abs(d) >= tol1 ? x + d : x + copysign(tol1, d)
        fu = Float64(f(u))
        if fu <= fx
            u >= x ? (a = x) : (b = x)
            v, fv = w, fw
            w, fw = x, fx
            x, fx = u, fu
        else
            u < x ? (a = u) : (b = u)
            if fu <= fw || w == x
                v, fv = w, fw
                w, fw = u, fu
            elseif fu <= fv || v == x || v == w
                v, fv = u, fu
            end
        end
    end
end
