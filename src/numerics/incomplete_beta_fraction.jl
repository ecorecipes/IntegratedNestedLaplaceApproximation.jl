# The continued fraction of the incomplete beta function, from Abramowitz &
# Stegun 26.5.8 and the modified Lentz algorithm, for any number type (so that
# log-likelihoods built on it differentiate by ForwardDiff). It replaced a
# version of Numerical Recipes' `betacf` (INLACompatGPL.jl/notes/PLAN.md, decision 5).

"""
    incomplete_beta_fraction(a, b, x)

The continued fraction of the regularised incomplete beta function
(Abramowitz & Stegun 1964, 26.5.8),

    I_x(a, b) = xᵃ(1 - x)ᵇ / (a B(a, b)) · 1/(1 + d₁/(1 + d₂/(1 + ⋯))),
    d₂ₘ₊₁ = -(a + m)(a + b + m) x / ((a + 2m)(a + 2m + 1)),
    d₂ₘ   = m (b - m) x / ((a + 2m - 1)(a + 2m)),

as the value `1/(1 + d₁/(1 + d₂/(1 + ⋯)))`. The fraction `1 + d₁/(1 + ⋯)` is
evaluated forwards by the modified Lentz algorithm (Lentz 1976, Appl. Opt.
15, 668; Thompson & Barnett 1986, J. Comput. Phys. 64, 490), with zero
denominators replaced by the smallest normal number. It converges fast for
`x < (a + 1)/(a + b + 2)`. The iterations go on until the relative change has
been below the double epsilon four times in a row, so that the derivatives of
dual numbers converge too.
"""
function incomplete_beta_fraction(a, b, x)
    T = typeof(one(a) * one(b) * one(x))
    tiny = floatmin(Float64)
    nonzero(v) = abs(primal(v)) < tiny ? tiny + zero(v) : v
    f, C, D = one(T), one(T), zero(T)          # f₀ = b₀ = 1, C₀ = f₀, D₀ = 0
    settled = 0
    for j in 1:20_000
        dj = if isodd(j)
            m = (j - 1) ÷ 2
            -(a + m) * (a + b + m) * x / ((a + 2m) * (a + 2m + 1))
        else
            m = j ÷ 2
            m * (b - m) * x / ((a + 2m - 1) * (a + 2m))
        end
        D = inv(nonzero(1 + dj * D))
        C = nonzero(1 + dj / C)
        Δ = C * D
        f *= Δ
        settled = abs(primal(Δ) - 1) < eps(Float64) ? settled + 1 : 0
        settled >= 4 && break
    end
    return inv(f)
end
