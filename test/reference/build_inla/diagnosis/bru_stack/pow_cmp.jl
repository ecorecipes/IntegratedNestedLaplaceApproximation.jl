# R's `^` against Apple's pow, Julia's powers and R_pow's rule (pow_r.R).
#   julia --project=<test env> pow_cmp.jl <dir>
using IntegratedNestedLaplaceApproximation, JSON
using IntegratedNestedLaplaceApproximation: libm_pow
unhex(v) = Float64[parse(Float64, s) for s in v]
r = JSON.parse(read(joinpath(ARGS[1], "pow_r.json"), String))
x = unhex(r["x"])
cnt(f, k) = (ref = unhex(r[k]); count(i -> !isequal(f(x[i]), ref[i]), eachindex(x)))
println("x^-2: libm_pow ", cnt(t -> libm_pow(t, -2.0), "m2"), ", Julia t^-2 ", cnt(t -> t^-2, "m2"), ", 1/(t*t) ", cnt(t -> 1 / (t * t), "m2"), " of ", length(x))
println("x^0.5: libm_pow ", cnt(t -> libm_pow(t, 0.5), "h"), ", sqrt ", cnt(sqrt, "h"))
println("x^4: libm_pow ", cnt(t -> libm_pow(t, 4.0), "p4"), ", Julia t^4 ", cnt(t -> t^4, "p4"), ", t*t*t*t ", cnt(t -> t * t * t * t, "p4"))
println("x^-1: libm_pow ", cnt(t -> libm_pow(t, -1.0), "m1"), ", 1/t ", cnt(t -> 1 / t, "m1"))
println("x^3: libm_pow ", cnt(t -> libm_pow(t, 3.0), "p3"), ", Julia t^3 ", cnt(t -> t^3, "p3"))
println("x^4: (t*t)*(t*t) ", cnt(t -> (t * t) * (t * t), "p4"), ", t*(t*(t*t)) ", cnt(t -> t * (t * (t * t)), "p4"),
        ", Base.power_by_squaring ", cnt(t -> Base.power_by_squaring(t, 4), "p4"))
println("x^3: (t*t)*t ", cnt(t -> (t * t) * t, "p3"), ", Base.power_by_squaring ", cnt(t -> Base.power_by_squaring(t, 3), "p3"))
cr(t, n) = Float64(big(t)^n)
println("x^4: correctly rounded ", cnt(t -> cr(t, 4), "p4"), "; x^3: correctly rounded ", cnt(t -> cr(t, 3), "p3"),
        "; x^-2 correctly rounded ", cnt(t -> Float64(big(t)^-2), "m2"))
rpow(t, y) = y == 2 ? t * t : (abs(t) <= 11 && y == 4) ? t * t * t * t : (abs(t) <= 11 && y == 3) ? t * t * t : libm_pow(t, y)
println("R_pow rule: x^4 ", cnt(t -> rpow(t, 4.0), "p4"), ", x^3 ", cnt(t -> rpow(t, 3.0), "p3"), ", x^-2 ", cnt(t -> rpow(t, -2.0), "m2"),
        ", x^0.5 ", cnt(t -> rpow(t, 0.5), "h"))
