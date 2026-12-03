#   julia --project=<test env> rmath_cmp.jl <dir of marginal_r.json and rmath_r.json>
# Rmath_jll's pnorm/dnorm (log) against R 4.6.2's (libR) at the
# bru_weights_marginal states, and on random arguments (rmath_r.R).
using Rmath, JSON, Random
println("libRmath: ", Rmath.libRmath)
unhex(v) = Float64[parse(Float64, s) for s in v]
d = JSON.parse(read(joinpath(ARGS[1], "marginal_r.json"), String))
bad_p = bad_d = n = 0
for s in d
    z = unhex(s["z"]); pn = unhex(s["pn"]); dn = unhex(s["dn"])
    global n += length(z)
    global bad_p += count(i -> Rmath.pnorm(z[i], 0.0, 1.0, z[i] < 0, true) != pn[i], eachindex(z))
    global bad_d += count(i -> Rmath.dnorm(z[i], 0.0, 1.0, true) != dn[i], eachindex(z))
end
println("states: pnorm(log) differs $bad_p of $n, dnorm(log) differs $bad_d of $n")
r = JSON.parse(read(joinpath(ARGS[1], "rmath_r.json"), String))
x = unhex(r["x"])
pr = unhex(r["p"])                       # R's probabilities 1/(1 + exp(-x))
for (name, f) in (("pnorm_log_upper", t -> Rmath.pnorm(t, 0.0, 1.0, false, true)),
                  ("pnorm_log_lower", t -> Rmath.pnorm(t, 0.0, 1.0, true, true)),
                  ("dnorm_log", t -> Rmath.dnorm(t, 0.0, 1.0, true)), ("pnorm", t -> Rmath.pnorm(t, 0.0, 1.0, true, false)),
                  ("qnorm", nothing))
    ref = unhex(r[name])
    val = f === nothing ? [Rmath.qnorm(q, 0.0, 1.0, true, false) for q in pr] : f.(x)
    println(rpad(name, 18), "differs at ", count(i -> !isequal(val[i], ref[i]), eachindex(x)), " of ", length(x))
end
