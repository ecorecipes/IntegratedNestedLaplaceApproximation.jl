# The port's marginal-mapper arithmetic against R's (marginal_r.R).
#   julia --project=<test env> marginal_cmp.jl <capture dir>
using IntegratedNestedLaplaceApproximation, Distributions, JSON, Printf
using IntegratedNestedLaplaceApproximation: libm_exp, marginal_transform, marginal_derivative
unhex(v) = Float64[parse(Float64, s) for s in v]
d = JSON.parse(read(joinpath(ARGS[1], "marginal_r.json"), String))
c_dn_fma(x) = (x = abs(x); -(fma(0.5 * x, x, 0.918938533204672741780329736406) + 0.0))
c_dn_plain(x) = (x = abs(x); -((0.918938533204672741780329736406 + 0.5 * x * x) + 0.0))
tot = Dict{String, Int}()
n = 0
for s in d
    z = unhex(s["z"]); pn = unhex(s["pn"]); val = unhex(s["val"]); dn = unhex(s["dn"]); ld = unhex(s["ld"]); der = unhex(s["der"])
    global n += length(z)
    jl_pn = [x >= 0 ? logccdf(Normal(), x) : logcdf(Normal(), x) for x in z]
    jl_val = marginal_transform.(Ref(Exponential(1.0)), z)
    jl_dn = logpdf.(Ref(Normal()), z)
    jl_der = marginal_derivative.(Ref(Exponential(1.0)), z, jl_val)
    checks = ("pnorm(log)" => jl_pn .== pn, "qexp∘pnorm (Julia)" => jl_val .== val,
              "dnorm(log) Julia" => jl_dn .== dn, "dnorm(log) C fma" => c_dn_fma.(z) .== dn,
              "dnorm(log) C plain" => c_dn_plain.(z) .== dn,
              "der Julia" => jl_der .== der, "der R-arith (libm exp, R's dn, ld)" => libm_exp.(dn .- ld) .== der,
              "exp Julia on R's dn-ld" => exp.(dn .- ld) .== der)
    for (k, v) in checks
        tot[k] = get(tot, k, 0) + count(.!v)
    end
end
for (k, v) in sort(collect(tot))
    @printf("%-38s differs at %d of %d\n", k, v, n)
end
