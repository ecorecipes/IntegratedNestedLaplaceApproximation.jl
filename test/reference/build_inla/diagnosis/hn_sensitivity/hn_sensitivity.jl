# Historical: vignette 06 was replaced in the tutorial suite by 67; the paths are as they were then.
# Is the gap between the plain-Julia detection function and inlabru in
# vignette 06 explained by last-bit differences in exp/log, or is something
# wrong? Not part of the test suite. Run with an environment that has the
# package (dev), GSL, CSV and DataFrames:
#   julia --project=<env> hn_sensitivity.jl <package root>
using IntegratedNestedLaplaceApproximation, GSL, CSV, DataFrames, Printf
using IntegratedNestedLaplaceApproximation: Polyline
const P = IntegratedNestedLaplaceApproximation
const V = joinpath(ARGS[1], "vignettes", "06_distance_sampling")

# ---------------------------------------------------------------- pointwise
println("== 1. Pointwise: Julia's exp/log against the C library's (R's)")
ulps(a, b) = a == b ? 0 : Int(round(abs(a - b) / eps(max(abs(a), abs(b)))))
det = CSV.read(joinpath(V, "detections.csv"), DataFrame)
ds = vcat(det.distance, collect(range(0, 8; length = 2001)))
for σ in (3.0, 5.0, 8.0, 12.0)
    ηj = [log(exp(-0.5 * (d / σ)^2)) for d in ds]
    ηr = [P.libm_log(P.libm_exp(-0.5 * (d / σ)^2)) for d in ds]
    hj = [exp(-0.5 * (d / σ)^2) for d in ds]
    hr = [P.libm_exp(-0.5 * (d / σ)^2) for d in ds]
    dh = count(hj .!= hr); dη = count(ηj .!= ηr)
    @printf("σ = %4.1f: hn differs at %d/%d points (max %d ulp); log(hn) differs at %d (max %d ulp, max abs %.1e)\n",
            σ, dh, length(ds), maximum(ulps.(hj, hr)), dη, maximum(ulps.(ηj, ηr)), maximum(abs.(ηj .- ηr)))
end

println("\n== 2. inlabru's forward difference (step 1e-6) of log(hn) in σ, in each arithmetic")
ε = 1.0e-6
for σ in (3.0, 8.0)
    fj(s, d) = log(exp(-0.5 * (d / s)^2)); fr(s, d) = P.libm_log(P.libm_exp(-0.5 * (d / s)^2))
    Dj = [(fj(σ + ε, d) - fj(σ, d)) / ε for d in det.distance]
    Dr = [(fr(σ + ε, d) - fr(σ, d)) / ε for d in det.distance]
    Dx = [d^2 / σ^3 for d in det.distance]                         # exact derivative
    rel(a, b) = maximum(abs.(a .- b) ./ max.(abs.(b), 1e-300))
    @printf("σ = %4.1f: FD(Julia) vs FD(R) rel. diff %.1e; FD(R) vs exact %.1e; FD(Julia) vs exact %.1e\n",
            σ, rel(Dj, Dr), rel(Dr, Dx), rel(Dj, Dx))
end

# ---------------------------------------------------------------- fits
println("\n== 3. Fits")
hn_julia(distance, sigma) = exp(-0.5 * (distance / sigma)^2)
IntegratedNestedLaplaceApproximation.@inlafunction hn_r(distance, sigma) = exp(-0.5 * (distance / sigma)^2)
# R's arithmetic, then +1 ulp at about 5% of distances (a fixed pseudo-random set)
flip(d) = (hash(d) % 20) == 0
IntegratedNestedLaplaceApproximation.@inlafunction hn_r1ulp(distance, sigma) = (v = exp(-0.5 * (distance / sigma)^2); flip(distance) ? nextfloat(v) : v)
hn_julia1ulp(distance, sigma) = (v = exp(-0.5 * (distance / sigma)^2); flip(distance) ? nextfloat(v) : v)

mesh = TriangleMesh(Matrix(CSV.read(joinpath(V, "mesh_vertices.csv"), DataFrame)),
                    Matrix(CSV.read(joinpath(V, "mesh_triangles.csv"), DataFrame)))
segments = CSV.read(joinpath(V, "transects.csv"), DataFrame)
transects = [Polyline(Matrix(s[:, [:x, :y]])) for s in groupby(segments, :transect)]
spde = spde2_pcmatern(mesh; prior_range = (50, 0.01), prior_sigma = (2, 0.01))
effects = @inlaformula(~ mySPDE((x, y), spde) + sigma(1; prec_linear = 1, marginal = Exponential(8.0)) + Intercept(1))
knots_r = IntervalMesh(collect(0:29) .* 8 ./ 29)   # elementwise, as R computes (0:29) * 8 / 29
knots_v = IntervalMesh((0:29) .* 8 ./ 29)          # as the vignette is written (Julia range arithmetic)
@printf("distances nudged by flip(): %d of %d data distances, %d of 30 knots\n", count(flip, det.distance), nrow(det), count(flip, collect(0:29) .* 8 ./ 29))
@printf("knots differing between the two constructions: %d of 30\n",
        count(collect(0:29) .* 8 ./ 29 .!= collect((0:29) .* 8 ./ 29)))

formula(name) = name === :hn_julia ? @inlaformula(_ ~ mySPDE + log(hn_julia(distance, sigma)) + Intercept + log(2)) :
                name === :hn_r ? @inlaformula(_ ~ mySPDE + log(hn_r(distance, sigma)) + Intercept + log(2)) :
                name === :hn_r1ulp ? @inlaformula(_ ~ mySPDE + log(hn_r1ulp(distance, sigma)) + Intercept + log(2)) :
                @inlaformula(_ ~ mySPDE + log(hn_julia1ulp(distance, sigma)) + Intercept + log(2))
function fitwith(name, knots, numerics)
    obs = observation(formula(name), det; family = :cp, domain = [(:x, :y) => mesh, :distance => knots],
                      samplers = [(:x, :y) => transects])
    t = @elapsed f = inla(effects, obs; numerics, cmin = 0)
    @printf("  fitted %-12s %-8s %-13s in %5.1f s, %d INLA runs\n", name, knots === knots_r ? "R-knots" : "vig-knots",
            nameof(typeof(numerics)), t, length(f.iterations.states))
    return f
end
cols = ("mean", "sd", "0.025quant", "0.5quant", "0.975quant", "mode")
function diffsd(a::DataFrame, b::DataFrame)
    v = [abs(x - y) / s for c in cols for (x, y, s) in zip(a[!, c], b[!, c], b.sd) if isfinite(x) && isfinite(y) && s > 0]
    return isempty(v) ? NaN : maximum(v)
end
function compare(label, a, b)
    @printf("  %-62s fixed+sigma %.1e  hyper %.1e  field %.1e  mlik %.1e\n", label,
            diffsd(a.summary_fixed, b.summary_fixed), diffsd(a.summary_hyperpar, b.summary_hyperpar),
            diffsd(a.summary_random["mySPDE"], b.summary_random["mySPDE"]), abs(a.mlik.integration - b.mlik.integration))
end

compat = INLACompat()
ref = fitwith(:hn_r, knots_r, compat)            # = inlabru bit for bit (stage 2)
println("  summary_fixed rows: ", ref.summary_fixed[!, 1], "; random: ", collect(keys(ref.summary_random)))
pj = fitwith(:hn_julia, knots_r, compat)
rv = fitwith(:hn_r, knots_v, compat)
pv = fitwith(:hn_julia, knots_v, compat)
r1 = fitwith(:hn_r1ulp, knots_r, compat)
println("\n  INLACompat, differences in R's posterior sd (mlik absolute), against R's arithmetic with R's knots (= inlabru):")
compare("plain Julia hn (exp/log last bits only)", pj, ref)
compare("R's hn, vignette's knots (3 knots 1 ulp off)", rv, ref)
compare("plain Julia hn + vignette's knots (the vignette as written)", pv, ref)
compare("R's hn with +1 ulp at ~5% of distances (R's own sensitivity)", r1, ref)

exact = ExactNumerics()
ej = fitwith(:hn_julia, knots_r, exact)
e1 = fitwith(:hn_julia1ulp, knots_r, exact)
println("\n  ExactNumerics (exact derivatives, no forward differences):")
compare("plain Julia hn with +1 ulp at ~5% of distances vs plain", e1, ej)
