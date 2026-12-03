# Geostatistics with an SPDE (Matérn) field: Gaussian observations at
# scattered locations, and predictions at new locations (missing responses).
using IntegratedNestedLaplaceApproximation, DataFrames, Random

rng = Xoshiro(3)
n = 150
s = rand(rng, n, 2)
truth(x, y) = sin(3x) * cos(2y)
df = DataFrame(sx = s[:, 1], sy = s[:, 2])
df.y = [1 + truth(x, y) + 0.2randn(rng) for (x, y) in zip(df.sx, df.sy)]
new = DataFrame(sx = [0.25, 0.5, 0.75], sy = [0.5, 0.5, 0.5], y = missings(Float64, 3))
data = vcat(allowmissing(df), new)

mesh = mesh_2d(s; max_edge = (0.1, 0.3), offset = (0.1, 0.3))
spde = spde2_pcmatern(mesh; prior_range = (0.3, 0.5), prior_sigma = (1.0, 0.5))
r = inla(@inlaformula(y ~ 1 + f((sx, sy), spde; name = "field")), data)
println(r.summary_hyperpar)          # "Range for field", "Stdev for field"
pred = r.summary_fitted_values[(n + 1):end, :]
println("predicted: ", round.(pred.mean; digits = 2), "  truth: ", round.(1 .+ truth.(new.sx, new.sy); digits = 2))
