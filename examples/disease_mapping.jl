# Disease mapping on a lattice of areas with the BYM2 model (Riebler et al.,
# 2016): observed counts with expected counts E.
using IntegratedNestedLaplaceApproximation, DataFrames, Random, SparseArrays

rng = Xoshiro(2)
nr, nc = 8, 8
idx(i, j) = (i - 1) * nc + j
I, J = Int[], Int[]
for i in 1:nr, j in 1:nc
    i < nr && (push!(I, idx(i, j)); push!(J, idx(i + 1, j)))
    j < nc && (push!(I, idx(i, j)); push!(J, idx(i, j + 1)))
end
n = nr * nc
W = sparse(vcat(I, J), vcat(J, I), 1.0, n, n)           # rook adjacency

spatial = [sin(i / 2) + cos(j / 3) for i in 1:nr for j in 1:nc]
df = DataFrame(region = 1:n, E = rand(rng, 20:60, n), x = randn(rng, n))
df.y = [rand(rng, Poisson(E * exp(-0.2 + 0.2x + 0.4s))) for (E, x, s) in zip(df.E, df.x, spatial)]

r = inla(@inlaformula(y ~ 1 + x + f(region, BYM2(W))), df; family = Poisson(), E = :E)
println(r.summary_fixed)
println(r.summary_hyperpar)          # "Precision for region", "Phi for region"
relative_risk = exp.(r.summary_random["region"].mean[1:n])
println("relative risks of the first areas: ", round.(relative_risk[1:5]; digits = 2))
