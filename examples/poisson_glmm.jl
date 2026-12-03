# A Poisson generalised linear mixed model: a covariate, an iid group effect
# and a random walk in time, with model criteria and posterior samples.
using IntegratedNestedLaplaceApproximation, DataFrames, Random, Statistics

rng = Xoshiro(1)
n = 120
df = DataFrame(x = randn(rng, n), group = rand(rng, 1:8, n), t = repeat(1:30, 4))
u = 0.4 .* randn(rng, 8)
df.y = [rand(rng, Poisson(exp(0.5 + 0.3x + u[g] + 0.5sin(t / 5)))) for (x, g, t) in zip(df.x, df.group, df.t)]

formula = @inlaformula(y ~ 1 + x + f(group, IID()) + f(t, RW1(; precision = PCPrecision(1, 0.01))))
r = inla(formula, df; family = Poisson(), dic = true, waic = true, cpo = true)
println(r.summary_fixed)
println(r.summary_hyperpar)
println("DIC = ", r.dic.dic, ", WAIC = ", r.waic.waic, ", mean log CPO = ", mean(log.(r.cpo.cpo)))

samples = posterior_sample(rng, r, 500)
println("posterior mean of the time effect at t = 10: ", mean(samples["t"][10, :]))
