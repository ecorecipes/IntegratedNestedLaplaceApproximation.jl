# An inlabru model with a non-linear predictor, fitted by iterated INLA, and
# Monte Carlo predictions of a derived quantity.
using IntegratedNestedLaplaceApproximation, DataFrames, Random

rng = Xoshiro(4)
n = 60
df = DataFrame(x = randn(rng, n), t = 1:n)
df.y = [rand(rng, Poisson(exp(0.5 + exp(-0.3) * x + 0.3 * sin(t / 6)))) for (x, t) in zip(df.x, df.t)]

effects = @inlaformula(~ Intercept(1) + beta(1) + field(t, RW1()))
fit = inla(effects, observation(@inlaformula(y ~ Intercept + exp(beta) * x + field), df; family = Poisson()))
println("INLA runs: ", length(fit.iterations.states), ", converged: ", fit.iterations.converged)
println(fit.summary_fixed)           # beta is the log of the covariate effect

newdata = DataFrame(x = [0.0, 1.0], t = [10, 10])
println(predict(fit, newdata, @inlaformula(~ exp(Intercept + exp(beta) * x + field)); n = 1000))
