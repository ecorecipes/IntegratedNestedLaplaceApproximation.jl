## Core latent models with Gaussian data: irregular rw2, scale.model rw1/rw2,
## and ar1. Used for Qprior and normalising-constant parity (M2).
source(file.path("test", "reference", "R", "golden_io.R"))
set.seed(20261126)

## Irregular positions (exact in 3 decimals) for rw2.
n <- 15
s <- cumsum(round(runif(n, 0.2, 1.5), 3))
d1 <- data.frame(s = s, y = round(sin(s) + rnorm(n, sd = 0.3), 4))
r1 <- golden_inla(y ~ 1 + f(s, model = "rw2"), data = d1, family = "gaussian")
write_golden("latent_rw2_irregular",
             inputs = list(data = as.list(d1), formula = "y ~ 1 + f(s, model = \"rw2\")"),
             output = golden_extract(r1),
             description = "Gaussian data, rw2 at irregular positions")

## scale.model = TRUE for rw1 (regular) and rw2 (irregular positions).
m <- 12
d2 <- data.frame(t = rep(1:m, 2), s = rep(cumsum(round(runif(m, 0.5, 2), 3)), 2))
d2$y <- round(0.1 * d2$t + cos(d2$s) + rnorm(2 * m, sd = 0.3), 4)
r2 <- golden_inla(y ~ 1 + f(t, model = "rw1", scale.model = TRUE) +
                      f(s, model = "rw2", scale.model = TRUE),
                  data = d2, family = "gaussian")
write_golden("latent_rw_scaled",
             inputs = list(data = as.list(d2),
                           formula = "y ~ 1 + f(t, rw1, scale.model) + f(s, rw2, scale.model)"),
             output = golden_extract(r2),
             description = "Gaussian data, scaled rw1 (regular) and rw2 (irregular)")

## ar1 with Gaussian data.
k <- 30
x <- as.numeric(arima.sim(list(ar = 0.7), k))
d3 <- data.frame(t = 1:k, y = round(x + rnorm(k, sd = 0.5), 4))
r3 <- golden_inla(y ~ 1 + f(t, model = "ar1"), data = d3, family = "gaussian")
write_golden("latent_ar1",
             inputs = list(data = as.list(d3), formula = "y ~ 1 + f(t, model = \"ar1\")"),
             output = golden_extract(r3),
             description = "Gaussian data, ar1 latent model")
