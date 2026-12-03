## Cyclic random walks with scale.model = TRUE (GMRFLib_rw_scale):
##   latent_rw_cyclic_scaled: Gaussian data on a 50-point cycle, with a
##                            scaled cyclic rw1 and a scaled cyclic rw2.
source(file.path("test", "reference", "R", "golden_io.R"))

set.seed(20270604)
n <- 50
d <- data.frame(t = 1:n, u = 1:n)
d$y <- round(sin(2 * pi * d$t / n) + 0.5 * cos(4 * pi * d$t / n) + rnorm(n, sd = 0.3), 4)
r <- golden_inla(y ~ 1 + f(t, model = "rw1", cyclic = TRUE, scale.model = TRUE) +
                     f(u, model = "rw2", cyclic = TRUE, scale.model = TRUE),
                 data = d, family = "gaussian")
write_golden("latent_rw_cyclic_scaled",
             inputs = list(data = as.list(d),
                           formula = "y ~ 1 + f(t, rw1, cyclic, scale.model) + f(u, rw2, cyclic, scale.model)"),
             output = golden_extract(r),
             description = "Gaussian data, scaled cyclic rw1 and rw2 on 50 points")
