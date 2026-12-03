## Poisson GLMM with exposure E, a covariate, an iid group effect and an rw1
## time effect (sum-to-zero constraint, diagonal = 1e-4 ridge). Two
## hyperparameters (2-D grid design), VB mean correction, criteria, configs.
source(file.path("test", "reference", "R", "golden_io.R"))
set.seed(20261125)
n <- 20
d <- data.frame(
    t = 1:n,
    g = rep(1:4, length.out = n),
    x = round(rnorm(n), 4),
    E = round(runif(n, 0.5, 2), 4)
)
eta <- 0.3 + 0.5 * d$x + c(-0.4, 0.1, 0.2, 0.1)[d$g] + sin(d$t / 3)
d$y <- rpois(n, d$E * exp(eta))
r <- golden_inla(y ~ 1 + x + f(g, model = "iid") + f(t, model = "rw1"),
                 family = "poisson", E = E, data = d,
                 control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE))
write_golden("poisson_iid_rw1",
             inputs = list(data = as.list(d),
                           formula = "y ~ 1 + x + f(g, model = \"iid\") + f(t, model = \"rw1\")",
                           family = "poisson", E = "E"),
             output = golden_extract(r),
             description = "Poisson with E, covariate, iid(g, 4 levels) and rw1(t, n = 20)")
