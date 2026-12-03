## Golden model 2: Gaussian regression, one hyperparameter (1-D grid design),
## flat intercept, fixed-effect prior N(0, 1/0.001), criteria and configs.
source(file.path("test", "reference", "R", "golden_io.R"))
set.seed(20261125)
n <- 50
x <- round(rnorm(n), 4)
y <- round(1 + 0.5 * x + rnorm(n), 4)
d <- data.frame(y = y, x = x)
r <- golden_inla(y ~ 1 + x, data = d, family = "gaussian",
                 control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE, po = TRUE))
write_golden("gaussian_regression",
             inputs = list(data = as.list(d), formula = "y ~ 1 + x", family = "gaussian"),
             output = golden_extract(r),
             description = "Gaussian linear regression, n = 50, default priors")
