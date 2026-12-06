## R-INLA's poisson with counts at exposure 0, where its likelihood drops the
## term y log E and keeps y log λ - log y! (the data of a point process, which
## inlabru gives xpoisson; poisson takes them alike): Poisson counts with a
## covariate and an iid effect, five of them points with E = 0.
##
## Usage (from the package root):
##   Rscript test/reference/R/compat_poisson_zero_exposure.R
source(file.path("test", "reference", "R", "golden_io.R"))
set.seed(20261206)

n <- 40
x <- round(runif(n), 4)
E <- round(runif(n, 0.5, 2), 4)
g <- rep(1:8, 5)
y <- rpois(n, E * exp(0.3 + 0.8 * x))
E[1:5] <- 0
y[1:5] <- c(1, 1, 2, 1, 3)
data <- data.frame(y = y, x = x, E = E, g = g)
r <- golden_inla(y ~ 1 + x + f(g, model = "iid"), family = "poisson", E = E, data = data,
                 control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE))
out <- golden_extract(r)
out[c("marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar", "joint_hyper",
      "configs")] <- NULL
write_golden("compat_poisson_zero_exposure", inputs = list(data = as.list(data)), output = out,
             description = "poisson with an iid effect, five counts at exposure 0 (y log E dropped)")
