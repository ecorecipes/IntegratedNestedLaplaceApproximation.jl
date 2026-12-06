## An explicit CCD design (int.strategy = "ccd"): R-INLA's integrated log
## marginal likelihood is then that of the Gaussian with the skewness
## corrections, which with the corrections scaled to sigma+ sigma- = 1 (the
## default, hessian.correct.skewness.only) is the Gaussian approximation. A
## Gaussian AR(1) series, three hyperparameters.
##
## Usage (from the package root):
##   Rscript test/reference/R/compat_ccd_mlik.R
source(file.path("test", "reference", "R", "golden_io.R"))
set.seed(20261206)

n <- 100
x <- as.numeric(arima.sim(list(ar = 0.8), n, sd = 0.5))
y <- round(x + rnorm(n, sd = 0.3), 4)
data <- data.frame(y = y, time = seq_len(n))
r <- golden_inla(y ~ -1 + f(time, model = "ar1"), data = data, control.inla = list(int.strategy = "ccd"))
out <- golden_extract(r)
out[c("marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar", "joint_hyper",
      "summary_linear_predictor", "summary_fitted_values")] <- NULL
write_golden("compat_ccd_mlik", inputs = list(data = as.list(data)), output = out,
             description = "a Gaussian AR(1) series with an explicit CCD design (int.strategy = \"ccd\")")
