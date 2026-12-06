## R-INLA's 2diid, which its documentation calls obsolete: iid2d with a prior
## for each hyperparameter (loggamma(1, 5e-5) for both log precisions,
## normal(0, 0.15) for the correlation's internal value) and each unit's two
## nodes adjacent. With n = 60 it has 120 nodes, 60 units; the data, Gaussian
## observations, cover the first 30. The package fits it as IID2D with those
## priors (its nodes in blocks).
##
## Usage (from the package root):
##   Rscript test/reference/R/latent_2diid.R
source(file.path("test", "reference", "R", "golden_io.R"))
set.seed(1)

m <- 30
u <- matrix(rnorm(2 * m), m) %*% chol(matrix(c(1, 0.6, 0.6, 1), 2))
idx <- rep(1:(2 * m), each = 2)
y <- round(u[cbind(ceiling(idx / 2), 2 - idx %% 2)] + rnorm(4 * m, sd = 0.5), 4)
r <- golden_inla(y ~ 1 + f(idx, model = "2diid", n = 2 * m), data = data.frame(y = y, idx = idx))
out <- golden_extract(r)
out[c("marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar", "joint_hyper",
      "configs", "summary_linear_predictor", "summary_fitted_values")] <- NULL
write_golden("latent_2diid", inputs = list(data = list(y = y, idx = idx), n = 2 * m), output = out,
             description = "2diid (obsolete): Gaussian data on 30 of its 60 units")
