## A term that enters each observation through two of its nodes, as in the
## predictor-matrix vignette (after Rue, 2025): y_i = 1 + x_i + x_{i-1} + e_i
## with x iid. R-INLA's `A.local` adds x_{i-1} to the index's x_i; the
## package's f(i, IID(); A = I + L), with L the shift by one row, is the same
## model. Its rows do not sum to one, so it is not the projector of
## control.predictor's A (which would scale the intercept).
source(file.path("test", "reference", "R", "golden_io.R"))

set.seed(20261204)
n <- 50
x <- rnorm(n)
y <- 1 + x + c(0, x[-n]) + rnorm(n)
shift <- Matrix::sparseMatrix(i = 2:n, j = 1:(n - 1), x = 1, dims = c(n, n))
fit <- golden_inla(y ~ 1 + f(i, model = "iid", A.local = shift), data = list(y = y, i = 1:n, shift = shift))
write_golden("compat_a_local",
             inputs = list(data = list(y = y, i = 1:n)),
             output = golden_extract(fit),
             description = paste("an iid term entering each observation through its node and the previous one",
                                 "(A.local = shift; the package's f(i, IID(); A = I + shift)), Gaussian data"))
