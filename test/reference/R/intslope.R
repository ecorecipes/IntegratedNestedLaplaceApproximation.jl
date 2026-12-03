## R-INLA's intslope model: random intercepts and slopes per subject with a
## Wishart prior, entering the predictor as gamma_strata * (a + b z).
##   intslope:       Gaussian data, gammas fixed at 1 (the default);
##   intslope_gamma: the same data, the second stratum's gamma estimated.
source(file.path("test", "reference", "R", "golden_io.R"))

set.seed(20270501)
nsubject <- 8
subject <- rep(seq_len(nsubject), each = 6)
n <- length(subject)
strata <- rep(c(1, 2), length.out = n)
z <- round(runif(n, -1, 1), 3)
ab <- cbind(rnorm(nsubject, sd = 0.8), rnorm(nsubject, sd = 0.5))
gam <- c(1, 1.6)
y <- round(0.5 + gam[strata] * (ab[subject, 1] + ab[subject, 2] * z) + rnorm(n, sd = 0.3), 4)
d <- list(y = y, idx = seq_len(n), subject = subject, strata = strata, z = z)

r1 <- golden_inla(y ~ 1 + f(idx, model = "intslope",
                            args.intslope = list(subject = subject, strata = strata, covariates = z)),
                  data = d, family = "gaussian")
write_golden("intslope", inputs = list(data = d), output = golden_extract(r1),
             description = "intslope: random intercepts and slopes per subject (Wishart prior), gammas fixed at 1")

r2 <- golden_inla(y ~ 1 + f(idx, model = "intslope", hyper = list(theta5 = list(fixed = FALSE)),
                            args.intslope = list(subject = subject, strata = strata, covariates = z)),
                  data = d, family = "gaussian")
write_golden("intslope_gamma", inputs = list(data = d), output = golden_extract(r2),
             description = "intslope with the second stratum's gamma estimated (normal(1, 36) prior)")
