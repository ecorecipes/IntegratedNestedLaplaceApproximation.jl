## Model criteria beyond gaussian_regression and poisson_iid_rw1: a binomial
## likelihood with Ntrials and missing responses (DIC, WAIC, CPO, deviance
## residuals and leave-one-out GCPO), and GCPO with level-set groups for a
## Poisson model, for one observation ("single") and the whole group ("joint").
source(file.path("test", "reference", "R", "golden_io.R"))

set.seed(20261130)
n <- 30
d <- data.frame(x = round(rnorm(n), 4), t = 1:n, Ntrials = sample(5:15, n, replace = TRUE))
d$y <- rbinom(n, d$Ntrials, plogis(-0.3 + 0.7 * d$x + sin(d$t / 4)))
d$y[c(5, 18)] <- NA
r <- golden_inla(y ~ 1 + x + f(t, model = "rw1"), family = "binomial", Ntrials = Ntrials, data = d,
                 control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE, residuals = TRUE,
                                        control.gcpo = list(enable = TRUE)))
write_golden("criteria_binomial",
             inputs = list(data = as.list(d), formula = "y ~ 1 + x + f(t, model = \"rw1\")",
                           family = "binomial", Ntrials = "Ntrials"),
             output = golden_extract(r),
             description = "Binomial with Ntrials, rw1, two NA responses; DIC, WAIC, CPO, residuals, GCPO")

set.seed(20261201)
n <- 24
d <- data.frame(t = 1:n, g = rep(1:6, length.out = n), x = round(rnorm(n), 4))
d$y <- rpois(n, exp(0.5 + 0.4 * d$x + c(-0.5, 0.3, 0.1, 0.4, -0.2, 0)[d$g] + cos(d$t / 5)))
for (type in c("single", "joint")) {
    r <- golden_inla(y ~ 1 + x + f(g, model = "iid") + f(t, model = "rw1"), family = "poisson", data = d,
                     control.compute = list(control.gcpo = list(enable = TRUE, num.level.sets = 3,
                                                                type.cv = type)))
    write_golden(paste0("gcpo_", type),
                 inputs = list(data = as.list(d), formula = "y ~ 1 + x + f(g, model = \"iid\") + f(t, model = \"rw1\")",
                               family = "poisson", gcpo = list(num_level_sets = 3, type_cv = type)),
                 output = golden_extract(r),
                 description = paste("Poisson, iid + rw1; GCPO with num.level.sets = 3, type.cv =", type))
}

## GCPO groups from the latent prior (fixed effects removed).
r <- golden_inla(y ~ 1 + x + f(g, model = "iid") + f(t, model = "rw1"), family = "poisson", data = d,
                 control.compute = list(control.gcpo = list(enable = TRUE, num.level.sets = 3,
                                                            strategy = "prior")))
write_golden("gcpo_prior",
             inputs = list(data = as.list(d), formula = "y ~ 1 + x + f(g, model = \"iid\") + f(t, model = \"rw1\")",
                           family = "poisson", gcpo = list(num_level_sets = 3, strategy = "prior")),
             output = golden_extract(r),
             description = "Poisson, iid + rw1; GCPO groups from the latent prior")

## Candidates restricted by latent overlap: the rw1 has 30 > 24 nodes, so
## only observations at neighbouring times qualify; at most 4 per group.
set.seed(20261202)
n <- 30
d <- data.frame(x = round(rnorm(n), 4), t = 1:n)
d$y <- rpois(n, exp(0.8 + 0.3 * d$x + sin(d$t / 5)))
r <- golden_inla(y ~ 1 + x + f(t, model = "rw1"), family = "poisson", data = d,
                 control.compute = list(control.gcpo = list(enable = TRUE, num.level.sets = 5,
                                                            min.overlap = 1, size.max = 4)))
write_golden("gcpo_overlap",
             inputs = list(data = as.list(d), formula = "y ~ 1 + x + f(t, model = \"rw1\")", family = "poisson",
                           gcpo = list(num_level_sets = 5, min_overlap = 1, size_max = 4)),
             output = golden_extract(r),
             description = "Poisson, rw1 with 30 nodes; GCPO with min.overlap = 1 and size.max = 4")
