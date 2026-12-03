## R-INLA's model criteria for the poisson_iid_rw1 model of
## taucs_poisson_iid_rw1.R (deterministic runs): DIC, WAIC, CPO/PIT, PO,
## deviance residuals and GCPO, with the stored configurations (which then
## include the leave-one-out moments). The data are those of
## taucs_poisson_iid_rw1.R.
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
                 control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE, po = TRUE, residuals = TRUE,
                                        control.gcpo = list(enable = TRUE)))
write_golden("taucs_poisson_iid_rw1_criteria",
             inputs = list(data = as.list(d),
                           formula = "y ~ 1 + x + f(g, model = \"iid\") + f(t, model = \"rw1\")",
                           family = "poisson", E = "E"),
             output = golden_extract(r),
             description = "Model criteria (DIC, WAIC, CPO/PIT, PO, residuals, GCPO) of poisson_iid_rw1, deterministic")
