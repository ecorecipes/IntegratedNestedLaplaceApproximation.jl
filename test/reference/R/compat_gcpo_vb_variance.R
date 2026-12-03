## GCPO with the VB correction of the variances (control.vb strategy
## "variance"): R-INLA computes each configuration's predictor moments, and the
## covariances within the groups, from the corrected Gaussian approximation.
## poisson_iid_rw1's model as deterministic runs with CPO: GCPO's default
## groups (each observation alone) and level-set groups (num.level.sets = 3).
source(file.path("test", "reference", "R", "golden_io.R"))

g <- jsonlite::fromJSON(file.path("test", "reference", "golden", "poisson_iid_rw1.json"))
d <- as.data.frame(g$inputs$data)
fit <- function(gcpo) {
    golden_inla(y ~ 1 + x + f(g, model = "iid") + f(t, model = "rw1"), family = "poisson", E = E, data = d,
                control.compute = list(cpo = TRUE, control.gcpo = gcpo),
                control.inla = list(control.vb = list(strategy = "variance")))
}
single <- fit(list(enable = TRUE))
groups <- fit(list(enable = TRUE, num.level.sets = 3))
write_golden("compat_gcpo_vb_variance", inputs = list(data = as.list(d)),
             output = list(single = golden_extract(single), groups = golden_extract(groups)),
             description = paste("GCPO (each observation alone, and 3 level sets) with the VB correction of the",
                                 "variances, poisson_iid_rw1's model"))
