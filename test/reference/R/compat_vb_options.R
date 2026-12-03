## control.vb's options with other values than R-INLA's defaults, on
## poisson_iid_rw1's model (20 rw1 nodes, 4 iid nodes, 2 fixed effects), as
## deterministic runs with DIC, WAIC and CPO:
##   a: the variance strategy with iter.max = 2, hessian.update = 1,
##      hessian.strategy = "partial", and f.enable.limit = c(10, 6, 1024, 768),
##      so that 10 (6) of the rw1's nodes are spread for the mean (variance);
##   b: emergency = 0.05 (the mean correction is abandoned where it moves a
##      node by 0.05 sd), hessian.update = 3, hessian.strategy = "diagonal",
##      and f.enable.limit = c(30, 25, 40, 30), whose maxima cap the limits at
##      20 and 15 per term.
source(file.path("test", "reference", "R", "golden_io.R"))

g <- jsonlite::fromJSON(file.path("test", "reference", "golden", "poisson_iid_rw1.json"))
d <- as.data.frame(g$inputs$data)
criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
fit <- function(vb) {
    golden_inla(y ~ 1 + x + f(g, model = "iid") + f(t, model = "rw1"), family = "poisson", E = E, data = d,
                control.compute = criteria, control.inla = list(control.vb = vb))
}
a <- fit(list(strategy = "variance", iter.max = 2, hessian.update = 1, hessian.strategy = "partial",
              f.enable.limit = c(10, 6, 1024, 768)))
b <- fit(list(strategy = "variance", emergency = 0.05, hessian.update = 3, hessian.strategy = "diagonal",
              f.enable.limit = c(30, 25, 40, 30)))
write_golden("compat_vb_options", inputs = list(data = as.list(d)),
             output = list(a = golden_extract(a), b = golden_extract(b)),
             description = paste("control.vb with iter.max, emergency, f.enable.limit, hessian.update and",
                                 "hessian.strategy set, poisson_iid_rw1's model"))
