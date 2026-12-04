## The variational-Bayes correction of the latent variances (control.inla's
## control.vb = list(strategy = "variance")), as deterministic runs with DIC,
## WAIC and CPO, and the VB log (control.vb's verbose) for diagnosis:
##   compat_vb_variance_poisson: poisson_iid_rw1's model (two hyperparameters,
##     the rw1's sum-to-zero constraint);
##   compat_vb_variance_poisson_eb: the same with int.strategy = "eb" (one
##     configuration);
##   compat_vb_variance_tokyo: the Tokyo rainfall data, binomial with a cyclic
##     rw1 of the day (scale.model, PC prior).
source(file.path("test", "reference", "R", "golden_io.R"))
criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
vb <- list(strategy = "variance", verbose = TRUE)
vb_log <- function(r) grep("VARIANCE|max.step.sigma|Node\\[", r$logfile, value = TRUE)

g <- jsonlite::fromJSON(file.path("test", "reference", "golden", "poisson_iid_rw1.json"))
d <- as.data.frame(g$inputs$data)
for (eb in c(FALSE, TRUE)) {
    ci <- c(list(control.vb = vb), if (eb) list(int.strategy = "eb"))
    r <- golden_inla(y ~ 1 + x + f(g, model = "iid") + f(t, model = "rw1"), family = "poisson", E = E, data = d,
                     control.compute = criteria, control.inla = ci)
    out <- golden_extract(r)
    out$vb_log <- vb_log(r)
    write_golden(paste0("compat_vb_variance_poisson", if (eb) "_eb" else ""), inputs = list(data = as.list(d)),
                 output = out,
                 description = paste("VB variance correction, Poisson iid + rw1", if (eb) "(int.strategy eb)" else ""))
}

tokyo <- read.csv(file.path("vignettes", "30_seasonal_time_series", "tokyo.csv"))
pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
r <- golden_inla(y ~ -1 + f(time, model = "rw1", cyclic = TRUE, scale.model = TRUE, hyper = pc), family = "binomial",
                 Ntrials = n, data = tokyo, control.compute = criteria, control.inla = list(control.vb = vb))
out <- golden_extract(r)
out$vb_log <- vb_log(r)
write_golden("compat_vb_variance_tokyo", inputs = list(tokyo = as.list(tokyo)), output = out,
             description = "VB variance correction, Tokyo rainfall: binomial with a cyclic, scaled rw1")
