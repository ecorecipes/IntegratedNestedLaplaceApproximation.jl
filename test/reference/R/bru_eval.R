## inlabru's `<label>_eval()` in a predictor: a component evaluated at inputs
## other than its own.
##   bru_eval: Gaussian observations of a smooth function at the two ends of
##             each segment, `y ~ Intercept + field + field_eval(x2)`, the
##             field an rw2 effect on a 1-D mesh (x the first end, x2 the
##             second). inlabru 2.15.0.9007 evaluates `<label>_eval` in an
##             observation model's predictor only with its legacy "pandemic"
##             linearisation (the default "fullchain" stops: could not find
##             function "field_eval"), which this fit takes.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages({
    library(fmesher)
    library(inlabru)
})

## The golden protocol of golden_inla(), passed through bru's options.
bru_golden_options <- list(
    num.threads = "1:1", safe = FALSE, bru_verbose = 0,
    control.inla = list(cmin = 0),
    control.compute = list(config = TRUE, internal.opt = FALSE, smtp = "taucs")
)

bru_extract <- function(fit) {
    out <- golden_extract(fit)
    out$bru <- list(
        inlabru = as.character(packageVersion("inlabru")),
        states = lapply(fit$bru_iinla$states, function(s) lapply(s, golden_vec)),
        n_inla = length(fit$bru_iinla$states)
    )
    out$marginals_random <- NULL
    cf <- out$configs
    cf$config <- lapply(cf$config, function(c) {
        c$Predictor <- NULL
        c$APredictor <- NULL
        c$Qinv <- NULL
        c$Q <- c$Qprior <- c$ll_info <- NULL
        c
    })
    out$configs <- cf
    out
}

set.seed(20270801)
mesh <- fm_mesh_1d(seq(0, 10, by = 1))
d <- data.frame(x = round(runif(70, 0, 10), 3), x2 = round(runif(70, 0, 10), 3))
d$y <- round(0.5 + sin(d$x / 2) + sin(d$x2 / 2) + rnorm(70, sd = 0.2), 4)
fit <- bru(~ Intercept(1) + field(x, model = "rw2", mapper = bm_fmesher(mesh)),
           bru_obs(y ~ Intercept + field + field_eval(x2), family = "gaussian", data = d),
           options = c(bru_golden_options, list(bru_method = list(autodiff = "pandemic", agg = "pandemic"))))
write_golden("bru_eval",
             inputs = list(data = as.list(d), knots = golden_vec(mesh$loc)),
             output = bru_extract(fit),
             description = "inlabru (pandemic linearisation), y ~ Intercept + field + field_eval(x2): an rw2 field on a 1-D mesh at two inputs")
