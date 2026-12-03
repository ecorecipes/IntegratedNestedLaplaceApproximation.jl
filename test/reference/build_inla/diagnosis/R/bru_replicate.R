## The bru_replicate model of test/reference/R/bru_structured.R alone (its golden protocol and
## extract), for ../bru_stack/capture.R. The header below is the script's.
## inlabru reference fits for components with groups, replicates and copies.
##   bru_group:     rw1 field over time in 3 groups linked by an ar1 (Gaussian);
##   bru_replicate: rw1 field over time with 2 independent replicates (Poisson);
##   bru_copy:      an rw1 field in a Gaussian model, copied with an estimated
##                  scaling into a Poisson model.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(inlabru))

## The golden protocol of golden_inla(), passed through bru's options.
bru_golden_options <- list(
    num.threads = "1:1", safe = FALSE, bru_verbose = 0,
    control.inla = list(cmin = 0),
    control.compute = list(config = TRUE, internal.opt = FALSE, smtp = "taucs")
)

bru_extract <- function(fit) {
    out <- golden_extract(fit)
    out$bru <- list(inlabru = as.character(packageVersion("inlabru")), n_inla = length(fit$bru_iinla$states))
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

set.seed(20261221)
d <- expand.grid(t = 1:20, r = 1:2)
d$y <- rpois(nrow(d), exp(0.5 + ifelse(d$r == 1, sin(d$t / 4), cos(d$t / 5))))
fit <- bru(~ Intercept(1) + field(t, model = "rw1", replicate = r),
           bru_obs(y ~ ., family = "poisson", data = d), options = bru_golden_options)
write_golden("bru_replicate",
             inputs = list(data = as.list(d), components = "~ Intercept(1) + field(t, model = \"rw1\", replicate = r)"),
             output = bru_extract(fit),
             description = "inlabru, rw1 field with 2 independent replicates (Poisson data)")
