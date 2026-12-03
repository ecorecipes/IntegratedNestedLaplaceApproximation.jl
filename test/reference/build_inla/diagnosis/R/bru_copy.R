## The bru_copy model of test/reference/R/bru_structured.R alone (its golden protocol and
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

set.seed(20261222)
da <- data.frame(t = 1:25)
da$y <- round(1 + sin(da$t / 4) + rnorm(nrow(da), sd = 0.3), 4)
db <- data.frame(t = seq(1, 25, by = 2))
db$count <- rpois(nrow(db), exp(0.3 + 0.7 * sin(db$t / 4)))
fit <- bru(~ Intercept(1) + field(t, model = "rw1") + field2(t, copy = "field", fixed = FALSE) + b(1),
           bru_obs(y ~ Intercept + field, family = "gaussian", data = da),
           bru_obs(count ~ b + field2, family = "poisson", data = db),
           options = bru_golden_options)
write_golden("bru_copy",
             inputs = list(data_gaussian = as.list(da), data_poisson = as.list(db),
                           components = "~ Intercept(1) + field(t, model = \"rw1\") + field2(t, copy = \"field\", fixed = FALSE) + b(1)"),
             output = bru_extract(fit),
             description = "inlabru, an rw1 field copied with an estimated scaling into a second (Poisson) model")
