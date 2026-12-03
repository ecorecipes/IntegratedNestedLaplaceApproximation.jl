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

set.seed(20261220)
nt <- 15
d <- expand.grid(t = 1:nt, g = 1:3)
trend <- sin(d$t / 3)
d$y <- round(0.5 + trend * c(1, 0.8, 0.5)[d$g] + rnorm(nrow(d), sd = 0.3), 4)
fit <- bru(~ Intercept(1) + field(t, model = "rw1", group = g, control.group = list(model = "ar1")),
           bru_obs(y ~ ., family = "gaussian", data = d), options = bru_golden_options)
write_golden("bru_group",
             inputs = list(data = as.list(d),
                           components = "~ Intercept(1) + field(t, model = \"rw1\", group = g, control.group = list(model = \"ar1\"))"),
             output = bru_extract(fit),
             description = "inlabru, rw1 field in 3 groups linked by an ar1 (Gaussian data)")

set.seed(20261221)
d <- expand.grid(t = 1:20, r = 1:2)
d$y <- rpois(nrow(d), exp(0.5 + ifelse(d$r == 1, sin(d$t / 4), cos(d$t / 5))))
fit <- bru(~ Intercept(1) + field(t, model = "rw1", replicate = r),
           bru_obs(y ~ ., family = "poisson", data = d), options = bru_golden_options)
write_golden("bru_replicate",
             inputs = list(data = as.list(d), components = "~ Intercept(1) + field(t, model = \"rw1\", replicate = r)"),
             output = bru_extract(fit),
             description = "inlabru, rw1 field with 2 independent replicates (Poisson data)")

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
