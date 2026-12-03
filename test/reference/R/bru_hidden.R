## inlabru reference fits for components whose latent models have hidden nodes
## (R-INLA's augmented models: more latent nodes than locations; the data
## see the first node of each location, the others are hidden), and for a
## smooth copy (scopy):
##   bru_bym2:                  bym2 on a 2 x 4 lattice of 8 areas (Poisson);
##   bru_bym:                   bym on the same areas (Poisson);
##   bru_bym2_replicate:        bym2 with 2 replicates;
##   bru_bym2_group_replicate:  bym2 in 2 exchangeable groups and 2 replicates;
##   bru_bym2_nonlinear:        bym2 with the non-linear predictor
##                              Intercept + exp(beta) * x + field (iterated);
##   bru_rw2diid:               rw2diid on a 4 x 5 grid (Gaussian);
##   bru_generic2:              generic2 with a 12 x 12 tridiagonal Cmatrix
##                              (R-INLA's inla program crashes for n <= 9);
##   bru_fgn, bru_fgn2:         fgn and fgn2 on 30 times (Gaussian);
##   bru_bym2_copy:             bym2 and a copy of it with an estimated
##                              scaling, in two observation models (Poisson);
##   bru_scopy:                 an iid effect and a scopy of it (Poisson), as
##                              the R-INLA golden latent_scopy.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(inlabru))
suppressPackageStartupMessages(library(Matrix))

## The golden protocol of golden_inla(), passed through bru's options.
bru_golden_options <- list(
    num.threads = "1:1", safe = FALSE, bru_verbose = 0,
    control.inla = list(cmin = 0),
    control.compute = list(config = TRUE, internal.opt = FALSE, smtp = "taucs")
)

## The configurations keep the modes and sizes, not the matrices.
bru_extract <- function(fit) {
    out <- golden_extract(fit)
    out$bru <- list(
        inlabru = as.character(packageVersion("inlabru")),
        states = lapply(fit$bru_iinla$states, function(s) lapply(s, golden_vec)),
        n_inla = length(fit$bru_iinla$states)
    )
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

## The 8 areas of a 2 x 4 lattice, by rows, with rook neighbours.
lattice_edges <- function(nr, nc) {
    id <- function(r, c) (r - 1) * nc + c
    e <- rbind(
        do.call(rbind, lapply(1:nr, function(r) cbind(id(r, 1:(nc - 1)), id(r, 2:nc)))),
        do.call(rbind, lapply(1:(nr - 1), function(r) cbind(id(r, 1:nc), id(r + 1, 1:nc))))
    )
    data.frame(i = e[, 1], j = e[, 2])
}
edges <- lattice_edges(2, 4)
na <- 8
W <- sparseMatrix(i = c(edges$i, edges$j), j = c(edges$j, edges$i), x = 1, dims = c(na, na))
graph_inputs <- list(n = na, edges = as.list(edges))

set.seed(20261229)
u <- c(-0.6, -0.2, 0.3, 0.5, -0.4, 0.1, 0.4, 0.6)
d <- data.frame(area = rep(1:na, 3))
d$y <- rpois(nrow(d), exp(1 + u[d$area]))
fit <- bru(~ Intercept(1) + field(area, model = "bym2", graph = W),
           bru_obs(y ~ ., family = "poisson", data = d), options = bru_golden_options)
write_golden("bru_bym2",
             inputs = c(list(data = as.list(d), components = "~ Intercept(1) + field(area, model = \"bym2\", graph = W)"),
                        graph_inputs),
             output = bru_extract(fit),
             description = "inlabru, bym2 on a 2 x 4 lattice of areas (Poisson data, 3 per area)")

fit <- bru(~ Intercept(1) + field(area, model = "bym", graph = W),
           bru_obs(y ~ ., family = "poisson", data = d), options = bru_golden_options)
write_golden("bru_bym",
             inputs = c(list(data = as.list(d), components = "~ Intercept(1) + field(area, model = \"bym\", graph = W)"),
                        graph_inputs),
             output = bru_extract(fit),
             description = "inlabru, bym on a 2 x 4 lattice of areas (Poisson data, 3 per area)")

set.seed(20261230)
dg <- expand.grid(area = 1:na, g = 1:2, r = 1:2)
dg$y <- rpois(nrow(dg), exp(1 + u[dg$area] * c(1, 0.7)[dg$g] + c(0, 0.3)[dg$r]))
dr <- dg[dg$g == 1, c("area", "r", "y")]
fit <- bru(~ Intercept(1) + field(area, model = "bym2", graph = W, replicate = r),
           bru_obs(y ~ ., family = "poisson", data = dr), options = bru_golden_options)
write_golden("bru_bym2_replicate",
             inputs = c(list(data = as.list(dr),
                             components = "~ Intercept(1) + field(area, model = \"bym2\", graph = W, replicate = r)"),
                        graph_inputs),
             output = bru_extract(fit),
             description = "inlabru, bym2 with 2 replicates (Poisson data)")
fit <- bru(~ Intercept(1) + field(area, model = "bym2", graph = W, group = g, replicate = r,
                                  control.group = list(model = "exchangeable")),
           bru_obs(y ~ ., family = "poisson", data = dg), options = bru_golden_options)
write_golden("bru_bym2_group_replicate",
             inputs = c(list(data = as.list(dg),
                             components = paste("~ Intercept(1) + field(area, model = \"bym2\", graph = W, group = g,",
                                                "replicate = r, control.group = list(model = \"exchangeable\"))")),
                        graph_inputs),
             output = bru_extract(fit),
             description = "inlabru, bym2 in 2 exchangeable groups and 2 replicates (Poisson data)")

set.seed(20261231)
dn <- data.frame(area = rep(1:na, 3), x = round(rnorm(3 * na), 4))
dn$y <- rpois(nrow(dn), exp(0.8 + exp(-0.4) * dn$x + u[dn$area]))
fit <- bru(~ Intercept(1) + beta(1) + field(area, model = "bym2", graph = W),
           bru_obs(y ~ Intercept + exp(beta) * x + field, family = "poisson", data = dn),
           options = bru_golden_options)
write_golden("bru_bym2_nonlinear",
             inputs = c(list(data = as.list(dn),
                             components = "~ Intercept(1) + beta(1) + field(area, model = \"bym2\", graph = W)",
                             formula = "y ~ Intercept + exp(beta) * x + field"),
                        graph_inputs),
             output = bru_extract(fit),
             description = "inlabru, bym2 with the non-linear Poisson predictor exp(beta) * x (iterated INLA)")

set.seed(20270101)
nr <- 4
nc <- 5
dr <- expand.grid(idx = 1:(nr * nc), k = 1:2)
dr$y <- round(1 + sin(dr$idx / 3) + rnorm(nrow(dr), sd = 0.4), 4)
fit <- bru(~ Intercept(1) + field(idx, model = "rw2diid", nrow = nr, ncol = nc),
           bru_obs(y ~ ., family = "gaussian", data = dr), options = bru_golden_options)
write_golden("bru_rw2diid",
             inputs = list(data = as.list(dr), nrow = nr, ncol = nc,
                           components = "~ Intercept(1) + field(idx, model = \"rw2diid\", nrow = 4, ncol = 5)"),
             output = bru_extract(fit),
             description = "inlabru, rw2diid on a 4 x 5 grid (Gaussian data, 2 per cell)")

set.seed(20270102)
m <- 12
C <- sparseMatrix(i = c(1:m, 1:(m - 1)), j = c(1:m, 2:m), x = c(rep(2.1, m), rep(-1, m - 1)), dims = c(m, m),
                  symmetric = TRUE)
dc <- data.frame(idx = rep(1:m, 2))
dc$y <- rpois(nrow(dc), exp(1 + 0.5 * sin(dc$idx / 2)))
fit <- bru(~ Intercept(1) + field(idx, model = "generic2", Cmatrix = C),
           bru_obs(y ~ ., family = "poisson", data = dc), options = bru_golden_options)
write_golden("bru_generic2",
             inputs = list(data = as.list(dc), m = m,
                           components = "~ Intercept(1) + field(idx, model = \"generic2\", Cmatrix = C)"),
             output = bru_extract(fit),
             description = "inlabru, generic2 with a 12 x 12 tridiagonal Cmatrix (Poisson data)")

## No crw2 golden: inlabru 2.15.0.9007 maps a crw2 (or another augmented
## model's) input as an index into its locations, which is right only for
## inputs 1, ..., n, and drops the component from its stack at non-integer
## inputs; at the times 1, ..., n the package's INLACompat crw2 fails, where
## consecutive gaps are equal (its precision pattern lacks entries that are
## zero there). The Julia tests compare crw2 with R-INLA's formula instead.
set.seed(20270103)
nt <- 30
dt <- data.frame(t = 1:nt)
dt$y <- round(sin(dt$t / 5) + rnorm(nt, sd = 0.3), 4)
for (model in c("fgn", "fgn2")) {
    fit <- bru(as.formula(paste0("~ Intercept(1) + field(t, model = \"", model, "\")")),
               bru_obs(y ~ ., family = "gaussian", data = dt), options = bru_golden_options)
    write_golden(paste0("bru_", model),
                 inputs = list(data = as.list(dt), components = paste0("~ Intercept(1) + field(t, model = \"", model, "\")")),
                 output = bru_extract(fit),
                 description = paste0("inlabru, ", model, " on 30 times (Gaussian data)"))
}

## scopy: the data of the R-INLA golden latent_scopy (scopy.R).
set.seed(20261204)
ms <- 30
z <- round(seq(0, 1, length.out = ms) + runif(ms, -0.01, 0.01), 3)
us <- rnorm(ms, sd = 0.7)
beta <- 0.5 + sin(3 * z)
sc <- data.frame(a = c(rep(1:ms, 2), rep(NA, 2 * ms)), b = c(rep(NA, 2 * ms), rep(1:ms, 2)))
sc$y <- rpois(nrow(sc), exp(1 + ifelse(is.na(sc$a), beta[sc$b] * us[sc$b], us[sc$a])))
nbeta <- 5
Wb <- inla.scopy.define(nbeta)$W
fit <- bru(~ Intercept(1) + a(a, model = "iid") +
               b(b, scopy = "a", control.scopy = list(covariate = z, n = nbeta),
                 hyper = list(spline = list(prior = "normal", param = c(0, 10)))),
           bru_obs(y ~ ., family = "poisson", data = sc), options = bru_golden_options)
write_golden("bru_scopy",
             inputs = list(data = as.list(sc), z = z, nbeta = nbeta,
                           W = list(nrow = nbeta, ncol = nbeta, data = as.vector(Wb)),
                           components = paste("~ Intercept(1) + a(a, model = \"iid\") + b(b, scopy = \"a\",",
                                              "control.scopy = list(covariate = z, n = 5),",
                                              "hyper = list(spline = list(prior = \"normal\", param = c(0, 10))))")),
             output = bru_extract(fit),
             description = "inlabru, an iid effect and a scopy of it with a 5-knot spline (Poisson data)")

## A copy of a bym2 field: R-INLA reports uninitialised IDs for the copy's
## hidden half (summary.random$field2$ID), which the Julia test leaves out.
set.seed(20270104)
dp <- data.frame(area = rep(1:na, 2))
dp$y <- rpois(nrow(dp), exp(1 + u[dp$area]))
dq <- data.frame(area = 1:na)
dq$count <- rpois(nrow(dq), exp(0.5 + 0.8 * u[dq$area]))
fit <- bru(~ Intercept(1) + field(area, model = "bym2", graph = W) + field2(area, copy = "field", fixed = FALSE) + b(1),
           bru_obs(y ~ Intercept + field, family = "poisson", data = dp),
           bru_obs(count ~ b + field2, family = "poisson", data = dq),
           options = bru_golden_options)
write_golden("bru_bym2_copy",
             inputs = c(list(data_1 = as.list(dp), data_2 = as.list(dq),
                             components = paste("~ Intercept(1) + field(area, model = \"bym2\", graph = W) +",
                                                "field2(area, copy = \"field\", fixed = FALSE) + b(1)"),
                             formulas = c("y ~ Intercept + field", "count ~ b + field2")),
                        graph_inputs),
             output = bru_extract(fit),
             description = "inlabru, bym2 and a copy of it with an estimated scaling (two Poisson observation models)")
