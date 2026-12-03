## R-INLA's helpers of fits (coverage item 18), for
## test/frontend/test_result_helpers.jl (deterministic, TAUCS):
## * inla.priors.used, as its listing and as the priors it walks;
## * inla.merge of two fits with the Gaussian precision fixed at two values;
## * inla.scopy.summary of an iid effect's scopy (the scopy golden's model), and
##   R's natural spline, which it takes;
## * inla.nmix.lambda.fitted (10^4 draws);
## * inla.iidkd.sample: hyperparameter draws and R's matrices of them;
## * inla.agaussian of a matrix with missing values and weights.
source(file.path("test", "reference", "R", "golden_io.R"))

extract <- function(r) {
    out <- golden_extract(r)
    out[c("marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar",
          "summary_fitted_values", "joint_hyper")] <- NULL
    out$mode$x <- NULL
    out$configs <- NULL
    out
}

## ---------------------------------------------------------------------------
set.seed(20261202)
n <- 40
d <- data.frame(x = round(rnorm(n), 3), t = rep(1:8, 5), u = rep(1:10, 4))
d$z <- round(1 + 0.5 * d$x + rnorm(8, 0, 0.5)[d$t] + cumsum(rnorm(10, 0, 0.2))[d$u] + rnorm(n, 0, 0.3), 4)

r <- golden_inla(z ~ 1 + x + f(t, model = "iid", hyper = list(prec = list(prior = "pc.prec", param = c(1, 0.01)))) +
                     f(u, model = "rw1"), data = d,
                 control.fixed = list(prec = 0.01, mean.intercept = 1, prec.intercept = 0.1))
h <- r$all.hyper
## The priors inla.priors.used prints, walked as it walks all.hyper, each with
## its kind: R-INLA lists every term's group hyperparameter, used or not.
priors <- list()
add <- function(section, component, kind, h4) {
    if (!isTRUE(h4$fixed)) {
        priors[[length(priors) + 1L]] <<- list(section = section, component = component, kind = kind,
                                               name = h4$name, prior = h4$prior, param = h4$param)
    }
}
for (nm in setdiff(names(h), "predictor")) {
    for (h3 in h[[nm]]) {
        if (nm %in% c("fixed", "linear")) {
            priors[[length(priors) + 1L]] <- list(section = nm, component = h3$label, kind = "beta",
                                                  name = h3$label, prior = "normal",
                                                  param = c(h3$prior.mean, h3$prior.prec))
        } else {
            for (h4 in h3$hyper) add(nm, h3$hyperid, "hyper", h4)
            for (h4 in h3$link$hyper) add(nm, h3$hyperid, "link", h4)
            for (h4 in h3$group.hyper) add(nm, h3$hyperid, "group", h4)
            for (h4 in h3$mix$hyper) add(nm, h3$hyperid, "mix", h4)
        }
    }
}
priors_used <- list(fit = extract(r), priors = priors, listing = capture.output(inla.priors.used(r)))

## ---------------------------------------------------------------------------
fixed_precision <- function(prec) {
    golden_inla(z ~ 1 + x + f(t, model = "iid"), data = d,
                control.family = list(hyper = list(prec = list(initial = log(prec), fixed = TRUE))),
                control.compute = list(cpo = TRUE, po = TRUE))
}
ra <- fixed_precision(4)
rb <- fixed_precision(9)
merged <- inla.merge(list(ra, rb), prob = c(0.3, 0.7))
merge <- list(a = extract(ra), b = extract(rb), prob = c(0.3, 0.7),
              summary_fixed = golden_df(merged$summary.fixed), summary_random = golden_df(merged$summary.random$t),
              summary_hyperpar = golden_df(merged$summary.hyperpar),
              internal_summary_hyperpar = golden_df(merged$internal.summary.hyperpar),
              summary_linear_predictor = golden_df(merged$summary.linear.predictor),
              cpo = list(cpo = merged$cpo$cpo, pit = merged$cpo$pit, failure = merged$cpo$failure),
              po = merged$po$po)

## ---------------------------------------------------------------------------
## The scopy golden's model (test/reference/R/scopy.R), with config = TRUE.
set.seed(20261204)
m <- 30
z <- round(seq(0, 1, length.out = m) + runif(m, -0.01, 0.01), 3)
u <- rnorm(m, sd = 0.7)
beta <- 0.5 + sin(3 * z)
sc <- data.frame(a = c(rep(1:m, 2), rep(NA, 2 * m)), b = c(rep(NA, 2 * m), rep(1:m, 2)))
sc$y <- rpois(nrow(sc), exp(1 + ifelse(is.na(sc$a), beta[sc$b] * u[sc$b], u[sc$a])))
nbeta <- 5
W <- inla.scopy.define(nbeta)$W
rs <- golden_inla(y ~ 1 + f(a, model = "iid") + f(b, scopy = "a", control.scopy = list(covariate = z, n = nbeta),
                                                 hyper = list(spline = list(prior = "normal", param = c(0, 10)))),
                  data = sc, family = "poisson", control.compute = list(config = TRUE))
scopy <- list(fit = extract(rs), data = as.list(sc), z = z, nbeta = nbeta, W = golden_matrix(W),
              summary = golden_df(inla.scopy.summary(rs, "b")),
              summary_range = golden_df(inla.scopy.summary(rs, "b", by = 0.05, range = c(0.2, 0.8))))

## R's natural spline (splinefun(method = "natural"), which inla.scopy.summary
## takes): its coefficients and values inside and right of the knots.
set.seed(20261205)
xk <- sort(round(runif(7), 4))
yk <- round(rnorm(7), 4)
fk <- splinefun(xk, yk, method = "natural")
zk <- environment(fk)$z
uk <- c(seq(xk[1], xk[7], length.out = 23), xk[7] + 0.1)
natural <- list(x = xk, y = yk, b = zk$b, c = zk$c, d = zk$d, u = uk, v = fk(uk))

## ---------------------------------------------------------------------------
set.seed(2309)
nm <- 60
dn <- data.frame(x = round(rnorm(nm), 4), z = round(rnorm(nm), 4))
abundance <- rpois(nm, exp(1.6 + 0.4 * dn$z))
Y <- matrix(NA, nm, 4)
for (i in seq_len(nm)) {
    visits <- sort(sample(1:4, sample(1:4, 1)))
    Y[i, visits] <- rbinom(length(visits), abundance[i], plogis(0.3 + 0.6 * dn$x[i]))
}
YY <- inla.mdata(Y, 1, dn$z)
rn <- golden_inla(YY ~ 1 + x, family = "nmix", data = list(YY = YY, x = dn$x), control.compute = list(config = TRUE))
set.seed(11)
lambda <- inla.nmix.lambda.fitted(rn, 10000)$fitted.summary
nmix <- list(fit = extract(rn), Y = golden_matrix(Y), x = dn$x, z = dn$z, summary = golden_df(lambda))

## ---------------------------------------------------------------------------
set.seed(20261203)
mk <- 15
L <- t(chol(matrix(c(1, 0.5, 0.2, 0.5, 1, 0.4, 0.2, 0.4, 1), 3) * 0.3))
u3 <- t(L %*% matrix(rnorm(3 * mk), 3))
d3 <- expand.grid(j = 1:mk, c = 1:3, k = 1:2)
d3$idx <- d3$j + (d3$c - 1) * mk
d3$y <- rpois(nrow(d3), exp(1 + u3[cbind(d3$j, d3$c)]))
rk <- golden_inla(y ~ 1 + f(idx, model = "iidkd", order = 3, n = 3 * mk), data = d3, family = "poisson")
set.seed(5)
theta <- inla.hyperpar.sample(20, rk, intern = TRUE)
set.seed(5)
cov <- inla.iidkd.sample(20, rk, "idx", return.cov = TRUE)
set.seed(5)
cor <- inla.iidkd.sample(20, rk, "idx")
iidkd <- list(fit = extract(rk), data = list(idx = d3$idx, y = d3$y), theta = golden_matrix(theta),
              cov = lapply(cov, golden_matrix), cor = lapply(cor, golden_matrix))

## ---------------------------------------------------------------------------
set.seed(7)
ya <- matrix(round(rnorm(24, 2, 1), 3), 6, 4)
ya[2, 3] <- NA
ya[5, c(1, 4)] <- NA
sa <- matrix(round(runif(24, 0.5, 2), 3), 6, 4)
ag <- inla.agaussian(ya, sa)
agaussian <- list(y = golden_matrix(ya), s = golden_matrix(sa), v = ag$Y1, ldet = ag$Y2, m = ag$Y3, n = ag$Y4,
                  ybar = ag$Y5, plain = unlist(inla.agaussian(ya[1, ])))

write_golden("result_helpers",
             inputs = list(data = list(x = d$x, t = d$t, u = d$u, z = d$z)),
             output = list(priors_used = priors_used, merge = merge, scopy = scopy, natural = natural, nmix = nmix,
                           iidkd = iidkd, agaussian = agaussian),
             description = "inla.priors.used, inla.merge, inla.scopy.summary (and R's natural spline), inla.nmix.lambda.fitted, inla.iidkd.sample, inla.agaussian")
