## inla.cut: node-splitting conflict p-values (Ferkingstad, Held and Rue,
## 2017). For each group of split.by, R-INLA refits without the group's
## responses (with a linear combination of each of its predictors), then the
## group alone with that fit's hyperparameter posterior as prior
## (control.update), and tests the difference of the two estimates of the
## group's predictors: Delta = mu' ginv(Sigma) mu against a chi-square.
## Recorded for a Poisson model with a group in conflict: R's inla.cut, and
## each group's two fits (as inla.cut runs them) with their linear
## combinations' means and covariances; one group's fits in full. And for
## large counts, whose predictors' variances are mostly below 1e-3. The
## degrees of freedom are those of R-INLA with the fixes (fix/097-inla-cut-df): the
## number of singular values that the generalised inverse keeps (above 1e-3
## of the largest). Deterministic, TAUCS.
source(file.path("test", "reference", "R", "golden_io.R"))

set.seed(20261204)
n <- 48
d <- data.frame(x = round(rnorm(n), 3), g = rep(1:6, each = 8), E = round(runif(n, 0.5, 2), 2))
d$y <- rpois(n, d$E * exp(1 + 0.3 * d$x + c(0.2, -0.1, 0.1, -0.2, 0, 1.2)[d$g]))
big <- d
big$E <- big$E * 400
big$y <- rpois(n, big$E * exp(1 + 0.3 * big$x + c(0.2, -0.1, 0.1, -0.2, 0, 0.05)[big$g]))

fit <- function(data) {
    golden_inla(y ~ 1 + x + f(g, model = "iid"), family = "poisson", E = data$E, data = data, rerun = FALSE)
}
extract <- function(r) {
    out <- golden_extract(r)
    out[c("configs", "marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar")] <- NULL
    out
}
lincombs <- function(r) {
    list(mean = r$summary.lincomb.derived$mean, covariance = golden_matrix(r$misc$lincomb.derived.covariance.matrix),
         theta = r$mode$theta, mlik = golden_vec(r$mlik))
}

## inla.cut's loop (cut.R), recording each group's two fits.
cut_fits <- function(result, split.by) {
    formula <- result$.args$formula
    data <- result$.args$data
    resp <- as.character(formula[[2]])
    n <- nrow(data)
    split.val <- data[, split.by == names(data)]
    lapply(sort(unique(split.val)), function(value) {
        idx.num <- which(split.val == value)
        data.rep <- data
        data.rep[idx.num, resp] <- NA
        args <- result$.args
        args$data <- data.rep
        args$formula <- formula
        args$control.compute$config <- TRUE
        args$control.compute$return.marginals <- TRUE
        args$control.inla$lincomb.derived.correlation.matrix <- TRUE
        lc.rep <- c()
        for (i in seq_along(idx.num)) {
            pred.idx <- rep(NA, n)
            pred.idx[idx.num[i]] <- 1
            lci <- inla.make.lincomb(Predictor = pred.idx)
            names(lci) <- paste0("lc.pred", i)
            lc.rep <- c(lc.rep, lci)
        }
        args$lincomb <- lc.rep
        args$control.predictor$link <- 1
        r.rep <- do.call("inla", args = args)
        args$data <- data[idx.num, ]
        if (!is.null(args$E)) args$E <- args$E[idx.num]
        if (!is.null(args$offset)) args$offset <- args$offset[idx.num]
        if (!is.null(args$scale)) args$scale <- args$scale[idx.num]
        if (!is.null(args$weights)) args$weights <- args$weights[idx.num]
        if (!is.null(args$Ntrials)) args$Ntrials <- args$Ntrials[idx.num]
        if (!is.null(args$strata)) args$strata <- args$strata[idx.num]
        if (!is.null(args$link.covariates)) args$link.covariates <- args$link.covariates[idx.num, ]
        lc.lik <- c()
        for (i in seq_along(idx.num)) {
            pred.idx <- rep(NA, length(idx.num))
            pred.idx[i] <- 1
            lci <- inla.make.lincomb(Predictor = pred.idx)
            names(lci) <- paste0("lc.pred:", i)
            lc.lik <- c(lc.lik, lci)
        }
        args$lincomb <- lc.lik
        args$control.update <- list(result = r.rep)
        r.lik <- do.call("inla", args = args)
        mu <- r.rep$summary.lincomb.derived$mean - r.lik$summary.lincomb.derived$mean
        sigma <- r.rep$misc$lincomb.derived.covariance.matrix + r.lik$misc$lincomb.derived.covariance.matrix
        sv <- svd(sigma)$d
        df <- sum(sv > max(1e-3 * sv[1L], 0.0))
        delta <- as.numeric(t(mu) %*% INLA:::inla.ginv(sigma, tol = 1e-3) %*% mu)
        list(rows = idx.num, rep = r.rep, lik = r.lik, df = df, delta = delta,
             pvalue = if (df > 0) 1 - pchisq(delta, df = df) else 1)
    })
}

record <- function(r, full) {
    p <- INLA::inla.cut(r, "g", mc.cores = 1)
    fits <- cut_fits(r, "g")
    list(fit = extract(r), pvalues = p, pvalues_replayed = sapply(fits, function(f) f$pvalue),
         groups = lapply(seq_along(fits), function(k) {
             f <- fits[[k]]
             out <- list(rows = f$rows, df = f$df, delta = f$delta, rep = lincombs(f$rep), lik = lincombs(f$lik))
             if (k %in% full) {
                 out$rep_fit <- extract(f$rep)
                 out$lik_fit <- extract(f$lik)
             }
             out
         }))
}

write_golden("inla_cut",
             inputs = list(data = as.list(d), big = list(E = big$E, y = big$y)),
             output = list(conflict = record(fit(d), full = 6), big = record(fit(big), full = integer(0))),
             description = "inla.cut: node-splitting p-values by group, with each group's two fits")
