## Latent models ported in M18: fgn, fgn2, matern2d, slm, mec, meb, prw2,
## clinear, sigm, revsigm, log1exp, logdist and cyclic group random walks.
##
## Usage (from the package root):
##   INLA_REFERENCE_SETUP=/path/to/setup.R Rscript test/reference/R/latent_models_m18.R [section ...]
## Without arguments every section runs; otherwise only the named sections
## (each sets its own seed, so a section's goldens do not depend on the others).
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(Matrix))
sections <- commandArgs(trailingOnly = TRUE)
run_section <- function(name) length(sections) == 0 || name %in% sections

## golden_extract without what the tests do not use (the latent marginals,
## and Qinv, Predictor, ll.info and improved.mean of the stored
## configurations), and with at most 12 configurations, evenly spaced, to keep
## the files small.
m18_extract <- function(r) {
    g <- golden_extract(r)
    g$marginals_random <- NULL
    keep <- unique(round(seq(1, length(g$configs$config), length.out = min(12, length(g$configs$config)))))
    g$configs$config <- lapply(g$configs$config[keep], function(k) {
        k$Qinv <- NULL
        k$Predictor <- NULL
        k$ll_info <- NULL
        k$improved_mean <- NULL
        k
    })
    g
}

## golden_inla for models without fixed effects (its rerun check compares
## the fixed effects): the same protocol, with the rerun compared on the
## hyperparameters' mode and the marginal likelihood.
golden_inla_nofixed <- function(...) {
    r <- golden_inla(..., rerun = FALSE)
    r2 <- golden_inla(..., rerun = FALSE)
    rel <- function(a, b) max(abs(a - b) / pmax(abs(a), 1e-300), na.rm = TRUE)
    noise <- list(theta_mode = rel(r$mode$theta, r2$mode$theta), mlik = rel(r$mlik, r2$mlik))
    if (any(unlist(noise) > 1e-3)) {
        print(noise)
        stop("rerun differs by more than 1e-3 relative; check the protocol")
    }
    attr(r, "rerun_noise") <- noise
    r
}

## Exact fractional Gaussian noise with Hurst parameter H and unit variance.
rfgn <- function(n, H) {
    r <- INLA:::inla.acvfFGN(H, n - 1)
    as.numeric(t(chol(toeplitz(r))) %*% rnorm(n))
}

if (run_section("fgn")) {
    set.seed(20261125)
    ## The AR(1) mixtures of inla.fgn (the inla program's table interpolation).
    H <- c(0.5000001, 0.5001, 0.51, 0.55, 0.6, 0.65, 0.7, 0.72, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99, 0.999,
           0.9999999, round(runif(20, 0.5, 1), 7))
    write_golden("latent_fgn_coefficients", inputs = list(H = H),
                 output = list(order3 = golden_matrix(inla.fgn(H, K = 3L)), order4 = golden_matrix(inla.fgn(H, K = 4L))),
                 description = "inla.fgn: lag-one correlations and weights of the AR(1) mixtures for K = 3 and 4")

    ## fgn (order 4) with Gaussian data of known precision exp(1.5).
    n <- 60
    d <- data.frame(idx = 1:n)
    d$y <- round(1 + rfgn(n, 0.8) + rnorm(n, sd = exp(-0.75)), 4)
    r <- golden_inla(y ~ 1 + f(idx, model = "fgn"), data = d,
                     control.family = list(hyper = list(prec = list(initial = 1.5, fixed = TRUE))))
    write_golden("latent_fgn", inputs = list(data = as.list(d)), output = m18_extract(r),
                 description = "Gaussian, fgn of order 4 on 60 positions")

    ## fgn2 (order 3) with Poisson data.
    n <- 50
    d <- data.frame(idx = 1:n)
    d$y <- rpois(n, exp(1 + 0.5 * rfgn(n, 0.75)))
    r <- golden_inla(y ~ 1 + f(idx, model = "fgn2", order = 3), data = d, family = "poisson")
    write_golden("latent_fgn2", inputs = list(data = as.list(d)), output = m18_extract(r),
                 description = "Poisson, fgn2 of order 3 on 50 positions")
}

## A lattice's node index (R-INLA's inla.lattice2node) and its 4-neighbour adjacency.
lattice_adjacency <- function(nrow, ncol) {
    node <- function(i, j) i + (j - 1) * nrow
    e <- rbind(as.matrix(expand.grid(i = 1:(nrow - 1), j = 1:ncol)), as.matrix(expand.grid(i = 1:nrow, j = 1:(ncol - 1))))
    from <- c(node(e[1:((nrow - 1) * ncol), 1], e[1:((nrow - 1) * ncol), 2]),
              node(e[-(1:((nrow - 1) * ncol)), 1], e[-(1:((nrow - 1) * ncol)), 2]))
    to <- c(node(e[1:((nrow - 1) * ncol), 1] + 1, e[1:((nrow - 1) * ncol), 2]),
            node(e[-(1:((nrow - 1) * ncol)), 1], e[-(1:((nrow - 1) * ncol)), 2] + 1))
    sparseMatrix(i = c(from, to), j = c(to, from), x = 1, dims = c(nrow * ncol, nrow * ncol))
}

if (run_section("matern2d")) {
    set.seed(20261126)
    ## nu = 1 (the default) on an 8 x 6 lattice, nu = 2 on a 12 x 10 lattice
    ## with a shorter-range field; Poisson data.
    for (nu in 1:2) {
        nrow <- c(8, 12)[nu]
        ncol <- c(6, 10)[nu]
        d <- expand.grid(i = 1:nrow, j = 1:ncol)
        d$node <- d$i + (d$j - 1) * nrow
        z <- if (nu == 1) 0.6 * (sin(d$i / 2) + cos(d$j / 2)) else sin(d$i / 1.5) * cos(d$j / 1.7) + 0.3 * rnorm(nrow(d))
        d$y <- rpois(nrow(d), exp(c(1, 2)[nu] + z))
        r <- golden_inla(y ~ 1 + f(node, model = "matern2d", nrow = nrow, ncol = ncol, nu = nu), data = d,
                         family = "poisson")
        write_golden(c("latent_matern2d", "latent_matern2d_nu2")[nu],
                     inputs = list(data = as.list(d[, c("node", "y")]), nrow = nrow, ncol = ncol, nu = nu),
                     output = m18_extract(r),
                     description = paste0("Poisson, matern2d with nu = ", nu, " on a ", nrow, " x ", ncol, " lattice"))
    }
}

if (run_section("slm")) {
    set.seed(20261127)
    ## W = adjacency/4 on an 8 x 8 lattice and covariates on a 1/4 grid, so that
    ## the products R forms are exact; rho in (-1, 1).
    nrow <- 8
    ncol <- 8
    n <- nrow * ncol
    W <- lattice_adjacency(nrow, ncol) / 4
    X <- cbind(round(4 * rnorm(n)) / 4, round(4 * rnorm(n)) / 4)
    Qb <- Diagonal(2, c(0.5, 0.25))
    x <- as.numeric(solve(Diagonal(n) - 0.6 * W, X %*% c(0.4, -0.3) + rnorm(n, sd = 0.5)))
    d <- data.frame(idx = 1:n, y = rpois(n, exp(2 + x)))
    r <- golden_inla(y ~ 1 + f(idx, model = "slm", n = n + 2,
                              args.slm = list(rho.min = -1, rho.max = 1, W = W, X = X, Q.beta = Qb)),
                     data = d, family = "poisson")
    write_golden("latent_slm", inputs = list(data = as.list(d), nrow = nrow, ncol = ncol,
                                             X = list(nrow = n, ncol = 2, data = as.vector(X))),
                 output = m18_extract(r), description = "Poisson, slm on an 8 x 8 lattice with W = adjacency/4")
}

if (run_section("measurement_error")) {
    set.seed(20261128)
    ## mec: w = x + u with heteroscedastic scales, Gaussian response in x with
    ## known precision exp(1.4).
    n <- 60
    x <- rnorm(n)
    s <- round(runif(n, 0.5, 2), 3)
    w <- round(x + rnorm(n, sd = 1 / sqrt(s)), 4)
    stopifnot(!anyDuplicated(w))
    y <- round(1 + 2 * x + rnorm(n, sd = exp(-0.7)), 4)
    d <- data.frame(y = y, w = w, s = s)
    hyper <- list(beta = list(prior = "gaussian", param = c(0, 0.0001), fixed = FALSE),
                  prec.u = list(prior = "loggamma", param = c(10, 9), initial = 0, fixed = FALSE),
                  prec.x = list(prior = "loggamma", param = c(10, 9), initial = 0, fixed = FALSE),
                  mean.x = list(initial = 0, fixed = TRUE))
    known <- list(hyper = list(prec = list(initial = 1.4, fixed = TRUE)))
    r <- golden_inla(y ~ 1 + f(w, model = "mec", scale = s, values = w, hyper = hyper), data = d, control.family = known)
    write_golden("latent_mec", inputs = list(data = as.list(d)), output = m18_extract(r),
                 description = "Gaussian (known precision), mec with free beta, prec.u and prec.x and heteroscedastic scales")
    ## mec with R-INLA's defaults (a fixed effect of w, through fixed hyperparameters).
    r <- golden_inla(y ~ 1 + f(w, model = "mec"), data = d)
    write_golden("latent_mec_default", inputs = list(data = as.list(d)), output = m18_extract(r),
                 description = "Gaussian, mec with the default hyperparameters")
    ## meb: x = w + u (Berkson), Gaussian response with known precision exp(2).
    w <- round(runif(n, -1, 1), 4)
    stopifnot(!anyDuplicated(w))
    x <- w + rnorm(n, sd = 0.5 / sqrt(s))
    d <- data.frame(y = round(1 + 1.5 * x + rnorm(n, sd = exp(-1)), 4), w = w, s = s)
    r <- golden_inla(y ~ 1 + f(w, model = "meb", scale = s, values = w), data = d,
                     control.family = list(hyper = list(prec = list(initial = 2, fixed = TRUE))))
    write_golden("latent_meb", inputs = list(data = as.list(d)), output = m18_extract(r),
                 description = "Gaussian (known precision), meb with heteroscedastic scales")
}

if (run_section("prw2")) {
    set.seed(20261129)
    ## Irregular positions, Gaussian data of known precision exp(2).
    loc <- sort(unique(round(runif(45, 0, 30), 3)))
    d <- data.frame(loc = loc, y = round(sin(loc / 4) + rnorm(length(loc), sd = exp(-1)), 4))
    r <- golden_inla(y ~ 1 + f(loc, model = "prw2", values = loc), data = d,
                     control.family = list(hyper = list(prec = list(initial = 2, fixed = TRUE))))
    write_golden("latent_prw2", inputs = list(data = as.list(d)), output = m18_extract(r),
                 description = "Gaussian, prw2 at 45 irregular positions with the default range prior")
}

if (run_section("nonlinear")) {
    set.seed(20261130)
    n <- 80
    ## clinear with beta > 0.
    x <- round(runif(n, 0, 2), 3)
    d <- data.frame(x = x, y = round(1 + 0.8 * x + rnorm(n, sd = 0.3), 4))
    r <- golden_inla(y ~ 1 + f(x, model = "clinear", range = c(0, Inf)), data = d)
    write_golden("latent_clinear", inputs = list(data = as.list(d)), output = m18_extract(r),
                 description = "Gaussian, clinear with range (0, Inf)")
    ## sigm and revsigm of a count covariate.
    x <- rpois(n, 10)
    sig <- function(x, h, k) (x / h)^k / (1 + (x / h)^k)
    d <- data.frame(x = x, y = round(2 * sig(x, 10, 2) + rnorm(n, sd = 0.1), 4))
    r <- golden_inla_nofixed(y ~ -1 + f(x, model = "sigm"), data = d)
    write_golden("latent_sigm", inputs = list(data = as.list(d)), output = m18_extract(r),
                 description = "Gaussian, sigm of a count covariate")
    d <- data.frame(x = x, y = round(2 * (1 - sig(x, 10, 2)) + rnorm(n, sd = 0.1), 4))
    r <- golden_inla_nofixed(y ~ -1 + f(x, model = "revsigm"), data = d)
    write_golden("latent_revsigm", inputs = list(data = as.list(d)), output = m18_extract(r),
                 description = "Gaussian, revsigm of a count covariate")
    ## log1exp and logdist.
    x <- rpois(n, 2)
    d <- data.frame(x = x, y = round(log1p(exp(0.5 - 0.5 * x)) + rnorm(n, sd = 0.1), 4))
    r <- golden_inla_nofixed(y ~ -1 + f(x, model = "log1exp"), data = d)
    write_golden("latent_log1exp", inputs = list(data = as.list(d)), output = m18_extract(r),
                 description = "Gaussian, log1exp of a count covariate")
    x <- round(runif(n, 0.05, 1), 3)
    d <- data.frame(x = x, y = round(1 + exp(log(x) - 0.5 * x) + rnorm(n, sd = 0.1), 4))
    r <- golden_inla_nofixed(y ~ -1 + f(x, model = "logdist"), data = d)
    write_golden("latent_logdist", inputs = list(data = as.list(d)), output = m18_extract(r),
                 description = "Gaussian, logdist")
}

if (run_section("group")) {
    set.seed(20261201)
    ## iid terms (sum to zero in each group, as the intercept is confounded
    ## otherwise) grouped by cyclic random walks (scale.model must be FALSE).
    m <- 5
    for (order in 1:2) {
        ng <- 5 + order
        d <- expand.grid(i = 1:m, g = 1:ng)
        d <- d[rep(seq_len(nrow(d)), 2), ]
        d$y <- rpois(nrow(d), exp(2 + sin(2 * pi * d$g / ng) * (1 + 0.5 * d$i / m)))
        r <- golden_inla(y ~ 1 + f(i, model = "iid", constr = TRUE, group = g,
                                   control.group = list(model = paste0("rw", order), cyclic = TRUE, scale.model = FALSE)),
                         data = d, family = "poisson")
        write_golden(paste0("latent_group_rw", order, "_cyclic"), inputs = list(data = as.list(d)), output = m18_extract(r),
                     description = paste0("Poisson, iid grouped by a cyclic rw", order, " over ", ng, " groups"))
    }
    ## Groups on a graph with two components (besag), scaled with the
    ## adjustment for connected components (without it, R-INLA's results
    ## change from run to run).
    edges <- rbind(c(1, 2), c(2, 3), c(3, 4), c(1, 4), c(5, 6), c(6, 7))
    G <- sparseMatrix(i = c(edges[, 1], edges[, 2]), j = c(edges[, 2], edges[, 1]), x = 1, dims = c(7, 7))
    d <- expand.grid(i = 1:4, g = 1:7)
    d$y <- rpois(nrow(d), exp(2 + 0.5 * sin(d$i) * rep(c(1, 0.6, -0.2, 0.4, -0.8, -0.4, 0.2), each = 4)))
    r <- golden_inla(y ~ 1 + f(i, model = "rw1", group = g, control.group = list(model = "besag", graph = G)),
                     data = d, family = "poisson")
    write_golden("latent_group_besag", inputs = list(data = as.list(d), edges = list(i = edges[, 1], j = edges[, 2]), n = 7),
                 output = m18_extract(r), description = "Poisson, rw1 grouped by besag on a graph with two components")
}
