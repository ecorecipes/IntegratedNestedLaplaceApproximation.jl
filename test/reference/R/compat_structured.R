## The structured and areal latent models of structured_models.R (the same
## data, the same seed and order of draws) as deterministic R-INLA runs with
## DIC, WAIC and CPO, for comparisons to the last bit: besag (disconnected
## graph with an isolated node, unscaled and scaled), bym, bym2, besagproper,
## besagproper2, generic0, generic1, seasonal, ar(2), z, group (ar1 and
## exchangeable), replicate and copy.
source(file.path("test", "reference", "R", "golden_io.R"))
criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
compat_inla <- function(...) golden_inla(..., control.compute = criteria)
compat_write <- function(name, ...) write_golden(paste0("compat_", name), ...)
suppressPackageStartupMessages(library(Matrix))
set.seed(20261130)

## ---------------------------------------------------------------------------
## Areal data on a 13-node graph with three connected components: a 2 x 4
## lattice with a chord (nodes 1-8), a path (9-12) and an isolated node (13).
edges <- rbind(c(1, 2), c(2, 3), c(3, 4), c(1, 5), c(2, 6), c(3, 7), c(4, 8),
               c(5, 6), c(6, 7), c(7, 8), c(2, 7), c(9, 10), c(10, 11), c(11, 12))
nreg <- 13
W <- sparseMatrix(i = c(edges[, 1], edges[, 2]), j = c(edges[, 2], edges[, 1]),
                  x = 1, dims = c(nreg, nreg))
u <- c(0.6, 0.4, 0.2, -0.3, 0.5, 0.1, -0.4, -0.6, 0.8, 0.3, -0.3, -0.7, 0.4)
areal <- data.frame(region = rep(1:nreg, 2), E = round(runif(2 * nreg, 10, 30), 3))
areal$y <- rpois(2 * nreg, areal$E * exp(0.2 + u[areal$region]))
areal_inputs <- list(data = as.list(areal), edges = list(i = edges[, 1], j = edges[, 2]), n = nreg)

fit_areal <- function(name, formula, description, extra = list()) {
    r <- compat_inla(formula, data = areal, family = "poisson", E = areal$E)
    compat_write(name, inputs = c(areal_inputs, list(formula = deparse(formula)), extra),
                 output = golden_extract(r), description = description)
}

fit_areal("latent_besag", y ~ 1 + f(region, model = "besag", graph = W),
          "Poisson, besag on a graph with components of sizes 8, 4 and 1 (unscaled)")
fit_areal("latent_besag_scaled", y ~ 1 + f(region, model = "besag", graph = W, scale.model = TRUE),
          "Poisson, scaled besag on a graph with components of sizes 8, 4 and 1")
fit_areal("latent_bym", y ~ 1 + f(region, model = "bym", graph = W),
          "Poisson, bym on a graph with components of sizes 8, 4 and 1")
fit_areal("latent_besagproper", y ~ 1 + f(region, model = "besagproper", graph = W),
          "Poisson, besagproper on a disconnected graph")
fit_areal("latent_besagproper2", y ~ 1 + f(region, model = "besagproper2", graph = W),
          "Poisson, besagproper2 (Leroux) on a disconnected graph")
## R's PC prior for phi, as the table the inla program receives (15 digits).
tab <- INLA:::inla.pc.bym.phi(graph = W, u = 0.5, alpha = 0.5, scale.model = TRUE,
                       return.as.table = TRUE, adjust.for.con.comp = TRUE)
xy <- as.numeric(strsplit(sub("^table:", "", tab), "[ \t]+")[[1]])
xy <- xy[!is.na(xy)]
nxy <- length(xy) %/% 2L
fit_areal("latent_bym2", y ~ 1 + f(region, model = "bym2", graph = W),
          "Poisson, bym2 (default PC priors) on a graph with components of sizes 8, 4 and 1",
          extra = list(phi_prior_table = list(x = xy[1:nxy], y = xy[nxy + 1:nxy])))

## ---------------------------------------------------------------------------
## generic0 and generic1 with user matrices, Gaussian data.
m <- 10
C0 <- sparseMatrix(i = c(1:m, 1:(m - 1)), j = c(1:m, 2:m),
                   x = c(rep(2.1, m), rep(-1, m - 1)), dims = c(m, m), symmetric = TRUE)
gen <- data.frame(idx = rep(1:m, 3))
gen$y <- round(0.5 + sin(gen$idx / 2) + rnorm(3 * m, sd = 0.3), 4)
r <- compat_inla(y ~ 1 + f(idx, model = "generic0", Cmatrix = C0), data = gen, family = "gaussian")
compat_write("latent_generic0",
             inputs = list(data = as.list(gen), C = list(i = c(1:m, 1:(m - 1)), j = c(1:m, 2:m),
                                                         x = c(rep(2.1, m), rep(-1, m - 1)), n = m)),
             output = golden_extract(r), description = "Gaussian, generic0 with a tridiagonal Cmatrix")
r <- compat_inla(y ~ 1 + f(region, model = "generic1", Cmatrix = W), data = areal,
                 family = "poisson", E = areal$E)
compat_write("latent_generic1", inputs = areal_inputs, output = golden_extract(r),
             description = "Poisson, generic1 with the adjacency matrix of the areal graph")

## ---------------------------------------------------------------------------
## Seasonal and AR(2) time series, Gaussian data.
ns <- 24
sea <- data.frame(t = 1:ns)
xs <- c(0.8, -0.2, -0.9)
for (k in 4:ns) xs[k] <- -sum(xs[(k - 3):(k - 1)]) + rnorm(1, sd = 0.3)
sea$y <- round(1 + xs + rnorm(ns, sd = 0.2), 4)
r <- compat_inla(y ~ 1 + f(t, model = "seasonal", season.length = 4), data = sea, family = "gaussian")
compat_write("latent_seasonal", inputs = list(data = as.list(sea), period = 4),
             output = golden_extract(r), description = "Gaussian, seasonal model with period 4")

nar <- 60
arx <- as.numeric(arima.sim(list(ar = c(0.6, -0.3)), nar))
ar2 <- data.frame(t = 1:nar, y = rpois(nar, exp(1.5 + 0.6 * arx)))
r <- compat_inla(y ~ 1 + f(t, model = "ar", order = 2), data = ar2, family = "poisson")
compat_write("latent_ar2", inputs = list(data = as.list(ar2), order = 2),
             output = golden_extract(r), description = "Poisson, ar(2) latent model")

## ---------------------------------------------------------------------------
## z model: 20 observations, 4 random effects through a dense Z.
nz <- 20
Z <- matrix(round(runif(nz * 4), 3), nz, 4)
zd <- data.frame(id = 1:nz)
zd$y <- round(as.numeric(1 + Z %*% c(1.5, -1.2, 0.8, -0.6)) + rnorm(nz, sd = 0.2), 4)
r <- compat_inla(y ~ 1 + f(id, model = "z", Z = Z), data = zd, family = "gaussian")
compat_write("latent_z", inputs = list(data = as.list(zd), Z = list(nrow = nz, ncol = 4, data = as.vector(Z))),
             output = golden_extract(r), description = "Gaussian, z model with a 20 x 4 matrix Z")

## ---------------------------------------------------------------------------
## group: rw1 in time with ar1 correlation across 4 groups, and iid with
## exchangeable correlation across 3 groups.
nt <- 8
ng <- 4
grp <- expand.grid(t = 1:nt, g = 1:ng)
grp$y <- round(0.1 * grp$t + 0.3 * sin(grp$t + grp$g / 2) + rnorm(nt * ng, sd = 0.2), 4)
r <- compat_inla(y ~ 1 + f(t, model = "rw1", group = g, control.group = list(model = "ar1")),
                 data = grp, family = "gaussian")
compat_write("latent_group_ar1", inputs = list(data = as.list(grp)), output = golden_extract(r),
             description = "Gaussian, rw1 grouped over 4 groups with ar1 group correlation")

ex <- expand.grid(i = 1:6, g = 1:3, k = 1:2)
eff <- matrix(rnorm(18, sd = 0.5), 6, 3)
eff[, 2] <- 0.7 * eff[, 1] + 0.3 * eff[, 2]
ex$y <- round(eff[cbind(ex$i, ex$g)] + rnorm(nrow(ex), sd = 0.3), 4)
r <- compat_inla(y ~ 1 + f(i, model = "iid", group = g, control.group = list(model = "exchangeable")),
                 data = ex, family = "gaussian")
compat_write("latent_group_exchangeable", inputs = list(data = as.list(ex[, c("i", "g", "y")])),
             output = golden_extract(r), description = "Gaussian, iid grouped over 3 groups, exchangeable")

## ---------------------------------------------------------------------------
## replicate: ar1 replicated 3 times.
rp <- expand.grid(t = 1:10, r = 1:3)
rp$y <- rpois(30, exp(1.5 + 0.6 * as.numeric(replicate(3, arima.sim(list(ar = 0.7), 10)))))
r <- compat_inla(y ~ 1 + f(t, model = "ar1", replicate = r), data = rp, family = "poisson")
compat_write("latent_replicate", inputs = list(data = as.list(rp)), output = golden_extract(r),
             description = "Poisson, ar1 with 3 replicates")

## ---------------------------------------------------------------------------
## copy: eta = u[i] + beta * u[j] with beta estimated.
cp <- data.frame(i = rep(1:15, 3), j = rep(c(3, 5, 1, 8, 2, 7, 4, 6, 12, 15, 9, 14, 10, 13, 11), 3))
uu <- rnorm(15)
cp$y <- round(uu[cp$i] + 0.6 * uu[cp$j] + rnorm(45, sd = 0.2), 4)
r <- compat_inla(y ~ 1 + f(i, model = "iid") + f(j, copy = "i", hyper = list(beta = list(fixed = FALSE))),
                 data = cp, family = "gaussian")
compat_write("latent_copy", inputs = list(data = as.list(cp)), output = golden_extract(r),
             description = "Gaussian, iid effect and a copy of it with estimated beta")
