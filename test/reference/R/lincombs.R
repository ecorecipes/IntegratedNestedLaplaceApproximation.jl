## Linear combinations in the Poisson iid + rw1 model (same data as
## poisson_iid_rw1), with their correlation matrix.
source(file.path("test", "reference", "R", "golden_io.R"))
g <- jsonlite::fromJSON(file.path("test", "reference", "golden", "poisson_iid_rw1.json"))
d <- as.data.frame(g$inputs$data)
lc1 <- inla.make.lincomb("(Intercept)" = 1, t = c(1, rep(NA, 19)))
lc2 <- inla.make.lincomb(x = 2, g = c(NA, 1, -1, NA), t = c(rep(NA, 4), 0.5, 0.5, rep(NA, 14)))
lc3 <- inla.make.lincomb("(Intercept)" = 1, x = -1)
names(lc1) <- "lc1"; names(lc2) <- "lc2"; names(lc3) <- "lc3"
lcs <- c(lc1, lc2, lc3)
r <- golden_inla(y ~ 1 + x + f(g, model = "iid") + f(t, model = "rw1"),
                 family = "poisson", E = E, data = d, lincomb = lcs,
                 control.inla = list(lincomb.derived.correlation.matrix = TRUE))
out <- golden_extract(r)
out$lincomb_covariance <- golden_matrix(r$misc$lincomb.derived.covariance.matrix)
out$lincomb_correlation <- golden_matrix(r$misc$lincomb.derived.correlation.matrix)
write_golden("lincombs",
             inputs = list(data = as.list(d),
                           lincombs = list(lc1 = list(intercept = 1, t = list(i = 1, w = 1)),
                                           lc2 = list(x = 2, g = list(i = c(2, 3), w = c(1, -1)),
                                                      t = list(i = c(5, 6), w = c(0.5, 0.5))),
                                           lc3 = list(intercept = 1, x = -1))),
             output = out,
             description = "Linear combinations (derived) with correlation matrix, Poisson iid + rw1")
