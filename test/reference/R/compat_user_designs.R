## User-supplied integration points (control.inla's int.strategy = "user",
## "user.std" and "user.expert" with int.design: one column per θ and a
## weight column), on poisson_iid_rw1's model (two hyperparameters), with
## DIC, WAIC and CPO:
##   compat_design_user: a 3 × 3 grid of θ around the default fit's mode with
##     unequal weights, and a far point (early-stopped);
##   compat_design_user_std: points in standardised units, which R-INLA scales
##     by the skewness corrections, a far one included (not early-stopped);
##   compat_design_user_expert: the user grid's points, whose weights stand
##     for the configurations' whole weights (the density included).
source(file.path("test", "reference", "R", "golden_io.R"))

g <- jsonlite::fromJSON(file.path("test", "reference", "golden", "poisson_iid_rw1.json"))
d <- as.data.frame(g$inputs$data)
criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
fit <- function(...) golden_inla(y ~ 1 + x + f(g, model = "iid") + f(t, model = "rw1"), family = "poisson", E = E,
                                 data = d, control.compute = criteria, ...)
th <- fit()$mode$theta
grid <- rbind(as.matrix(expand.grid(th[1] + c(-0.5, 0, 0.5), th[2] + c(-0.4, 0, 0.4))), th + c(4, -3))
designs <- list(
    user = cbind(grid, c(1, 2, 1, 2, 4, 2, 1, 2, 1, 0.5)),
    user_std = cbind(rbind(c(0, 0), c(1, 0), c(-1, 0), c(0, 1), c(0, -1), c(1.5, 1.5), c(-1.5, -1.5), c(4, -4)),
                     c(4, 1, 1, 1, 1, 0.5, 0.5, 0.25)),
    user_expert = cbind(grid, c(exp(-0.5 * rowSums(((grid[1:9, ] - rep(th, each = 9)) / 0.5)^2)), 1e-3)))
for (name in names(designs)) {
    D <- designs[[name]]
    dimnames(D) <- NULL
    r <- fit(control.inla = list(int.strategy = sub("_", ".", name), int.design = D))
    write_golden(paste0("compat_design_", name),
                 inputs = list(data = as.list(d), design = golden_matrix(D), strategy = sub("_", ".", name)),
                 output = golden_extract(r),
                 description = paste("int.strategy =", sub("_", ".", name), "with int.design, Poisson iid + rw1"))
}
