## Linear combinations with explicit zero weights: R-INLA keeps every weight of
## a vector given to inla.make.lincombs (one per combination, for an effect with
## one node), zeros included, and the stored entries of a sparse matrix, zeros
## included (inla.as.sparse(zeros.rm = FALSE)); it drops the zeros of a dense
## matrix. A kept zero can start a combination's forward solve earlier in the
## factor's order, which changes the length of its dot products.
## poisson_iid_rw1's model as deterministic runs, its lincombs given with
## explicit zeros ("zeros") and as the same combinations without them
## ("dropped").
source(file.path("test", "reference", "R", "golden_io.R"))

g <- jsonlite::fromJSON(file.path("test", "reference", "golden", "poisson_iid_rw1.json"))
d <- as.data.frame(g$inputs$data)
nt <- length(unique(d$t))
ng <- length(unique(d$g))
intercept <- c(1, 0, 1, 0)
x <- c(0, 1, 0.5, 0)
## the terms' weights: explicit zeros on early nodes, nonzero weights later
t_i <- c(1, 1, 2, 2, 3, 4, 4)
t_j <- c(1, nt, 1, 2, nt - 1, 1, 3)
t_x <- c(0, 1, 0, 0.5, 2, 0, 1)
g_i <- c(1, 2, 3, 4)
g_j <- c(1, 1, ng, 2)
g_x <- c(0, 1, 0, 1)
fit <- function(lc) {
    golden_inla(y ~ 1 + x + f(g, model = "iid") + f(t, model = "rw1"), family = "poisson", E = E, data = d,
                lincomb = lc)
}
zeros <- fit(inla.make.lincombs("(Intercept)" = intercept, x = x,
                                t = Matrix::sparseMatrix(i = t_i, j = t_j, x = t_x, dims = c(4, nt)),
                                g = Matrix::sparseMatrix(i = g_i, j = g_j, x = g_x, dims = c(4, ng))))
dense <- function(i, j, v, n) {
    m <- matrix(0, 4, n)
    m[cbind(i, j)] <- v
    m
}
## R-INLA refuses an effect without entries in a combination, so each
## combination of "dropped" names only its effects with nonzero weights
## (inla.make.lincomb drops the zeros of its vectors).
lc_dropped <- function(k) {
    args <- list()
    if (intercept[k] != 0) args[["(Intercept)"]] <- intercept[k]
    if (x[k] != 0) args$x <- x[k]
    tk <- dense(t_i, t_j, t_x, nt)[k, ]
    if (any(tk != 0)) args$t <- tk
    gk <- dense(g_i, g_j, g_x, ng)[k, ]
    if (any(gk != 0)) args$g <- gk
    lc <- do.call(inla.make.lincomb, args)
    names(lc) <- paste0("lc", k)
    lc
}
dropped <- fit(do.call(c, lapply(1:4, lc_dropped)))
same <- identical(zeros$summary.lincomb.derived, dropped$summary.lincomb.derived)
message("lincomb summaries identical with and without explicit zeros: ", same)
write_golden("compat_lincomb_zero_weights",
             inputs = list(data = as.list(d), intercept = intercept, x = x,
                           t = list(i = t_i, j = t_j, x = t_x), g = list(i = g_i, j = g_j, x = g_x)),
             output = list(zeros = golden_extract(zeros), dropped = golden_extract(dropped), identical = same),
             description = paste("poisson_iid_rw1's model with linear combinations given with explicit zero weights",
                                 "(vectors and sparse matrices, which R-INLA keeps) and without them"))
