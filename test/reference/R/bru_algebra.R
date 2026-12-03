## inlabru's mapper algebra: composite mappers evaluated on their own and in
## bru fits, the mapper of fmesher's collections of function spaces, and a
## user-defined non-linear mapper as a component's marginal stage.
##   bru_algebra_eval:   ibm_jacobian and ibm_eval at a state of bm_sum,
##                       bm_repeat (contiguous, interleaved, mixed),
##                       bm_reparam, bm_pipe (scale and shift stages; a
##                       matrix then a mesh), bm_multi, bm_collect (and
##                       hidden, inla_f = TRUE), bm_fmesher of an
##                       fm_collect (spaces by number and by name), and the
##                       user mapper alone and after a mesh mapper;
##   bru_algebra_fits:   Gaussian bru fits (one INLA run each) of components
##                       mapped by bm_sum, bm_repeat, bm_reparam and the same
##                       model as a bm_pipe of bm_matrix and bm_index, a pipe
##                       with scale and shift stages, bm_multi of a 1-D mesh
##                       and an index, and bm_fmesher of an fm_collect;
##   bru_algebra_stage:  a Gaussian bru fit of iid effects through the user
##                       mapper (exp) as their marginal stage (iterated).
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(inlabru))
suppressPackageStartupMessages(library(fmesher))

## The golden protocol of golden_inla(), passed through bru's options.
bru_golden_options <- list(
    num.threads = "1:1", safe = FALSE, bru_verbose = 0,
    control.inla = list(cmin = 0),
    control.compute = list(config = TRUE, internal.opt = FALSE, smtp = "taucs")
)

bru_extract <- function(fit) {
    out <- golden_extract(fit)
    out$bru <- list(inlabru = as.character(packageVersion("inlabru")),
                    states = lapply(fit$bru_iinla$states, function(s) lapply(s, golden_vec)),
                    n_inla = length(fit$bru_iinla$states))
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

## A user-defined non-linear mapper: the exponential of its state, a stage
## whose size is its state's (as bm_marginal's).
bm_exp <- function() bru_mapper_define(list(is_linear = FALSE), new_class = "bm_exp")
stage_n <- function(mapper, ..., state = NULL, n_state = NULL) {
    if (!is.null(state)) length(state) else if (is.null(n_state)) NA_integer_ else n_state
}
.S3method("ibm_n", "bm_exp", stage_n)
.S3method("ibm_n_output", "bm_exp", function(mapper, input, state = NULL, ..., n_state = NULL) {
    stage_n(mapper, state = state, n_state = n_state)
})
.S3method("ibm_values", "bm_exp", function(mapper, ..., state = NULL, n_state = NULL) {
    n <- stage_n(mapper, state = state, n_state = n_state)
    if (is.na(n)) NULL else seq_len(n)
})
.S3method("ibm_jacobian", "bm_exp", function(mapper, input, state = NULL, ...) {
    Matrix::Diagonal(n = length(state), exp(state))
})
.S3method("ibm_eval", "bm_exp", function(mapper, input, state = NULL, ...) exp(state))

## ---------------------------------------------------------------------------
## The mappers on their own.

case <- function(mapper, input, state, ...) {
    list(state = state, jacobian = golden_matrix(ibm_jacobian(mapper, input, state = state, ...)),
         value = golden_vec(ibm_eval(mapper, input, state = state, ...)), n = ibm_n(mapper, ...))
}

mesh1 <- fm_mesh_1d(c(0, 1, 2.5, 4))
mesh2 <- fm_mesh_1d(c(0, 2, 3, 5, 6))
xs <- c(0.3, 1.7, 2.5, 3.9, 0.75)
set.seed(20270901)
st <- function(n) round(rnorm(n), 4)
B <- Matrix::sparseMatrix(i = c(1, 2, 2, 3, 4, 4), j = c(1, 1, 2, 2, 3, 1), x = c(0.5, 1.5, -0.25, 2, 0.75, 1.25),
                          dims = c(4, 3))
AA <- Matrix::sparseMatrix(i = c(1, 2, 3, 4, 1, 3), j = c(1, 2, 3, 4, 2, 4), x = c(1.1, 0.7, -1.3, 0.9, 0.35, 2.2),
                           dims = c(4, 4))
coll <- fm_collect(list(a = mesh1, b = mesh2))
coll_in <- data.frame(loc = c(0.5, 2.5, 3.5, 5.5, 1.25, 4.0), index = c(1, 2, 1, 2, 3, 2))
coll_named <- data.frame(loc = c(0.5, 2.5, 3.5, 5.5), index = c("a", "b", "a", "b"))
hidden <- bm_collect(list(u = bm_index(4), v = bm_index(4)), hidden = TRUE)
exp_pipe <- bm_pipe(list(a = bm_fmesher(mesh1), b = bm_exp()))
cases <- list(
    sum = case(bm_sum(list(a = bm_fmesher(mesh1), b = bm_index(3))), list(a = xs, b = c(2, 1, 3, 3, 1)), st(7)),
    sum_single = case(bm_sum(list(a = bm_fmesher(mesh1), b = bm_fmesher(mesh1)), single_input = TRUE), xs, st(8)),
    repeat_contiguous = case(bm_repeat(bm_fmesher(mesh1), 3), xs, st(12)),
    repeat_interleaved = case(bm_repeat(bm_fmesher(mesh1), 2, interleaved = TRUE), xs, st(8)),
    repeat_mixed = case(bm_repeat(bm_index(3), c(2, 1, 2), interleaved = c(FALSE, TRUE, FALSE)),
                        c(1, 3, 2, 2), st(15)),
    reparam = case(bm_reparam(bm_fmesher(mesh1), B), xs, st(3)),
    pipe_scale_shift = case(bm_pipe(list(mapper = bm_fmesher(mesh1), scale = bm_scale(), shift = bm_shift())),
                            list(mapper = xs, scale = c(2, -1, NA, 0.5, 3), shift = c(10, 20, 30, 40, 50)), st(4)),
    pipe_matrix = case(bm_pipe(list(AA = bm_matrix(4L), BB = bm_fmesher(mesh1))), list(AA = AA, BB = xs), st(4)),
    multi = case(bm_multi(list(space = bm_fmesher(mesh1), time = bm_index(3))),
                 list(space = xs, time = c(1, 2, 3, 1, 2)), st(12)),
    multi_shift = case(bm_multi(list(space = bm_pipe(list(mapper = bm_index(4), offset = bm_shift())),
                                     time = bm_index(3))),
                       list(space = list(mapper = c(2, 3, 4, 1, 1), offset = c(3, 4, 5, 6, 7)), time = c(1, 2, 3, 1, 2)),
                       st(12)),
    collect = case(bm_collect(list(u = bm_fmesher(mesh1), v = bm_index(3))), list(u = xs, v = c(1, 3)), st(7)),
    collect_hidden = c(case(hidden, c(1, 2, 3), st(8), inla_f = TRUE),
                       list(n_all = ibm_n(hidden), values_inla = golden_vec(ibm_values(hidden, inla_f = TRUE)))),
    fm_collect = case(bm_fmesher(coll), coll_in, st(9)),
    fm_collect_named = case(bm_fmesher(coll), coll_named, st(9)),
    exp_stage = list(state = c(-1.5, 0, 0.3, 2.25),
                     jacobian = golden_matrix(ibm_jacobian(bm_exp(), NULL, state = c(-1.5, 0, 0.3, 2.25))),
                     value = golden_vec(ibm_eval(bm_exp(), NULL, state = c(-1.5, 0, 0.3, 2.25)))),
    exp_pipe = case(exp_pipe, list(a = xs), st(4))
)
write_golden("bru_algebra_eval",
             inputs = list(mesh1 = mesh1$loc, mesh2 = mesh2$loc, xs = xs, B = golden_sparse(B), AA = golden_sparse(AA),
                           coll_loc = coll_in$loc, coll_index = coll_in$index, coll_named_loc = coll_named$loc,
                           coll_named_index = coll_named$index),
             output = cases,
             description = "inlabru's composite mappers and a user non-linear mapper: ibm_jacobian and ibm_eval at a state")

## ---------------------------------------------------------------------------
## Fits.

gaussian_fit <- function(cmp, data) {
    bru(cmp, bru_obs(y ~ ., family = "gaussian", data = data), options = bru_golden_options)
}

set.seed(20270902)
n <- 40
d <- data.frame(a = sample(1:5, n, replace = TRUE), b = sample(1:4, n, replace = TRUE),
                x = sample(1:8, n, replace = TRUE), g = sample(1:5, n, replace = TRUE),
                w = round(runif(n, 0.5, 2), 3), s = round(rnorm(n), 3),
                xs = round(runif(n, 0, 4), 3), t = sample(1:3, n, replace = TRUE),
                region = sample(1:2, n, replace = TRUE))
d$loc <- ifelse(d$region == 1, round(runif(n, 0, 4), 3), round(runif(n, 0, 6), 3))
effect <- round(rnorm(12), 3)
d$y <- round(1 + effect[d$a] - effect[d$b + 5] + 0.5 * sin(d$xs) + d$s + rnorm(n, sd = 0.4), 4)

## inlabru's test of bm_reparam: u[1:4] + cumsum(u[5:8]), then cumsum(u[5:8]).
Bdense <- rbind(c(1, 0, 0, 0, 1, 0, 0, 0), c(0, 1, 0, 0, 1, 1, 0, 0), c(0, 0, 1, 0, 1, 1, 1, 0),
                c(0, 0, 0, 1, 1, 1, 1, 1), c(0, 0, 0, 0, 1, 0, 0, 0), c(0, 0, 0, 0, 1, 1, 0, 0),
                c(0, 0, 0, 0, 1, 1, 1, 0), c(0, 0, 0, 0, 1, 1, 1, 1))
nz <- which(Bdense != 0, arr.ind = TRUE)
Bfull <- Matrix::sparseMatrix(i = nz[, 1], j = nz[, 2], x = Bdense[nz], dims = dim(Bdense))
## An integer count of labels: in a component formula, inlabru reads a
## literal 8L as 8, which bm_matrix takes as one label "8".
nB <- ncol(Bfull)

fits <- list(
    sum = gaussian_fit(~ Intercept(1) +
                           field(list(a = a, b = b), model = "iid",
                                 mapper = bm_sum(list(a = bm_index(5), b = bm_index(4)))), d),
    repeat_contiguous = gaussian_fit(~ Intercept(1) + field(x, model = "iid", mapper = bm_repeat(bm_index(8), 2)), d),
    repeat_mixed = gaussian_fit(~ Intercept(1) +
                                    field(g, model = "iid",
                                          mapper = bm_repeat(bm_index(5), c(1, 2), interleaved = c(FALSE, TRUE))), d),
    reparam = gaussian_fit(~ Intercept(1) + field(x, model = "iid", mapper = bm_reparam(bm_index(8), Bfull)), d),
    pipe_matrix = gaussian_fit(~ Intercept(1) +
                                   field(list(AA = Bfull, BB = x), model = "iid",
                                         mapper = bm_pipe(list(AA = bm_matrix(nB), BB = bm_index(8)))), d),
    pipe_scale_shift = gaussian_fit(~ Intercept(1) +
                                        field(list(mapper = g, scale = w, shift = s), model = "iid",
                                              mapper = bm_pipe(list(mapper = bm_index(5), scale = bm_scale(),
                                                                    shift = bm_shift()))), d),
    multi = gaussian_fit(~ Intercept(1) +
                             field(list(space = xs, time = t), model = "iid",
                                   mapper = bm_multi(list(space = bm_fmesher(mesh1), time = bm_index(3)))), d),
    fm_collect = gaussian_fit(~ Intercept(1) +
                                  field(data.frame(loc = loc, index = region), model = "iid",
                                        mapper = bm_fmesher(coll)), d)
)
write_golden("bru_algebra_fits",
             inputs = list(data = as.list(d), mesh1 = mesh1$loc, mesh2 = mesh2$loc, B = golden_sparse(Bfull)),
             output = lapply(fits, bru_extract),
             description = "inlabru: Gaussian fits of components mapped by bm_sum, bm_repeat, bm_reparam, bm_pipe, bm_multi and bm_fmesher(fm_collect)")

## ---------------------------------------------------------------------------
## A user non-linear mapper as a marginal stage.

set.seed(20270903)
ds <- data.frame(g = rep(1:8, each = 5))
u <- rnorm(8, sd = 0.5)
ds$y <- round(1 + exp(u[ds$g]) + rnorm(nrow(ds), sd = 0.3), 4)
stage <- gaussian_fit(~ Intercept(1) + field(g, model = "iid", marginal = bm_exp()), ds)
write_golden("bru_algebra_stage",
             inputs = list(data = as.list(ds)),
             output = bru_extract(stage),
             description = "inlabru: iid effects through a user-defined exp mapper as their marginal stage, Gaussian data")
