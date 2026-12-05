## control.inla at values other than R-INLA's defaults, as deterministic R-INLA
## runs with DIC, WAIC and CPO, for comparisons to the last bit. Each golden
## compat_control_inla_<case> fits poisson_iid_rw1's model and data (two
## hyperparameters, the rw1's sum-to-zero constraint) with the control.inla
## settings in its inputs:
##   plain:     the optimiser's plain strategy with forward differences for the
##              gradient and the Hessian, a smaller h and tolerance, a restart
##              and no smart directions;
##   smart:     the smart strategy with two restarts and explicit tolerances
##              tolerance.f, .g and .x;
##   hessian:   a diagonal Hessian (so the gridsum interpolator), the skewness
##              scales not divided by their geometric mean, and the stupid
##              search's options;
##   marginals: dz and the Gaussian interpolator;
##   newton:    the likelihoods' 7-point stencil with step.len, Newton's step
##              factor and tolerance.step, and no initial values;
##   stencil7:  the 7-point stencil with its default step;
##   expert:    adjust.weights = FALSE (which the compact mode does not read),
##              constr.marginal.diagonal, a cpo.diff that no leave-one-out
##              density meets, and the identity reordering;
##   rerun:     inla.rerun of the default fit (its control.mode and tighter
##              control.inla);
##   diagonal:  diagonal = 0.5, added to the diagonal of the latent field's
##              posterior precision in every Gaussian approximation;
##   diagonal_vb: diagonal = 0.25 with control.vb's variance strategy, whose
##              corrected precisions keep it;
##   parallel:  parallel.linesearch, the line search's sectioning by a robust
##              fit to f at 8 points (R-INLA's bfgs4.c; 8 with one thread),
##              and one more optimiser run without it.
## compat_control_inla_bstrategy fits a Student-t model to data with outliers,
## whose curvature cmin = 0 clamps, with b.strategy = "skip",
## compat_control_inla_cmin_inf the same model with cmin = Inf, R-INLA's
## adaptive steps of the likelihoods' finite differences, and
## compat_control_inla_cmin_default with R-INLA's default cmin = -Inf, which
## the official macOS build reads as cmin = Inf. That golden is, on purpose,
## the official program's (test/rinla_bugs.jl): R-INLA with the fixes reads
## cmin = -Inf as no bound, as R-INLA on Linux does (fix/054-cmin-inf-platform-dependent),
## and where the precision of a Newton step is then not positive definite, it
## takes that step with the curvature bounded at 0, halved until it goes
## uphill (fix/125-unbounded-curvature-newton-abort; the official program
## aborts there): compat_control_inla_cmin_nobound is that fit, and
## compat_control_inla_cmin_nobound_lm that of a Student-t regression whose
## first Newton step bounds it. So with the
## official program (INLA_REFERENCE_BINARY=official) the script writes
## compat_control_inla_cmin_default only, and with another every golden but
## that one.
## compat_control_inla_nostupid fits compat_group_rw2diid's model and data,
## whose Hessian keeps moving the mode in R-INLA's stupid search, without it
## (stupid.search = FALSE).
##
## Usage (from the package root):
##   INLA_REFERENCE_SETUP=/path/to/setup.R Rscript test/reference/R/compat_control_inla.R
source(file.path("test", "reference", "R", "golden_io.R"))
criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
set.seed(20261130)

## As compat_latent2.R: no latent marginals, and of each configuration only
## theta, its log posteriors and the mode.
official <- golden_binary == "official"
write_case <- function(name, ...)
    if (official == (name == "compat_control_inla_cmin_default")) write_golden(name, ...)

compat_extract <- function(r) {
    g <- golden_extract(r)
    g$marginals_random <- NULL
    g$configs$config <- lapply(g$configs$config, function(k)
        k[intersect(names(k), c("theta", "log_posterior", "log_posterior_orig", "mean"))])
    g$opt_directions <- golden_matrix(r$misc$opt.directions)
    g
}

g <- jsonlite::fromJSON(file.path("test", "reference", "golden", "poisson_iid_rw1.json"))
d <- as.data.frame(g$inputs$data)
formula <- y ~ 1 + x + f(g, model = "iid") + f(t, model = "rw1")
fit <- function(name, ci, description) {
    r <- golden_inla(formula, family = "poisson", E = E, data = d, control.compute = criteria, control.inla = ci)
    write_case(paste0("compat_control_inla_", name), inputs = list(data = as.list(d), control_inla = ci),
               output = compat_extract(r), description = description)
    invisible(r)
}

fit("plain", list(h = 0.002, tolerance = 0.001, restart = 1L, optimise.strategy = "plain", num.gradient = "forward",
                  num.hessian = "forward", use.directions = FALSE),
    "control.inla: plain optimiser, forward differences, h, tolerance, restart, no directions")
fit("smart", list(h = 0.01, restart = 2L, tolerance.f = 0.001, tolerance.g = 0.002, tolerance.x = 0.0005),
    "control.inla: smart optimiser with two restarts and explicit tolerances")
fit("hessian", list(force.diagonal = TRUE, hessian.correct.skewness.only = FALSE, stupid.search.factor = 1.5,
                    stupid.search.max.iter = 10L),
    "control.inla: diagonal Hessian, skewness scales not normalised, stupid search options")
fit("marginals", list(dz = 0.5, interpolator = "gaussian"), "control.inla: dz and the Gaussian interpolator")
fit("newton", list(step.len = 0.001, stencil = 7L, step.factor = 0.5, tolerance.step = 1e-8,
                   compute.initial.values = FALSE),
    "control.inla: 7-point stencil with step.len, Newton's step factor and tolerance, no initial values")
fit("stencil7", list(stencil = 7L), "control.inla: 7-point stencil with its default step")
fit("expert", list(adjust.weights = FALSE, constr.marginal.diagonal = 1e-4, cpo.diff = 1000, reordering = "identity"),
    "control.inla: adjust.weights, constr.marginal.diagonal, cpo.diff, identity reordering")

## inla.rerun of the default fit.
r <- golden_inla(formula, family = "poisson", E = E, data = d, control.compute = criteria)
rr <- INLA::inla.rerun(r)
if (!identical(rr$mlik, INLA::inla.rerun(r)$mlik)) stop("inla.rerun is not deterministic")
write_case("compat_control_inla_rerun",
           inputs = list(data = as.list(d), mode_theta = r$mode$theta, mode_x = r$mode$x,
                         opt_directions = golden_matrix(r$misc$opt.directions)),
           output = compat_extract(rr), description = "inla.rerun of poisson_iid_rw1's default fit")

## Student-t observations with outliers: cmin = 0 clamps the curvature where
## the log-likelihood is convex, and b.strategy = "skip" drops the linear term
## there.
n <- 40
st <- data.frame(x = round(seq(-1, 1, length.out = n), 4), t = 1:n)
st$y <- round(1 + 0.5 * st$x + 0.3 * sin(st$t / 4) + rnorm(n, sd = 0.3), 4)
st$y[c(7, 19, 33)] <- st$y[c(7, 19, 33)] + c(6, -5, 8)
r <- golden_inla(y ~ 1 + x + f(t, model = "rw1"), family = "t", data = st, control.compute = criteria,
                 control.inla = list(b.strategy = "skip"))
write_case("compat_control_inla_bstrategy", inputs = list(data = as.list(st), control_inla = list(b.strategy = "skip")),
           output = compat_extract(r),
           description = "control.inla: b.strategy skip, Student-t with outliers, rw1")

## cmin = Inf: where the curvature of an expansion is not positive, R-INLA
## takes its finite differences again with a step ten times larger, up to a
## step of 1, and then clamps the curvature at DBL_EPSILON.
r <- golden_inla(y ~ 1 + x + f(t, model = "rw1"), family = "t", data = st, control.compute = criteria,
                 control.inla = list(cmin = Inf))
write_case("compat_control_inla_cmin_inf", inputs = list(data = as.list(st), control_inla = list(cmin = Inf)),
           output = compat_extract(r), description = "control.inla: cmin = Inf, Student-t with outliers, rw1")

## R-INLA's default cmin = -Inf: R-INLA takes the adaptive step where
## isinf(cmin) == 1, which Apple's isinf() also gives for -Inf, so that the
## official macOS build expands at -Inf as at Inf (its Linux build, and R-INLA
## with the fixes, as at a finite cmin).
r <- golden_inla(y ~ 1 + x + f(t, model = "rw1"), family = "t", data = st, control.compute = criteria,
                 control.inla = list(cmin = -Inf))
if (official) {
    write_case("compat_control_inla_cmin_default",
               inputs = list(data = as.list(st), control_inla = list(cmin = -Inf)), output = compat_extract(r),
               description = "control.inla: R-INLA's default cmin = -Inf (its macOS build), Student-t with outliers, rw1")
} else {
    write_case("compat_control_inla_cmin_nobound",
               inputs = list(data = as.list(st), control_inla = list(cmin = -Inf)), output = compat_extract(r),
               description = paste("control.inla: R-INLA's default cmin = -Inf with the fixes (no bound, and the curvature",
                                   "bounded at 0 on the Newton steps whose precision is not positive definite),",
                                   "Student-t with outliers, rw1"))
}

## stupid.search = FALSE: the Hessian's stencil is taken once, and the mode
## moves to its best point.
rw <- jsonlite::fromJSON(file.path("test", "reference", "golden", "compat_group_rw2diid.json"))$inputs
rwd <- as.data.frame(rw$data)
r <- golden_inla(y ~ 1 + f(node, model = "rw2diid", nrow = rw$nrow, ncol = rw$ncol, group = g, replicate = r),
                 family = "poisson", data = rwd, control.compute = criteria, control.inla = list(stupid.search = FALSE))
write_case("compat_control_inla_nostupid",
           inputs = list(data = as.list(rwd), nrow = rw$nrow, ncol = rw$ncol,
                         control_inla = list(stupid.search = FALSE)),
           output = compat_extract(r),
           description = "control.inla: stupid.search = FALSE, Poisson rw2diid with 2 groups and 3 replicates")

## diagonal, with and without the VB correction of the variances, and the parallel
## line search, on poisson_iid_rw1's model (after the fits above: inla() draws
## from R's random numbers, which make the Student-t data).
fit("diagonal", list(diagonal = 0.5), "control.inla: diagonal = 0.5 on the latent posterior precision's diagonal")
fit("diagonal_vb", list(diagonal = 0.25, control.vb = list(strategy = "variance")),
    "control.inla: diagonal = 0.25 with control.vb's variance strategy")
fit("parallel", list(parallel.linesearch = TRUE), "control.inla: the parallel line search (bfgs4)")

## A Student-t regression with R-INLA's default cmin = -Inf, at R-INLA's initial
## values far from its data (residuals of about 25): most curvatures are
## negative there, the precision of the first Newton step is not positive
## definite, and R-INLA with the fixes bounds its curvature at 0 and halves the
## step 11 times (fix/125-unbounded-curvature-newton-abort; the official
## program aborts). Last, as set.seed() restarts R's random numbers.
if (!official) {
    set.seed(12)
    n <- 30
    tr <- data.frame(x = round(rnorm(n), 4))
    tr$y <- round(25 + 8 * tr$x + 3 * rt(n, df = 4), 4)
    r <- golden_inla(y ~ 1 + x, family = "t", data = tr, control.compute = criteria, control.inla = list(cmin = -Inf))
    write_case("compat_control_inla_cmin_nobound_lm",
               inputs = list(data = as.list(tr), control_inla = list(cmin = -Inf)), output = compat_extract(r),
               description = paste("control.inla: R-INLA's default cmin = -Inf with the fixes, a Student-t regression",
                                   "whose first Newton step bounds the curvature at 0"))
}
