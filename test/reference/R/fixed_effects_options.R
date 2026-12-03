## control.fixed = list(correlation.matrix = TRUE), alone and after a user's
## linear combination, and inla()'s `contrasts` (contr.treatment, contr.SAS,
## contr.sum, contr.helmert, contr.poly and a contrast matrix) in a Poisson
## model with a factor, a covariate and an rw1 (deterministic, TAUCS); also
## an ordered factor under R's default contrasts (contr.poly).
##
## With MatrixModels installed, inla() builds the fixed effects' design with
## MatrixModels::model.Matrix(sparse = TRUE), that is Matrix's
## sparse.model.matrix, whose columns of an interaction of a covariate with a
## factor are wrong under contr.sum and contr.helmert (and which crashes R
## under contr.poly). The interaction is therefore also fitted with R's
## model.matrix (MatrixModels hidden from inla()), and both designs recorded.
source(file.path("test", "reference", "R", "golden_io.R"))

set.seed(20261201)
n <- 80
d <- data.frame(x = round(rnorm(n), 3), g = factor(sample(c("a", "b", "c", "d"), n, replace = TRUE)),
                t = sample(1:12, n, replace = TRUE), E = round(runif(n, 0.5, 2), 2))
d$o <- factor(sample(c("low", "mid", "high"), n, replace = TRUE), levels = c("low", "mid", "high"), ordered = TRUE)
eta <- 0.3 + 0.5 * d$x + c(a = 0, b = 0.4, c = -0.3, d = 0.2)[as.character(d$g)] + sin(d$t / 2) / 3
d$y <- rpois(n, d$E * exp(eta))

fit <- function(..., formula = y ~ 1 + x + g + f(t, model = "rw1")) {
    golden_inla(formula, family = "poisson", E = E, data = d, ...)
}
## The summaries, modes and marginal likelihoods (not the configurations and marginals).
extract <- function(r) {
    out <- golden_extract(r)
    out[c("configs", "marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar")] <- NULL
    out
}
with_matrices <- function(r) {
    out <- extract(r)
    out$lincomb_names <- rownames(r$summary.lincomb.derived)
    out$lincomb_covariance <- golden_matrix(r$misc$lincomb.derived.covariance.matrix)
    out$lincomb_correlation <- golden_matrix(r$misc$lincomb.derived.correlation.matrix)
    out
}

lc <- inla.make.lincomb("(Intercept)" = 1, x = 2, t = c(1, rep(NA, 11)))
names(lc) <- "lc1"
correlation <- list(
    alone = with_matrices(fit(control.fixed = list(correlation.matrix = TRUE))),
    with_lincomb = with_matrices(fit(control.fixed = list(correlation.matrix = TRUE), lincomb = lc)))

## inla() with MatrixModels hidden, so that it calls model.matrix.
without_matrixmodels <- function(expr) {
    ns <- asNamespace("INLA")
    original <- get("inla.require", envir = ns)
    unlockBinding("inla.require", ns)
    assign("inla.require", function(pkg, ...) if (identical(pkg, "MatrixModels")) FALSE else original(pkg, ...),
           envir = ns)
    on.exit({
        assign("inla.require", original, envir = ns)
        lockBinding("inla.require", ns)
    })
    expr
}

base3 <- contr.treatment(4, base = 3)
contrasts <- list(
    treatment = extract(fit(contrasts = list(g = "contr.treatment"))),
    SAS = extract(fit(contrasts = list(g = "contr.SAS"))),
    sum = extract(fit(contrasts = list(g = "contr.sum"))),
    helmert = extract(fit(contrasts = list(g = "contr.helmert"))),
    poly = extract(fit(contrasts = list(g = "contr.poly"))),
    matrix = extract(fit(contrasts = list(g = base3))),
    ordered = extract(fit(formula = y ~ 1 + x + o + f(t, model = "rw1"))),
    ordered_treatment = extract(fit(formula = y ~ 1 + x + o + f(t, model = "rw1"),
                                           contrasts = list(o = "contr.treatment"))),
    sum_interaction = extract(fit(formula = y ~ 1 + x * g + f(t, model = "rw1"),
                                         contrasts = list(g = "contr.sum"))),
    sum_interaction_model_matrix = without_matrixmodels(extract(fit(formula = y ~ 1 + x * g + f(t, model = "rw1"),
                                                                           contrasts = list(g = "contr.sum")))))
designs <- list(
    model_matrix = golden_matrix(model.matrix(y ~ 1 + x * g, data = d, contrasts.arg = list(g = "contr.sum"))),
    sparse_model_matrix = golden_matrix(as.matrix(MatrixModels::model.Matrix(
        y ~ 1 + x * g, data = model.frame(y ~ 1 + x * g, d), contrasts.arg = list(g = "contr.sum"), sparse = TRUE))))
poly <- list(g = golden_matrix(contr.poly(4)), o = golden_matrix(contr.poly(3)))

write_golden("fixed_effects_options",
             inputs = list(data = list(x = d$x, g = as.character(d$g), o = as.character(d$o), t = d$t, E = d$E, y = d$y),
                           base3 = golden_matrix(base3)),
             output = list(correlation = correlation, contrasts = contrasts, contr_poly = poly, designs = designs),
             description = "control.fixed's correlation.matrix and inla()'s contrasts, Poisson with factor, x and rw1")
