## R-INLA's smaller options (coverage item 23), for
## test/frontend/test_smaller_options.jl (deterministic, TAUCS):
## * control.expert$disable.gaussian.check: Gaussian observations treated as
##   any others (Newton iterations, the VB correction);
## * f()'s vb.correct: FALSE for one term, two nodes of another;
## * control.fixed$remove.names: the intercept removed after the factor's
##   expansion with an intercept;
## * control.compute's graph and q: the latent field's graph (inla.graph) and
##   the image of its precision's pattern, with a row without a response
##   that links two otherwise unlinked nodes;
## * quantiles and cdf per block (item 14).
source(file.path("test", "reference", "R", "golden_io.R"))

extract <- function(r) {
    out <- golden_extract(r)
    out[c("marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar",
          "summary_linear_predictor", "summary_fitted_values", "joint_hyper")] <- NULL
    out$mode$x <- NULL
    out$configs <- NULL
    out
}

set.seed(20261201)
n <- 40
d <- data.frame(x = round(rnorm(n), 3), t = rep(1:8, 5), f = rep(c("a", "b", "c", "d"), 10))
d$s <- d$t %% 4 + 1
d$z <- round(1 + 0.5 * d$x + rnorm(8, 0, 0.5)[d$t] + rnorm(n, 0, 0.3), 4)
d$y <- rpois(n, exp(0.5 + 0.4 * d$x + rnorm(8, 0, 0.4)[d$t] + rnorm(4, 0, 0.3)[d$s]))
## one more row, without a response, linking t = 1 and s = 3
d <- rbind(d, data.frame(x = 0.3, t = 1, f = "a", s = 3, z = NA, y = NA))

gaussian_check <- extract(golden_inla(z ~ 1 + x + f(t, model = "iid"), data = d,
                                      control.expert = list(disable.gaussian.check = TRUE)))

r <- golden_inla(y ~ 1 + x + f(t, model = "iid", vb.correct = FALSE) + f(s, model = "iid", vb.correct = c(1, 3)),
                 family = "poisson", data = d, control.compute = list(graph = TRUE, q = TRUE))
vb_correct <- extract(r)
g <- r$graph
graph <- list(n = g$n, nnbs = g$nnbs, nbs = lapply(g$nbs, function(v) if (length(v) == 0) integer(0) else v))
q_image <- if (is.null(r$Q$Q)) NULL else golden_matrix(r$Q$Q@grey)

remove_names <- extract(golden_inla(z ~ 1 + x + f, data = d, control.fixed = list(remove.names = "(Intercept)")))

## quantiles and cdf per block (coverage item 14): f()'s quantiles, control.fixed's and
## control.predictor's quantiles and cdf, and inla()'s quantiles for the rest.
rq <- golden_inla(y ~ 1 + x + f(t, model = "iid", quantiles = c(0.1, 0.9)), family = "poisson", data = d,
                  quantiles = c(0.05, 0.5, 0.95), control.fixed = list(quantiles = c(0.2, 0.8), cdf = c(0, 1)),
                  control.predictor = list(quantiles = 0.3, cdf = 1.5))
block_quantiles <- extract(rq)
block_quantiles$summary_linear_predictor <- golden_df(rq$summary.linear.predictor)
block_quantiles$summary_fitted_values <- golden_df(rq$summary.fitted.values)

write_golden("smaller_options",
             inputs = list(data = list(x = d$x, t = d$t, s = d$s, f = d$f, z = d$z, y = d$y)),
             output = list(gaussian_check = gaussian_check, vb_correct = vb_correct, remove_names = remove_names,
                           graph = graph, q_image = q_image, block_quantiles = block_quantiles),
             description = "disable.gaussian.check, vb.correct per term, remove.names, control.compute's graph and q, quantiles and cdf per block")
