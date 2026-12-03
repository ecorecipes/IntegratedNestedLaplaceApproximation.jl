## inlabru's smaller tools, and R-INLA's options passed through bru.
##   bru_api_fit:        a Gaussian rw1 model with two observation models (tags
##                       A and B, B with two missing responses), with DIC and
##                       WAIC: tidy, glance, bru_index, bru_state, and
##                       bru_rerun(bru_set_missing(fit, keep = list(A = -(1:5))));
##   bru_api_predict:    augment and a list-valued predict (2000 samples);
##   bru_api_transform:  bru_forward_transformation and
##                       bru_inverse_transformation for seven distributions,
##                       with and without tail.split.;
##   bru_api_options:    rankdef, control.mode (fixed theta), lincomb,
##                       selection and control.fixed's cdf through bru;
##   bru_api_int:        fm_int with int.args nsub1 and nsub2 (1-D, 2-D and a
##                       product, method "direct");
##   bru_api_block:      fmesher's fm_block helpers.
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
                    n_inla = length(fit$bru_iinla$states),
                    track = lapply(split(fit$bru_iinla$track, fit$bru_iinla$track$iteration),
                                   function(t) list(effect = t$effect, mode = golden_vec(t$mode),
                                                    sd = golden_vec(t$sd))))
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
state_list <- function(s) lapply(s, golden_vec)

ic_options <- modifyList(bru_golden_options, list(control.compute = list(dic = TRUE, waic = TRUE)))

set.seed(20270801)
field <- cumsum(rnorm(10, sd = 0.3))
da <- data.frame(x = round(rnorm(30), 4), t = rep(1:10, 3))
da$y <- round(1 + 0.5 * da$x + field[da$t] + rnorm(30, sd = 0.3), 4)
db <- data.frame(x = round(rnorm(12), 4), t = rep(1:6, 2))
db$y <- round(1 + 0.5 * db$x + field[db$t] + rnorm(12, sd = 0.3), 4)
db$y[c(2, 7)] <- NA
cmp <- ~ Intercept(1) + x + field(t, model = "rw1")
obs_a <- bru_obs(y ~ ., family = "gaussian", data = da, tag = "A")
obs_b <- bru_obs(y ~ ., family = "gaussian", data = db, tag = "B")
fit <- bru(cmp, obs_a, obs_b, options = ic_options)
gl <- glance(fit)
rerun <- bru_rerun(bru_set_missing(fit, keep = list(A = -(1:5))))
write_golden("bru_api_fit",
             inputs = list(data_a = as.list(da), data_b = as.list(db)),
             output = list(fit = bru_extract(fit), rerun = bru_extract(rerun),
                           tidy_fixed = golden_df(tidy(fit)), tidy_hyperpar = golden_df(tidy(fit, effects = "hyperpar")),
                           glance = list(dic = gl$dic, waic = gl$waic, marginal_loglik = gl$marginal_loglik,
                                         nobs = gl$nobs),
                           index = list(all = bru_index(fit), A = bru_index(fit, "A"), B = bru_index(fit, "B"),
                                        BA = bru_index(fit, c("B", "A")), two = bru_index(fit, 2L),
                                        missing = bru_index(fit, what = "missing"),
                                        B_observed = bru_index(fit, "B", what = "observed")),
                           state = list(mode = state_list(bru_state(fit)[[1]]),
                                        mean = state_list(bru_state(fit, "mean")[[1]]),
                                        sd = state_list(bru_state(fit, "sd")[[1]]),
                                        q025 = state_list(bru_state(fit, "0.025quant")[[1]]),
                                        mode_internal = state_list(bru_state(fit, internal_hyperpar = TRUE)[[1]]),
                                        joint_mode = state_list(bru_state(fit, "joint_mode")[[1]]),
                                        predictor_sd = golden_vec(bru_state(fit, "predictor_sd")[[1]]))),
             description = "inlabru: tidy, glance, bru_index, bru_state and bru_rerun(bru_set_missing()) of a two-observation Gaussian fit")

pred <- predict(fit, da[1:6, ], ~ list(eta = Intercept + x + field, lambda = exp(field)), n.samples = 2000L,
                seed = 1L)
aug <- augment(fit, da[1:6, ], ~ Intercept + x + field, n_samples = 2000L, seed = 2L)
write_golden("bru_api_predict",
             inputs = list(rows = 1:6),
             output = list(eta = golden_df(as.data.frame(pred$eta)), lambda = golden_df(as.data.frame(pred$lambda)),
                           augment = golden_df(as.data.frame(aug))),
             description = "inlabru: a list-valued predict and augment of bru_api_fit's fit (2000 samples)")

u <- seq(-7, 7, by = 0.5)
dists <- list(
    exp = list(q = qexp, p = pexp, par = list(rate = 2)),
    gamma = list(q = qgamma, p = pgamma, par = list(shape = 2, rate = 3)),
    beta = list(q = qbeta, p = pbeta, par = list(shape1 = 2, shape2 = 5)),
    norm = list(q = qnorm, p = pnorm, par = list(mean = 1, sd = 2)),
    lnorm = list(q = qlnorm, p = plnorm, par = list(meanlog = 0.3, sdlog = 0.7)),
    unif = list(q = qunif, p = punif, par = list(min = -1, max = 3)),
    weibull = list(q = qweibull, p = pweibull, par = list(shape = 1.5, scale = 2))
)
transforms <- lapply(dists, function(d) {
    fwd <- do.call(bru_forward_transformation, c(list(d$q, u), d$par))
    fwd1 <- do.call(bru_forward_transformation, c(list(d$q, u), d$par, list(tail.split. = 1)))
    list(par = d$par, forward = fwd, forward_split1 = fwd1,
         inverse = do.call(bru_inverse_transformation, c(list(d$p, fwd), d$par)),
         inverse_split = do.call(bru_inverse_transformation, c(list(d$p, fwd), d$par,
                                                              list(tail.split. = median(fwd)))),
         split = median(fwd))
})
write_golden("bru_api_transform", inputs = list(u = u), output = transforms,
             description = "inlabru: bru_forward_transformation and bru_inverse_transformation")

fit_rankdef <- bru(~ Intercept(1) + x + field(t, model = "rw1", rankdef = 2), obs_a, options = bru_golden_options)
fit_fixed <- bru(cmp, obs_a, options = modifyList(bru_golden_options,
                                                  list(control.mode = list(theta = c(2.1, 1.3), fixed = TRUE))))
lc <- inla.make.lincombs(Intercept = c(1, 1), x = c(2, -1))
fit_lc <- bru(cmp, obs_a, options = modifyList(bru_golden_options,
                                               list(lincomb = lc, selection = list(field = 1:3),
                                                    control.fixed = list(cdf = c(0, 1)))))
write_golden("bru_api_options",
             inputs = list(theta = c(2.1, 1.3), cdf = c(0, 1), selection = 1:3),
             output = list(rankdef = bru_extract(fit_rankdef), fixed = bru_extract(fit_fixed),
                           lincomb = c(bru_extract(fit_lc),
                                       list(summary_lincomb = golden_df(fit_lc$summary.lincomb.derived),
                                            selection_mean = golden_vec(fit_lc$selection$mean),
                                            selection_cov = golden_matrix(fit_lc$selection$cov.matrix),
                                            fixed_cdf = golden_df(fit_lc$summary.fixed)))),
             description = "inlabru: rankdef, control.mode with a fixed theta, lincomb, selection and control.fixed's cdf through bru")

boundary <- matrix(c(0, 0, 1, 0, 1, 1, 0, 1), ncol = 2, byrow = TRUE)
mesh <- fm_mesh_2d_inla(loc.domain = boundary, max.edge = c(0.5, 1), offset = c(0.1, 0.3))
mesh1 <- fm_mesh_1d(c(0, 1, 2.5, 4))
ips_df <- function(ips) {
    df <- as.data.frame(ips)
    if ("geometry" %in% names(df)) {
        co <- sf::st_coordinates(ips)
        df$geometry <- NULL
        df$x <- co[, 1]
        df$y <- co[, 2]
    }
    golden_df(df)
}
write_golden("bru_api_int",
             inputs = list(loc = golden_matrix(mesh$loc[, 1:2]), tv = golden_matrix(mesh$graph$tv),
                           knots = golden_vec(mesh1$loc)),
             output = list(one = golden_df(as.data.frame(fm_int(list(x = mesh1),
                                                                int.args = list(method = "direct", nsub1 = 4)))),
                           two = ips_df(fm_int(list(geometry = mesh), int.args = list(method = "direct", nsub2 = 2))),
                           product = ips_df(fm_int(list(geometry = mesh, time = mesh1),
                                                   int.args = list(method = "direct", nsub1 = 3, nsub2 = 1))),
                           both = ips_df(fm_int(list(geometry = mesh, time = mesh1),
                                                int.args = list(method = "direct", nsub = 2)))),
             description = "fmesher::fm_int with int.args nsub1, nsub2 and nsub (method direct)")

block <- c(1, 1, 2, 4, 4, 4)
values <- c(0.3, -1.2, 2.5, 0.7, -0.4, 1.9)
w <- c(0.5, 2, 1, 0.25, 3, 1.5)
lw <- log(w) + c(0.1, -0.2, 0, 0.3, 0, -0.1)
write_golden("bru_api_block",
             inputs = list(block = block, values = values, weights = w, log_weights = lw, n_block = 5),
             output = list(eval = fm_block_eval(block, weights = w, n_block = 5, values = values),
                           eval_rescale = fm_block_eval(block, weights = w, rescale = TRUE, n_block = 5, values = values),
                           eval_log = fm_block_eval(block, log_weights = lw, rescale = TRUE, n_block = 5, values = values),
                           lse = fm_block_logsumexp_eval(block, weights = w, n_block = 5, values = values),
                           lse_rescale = fm_block_logsumexp_eval(block, log_weights = lw, rescale = TRUE, n_block = 5,
                                                                 values = values),
                           lse_nolog = fm_block_logsumexp_eval(block, weights = w, n_block = 5, values = values,
                                                               log = FALSE),
                           weights_rescale = fm_block_weights(block, weights = w, rescale = TRUE, n_block = 5),
                           weights_log_rescale = fm_block_weights(block, log_weights = lw, rescale = TRUE, n_block = 5),
                           log_weights_rescale = fm_block_log_weights(block, weights = w, rescale = TRUE, n_block = 5),
                           matrix = golden_sparse(fm_block(block, weights = w, rescale = TRUE, n_block = 5))),
             description = "fmesher's fm_block helpers")
