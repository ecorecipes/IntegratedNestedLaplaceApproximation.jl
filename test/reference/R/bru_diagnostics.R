## inlabru's diagnostics: bru_timings, deltaIC, group-CPO by observation
## model (bru_obs(control.gcpo = ...), bru_block_gcpo, bru_gcpo_table) and the
## point-process criteria lgcp_IC and delta_IC.
##   bru_diagnostics_ic:   two Poisson fits with DIC and WAIC (a non-linear
##                         predictor with an rw1 field, and a linear one): the
##                         first one's bru_timings tasks and iterations, and
##                         deltaIC by DIC, by WAIC and by both;
##   bru_diagnostics_gcpo: a Gaussian and a Poisson observation model, each
##                         with control.gcpo (num.level.sets = 2, the second
##                         with friends), bru_block_gcpo by observation model;
##   bru_diagnostics_lgcp: 1-D LGCPs with four sampler blocks and points by
##                         block, control.gcpo with type.cv = "joint": an
##                         intercept-only fit, uncompressed and compressed
##                         (bru_compress_cp), and one with a linear effect;
##                         bru_block_gcpo, bru_gcpo_table, and lgcp_IC of both
##                         models (2000 samples) with delta_IC.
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

criteria <- list(dic = TRUE, waic = TRUE)
ic_options <- modifyList(bru_golden_options, list(control.compute = criteria))

## Information criteria and timings.
set.seed(20270701)
d <- data.frame(x = round(rnorm(50), 4), t = rep(1:10, 5))
field <- cumsum(rnorm(10, sd = 0.3))
d$y <- rpois(50, exp(0.5 + exp(-0.2) * d$x + field[d$t]))
fit1 <- bru(~ Intercept(1) + beta(1) + field(t, model = "rw1"),
            bru_obs(y ~ Intercept + exp(beta) * x + field, family = "poisson", data = d), options = ic_options)
fit2 <- bru(~ Intercept(1) + x, bru_obs(y ~ ., family = "poisson", data = d), options = ic_options)
timings <- bru_timings(fit1)
by_waic <- suppressWarnings(deltaIC(fit1, fit2, criterion = "WAIC"))
both <- suppressWarnings(deltaIC(fit1, fit2, criterion = c("DIC", "WAIC")))
write_golden("bru_diagnostics_ic",
             inputs = list(data = as.list(d)),
             output = list(fit1 = bru_extract(fit1), fit2 = bru_extract(fit2),
                           timings = list(task = timings$Task, iteration = timings$Iteration),
                           dic = golden_df(deltaIC(fit1, fit2)), waic = golden_df(by_waic),
                           both = golden_df(both)),
             description = "inlabru: bru_timings and deltaIC of a non-linear and a linear Poisson fit")

## Group-CPO by observation model.
set.seed(20270702)
da <- data.frame(x = round(rnorm(30), 4), g = rep(1:6, 5))
da$y <- round(1 + 0.5 * da$x + 0.5 * rnorm(6)[da$g] + rnorm(30, sd = 0.3), 4)
db <- data.frame(x = round(rnorm(20), 4))
db$z <- rpois(20, exp(0.2 + 0.5 * db$x))
friends_b <- lapply(1:20, function(i) c(i, i %% 20 + 1))
obs_a <- bru_obs(y ~ ., family = "gaussian", data = da, tag = "A",
                 control.gcpo = list(enable = TRUE, num.level.sets = 2))
obs_b <- bru_obs(z ~ Intercept + x, family = "poisson", data = db, tag = "B",
                 control.gcpo = list(enable = TRUE, num.level.sets = 2, friends = friends_b))
fit <- bru(~ Intercept(1) + x + grp(g, model = "iid"), obs_a, obs_b, options = bru_golden_options)
block <- bru_block_gcpo(fit)
write_golden("bru_diagnostics_gcpo",
             inputs = list(data_a = as.list(da), data_b = as.list(db), friends_b = friends_b),
             output = c(bru_extract(fit),
                        list(gcpo_groups = lapply(fit$gcpo$groups, function(g) golden_vec(g$idx)),
                             block_names = names(block$blocks),
                             block_a = golden_vec(block$blocks$A), block_b = golden_vec(block$blocks$B),
                             gcpo_a = golden_vec(block$gcpo$A), gcpo_b = golden_vec(block$gcpo$B))),
             description = "inlabru: control.gcpo in each of two observation models (Gaussian, Poisson with friends)")

## Block GCPO of LGCPs, and the point-process criteria.
set.seed(20270703)
lambda <- function(x) exp(1 + 0.25 * x - 0.03 * x^2)
cand <- runif(rpois(1, 50), 0, 10)
x <- round(sort(cand[runif(length(cand)) < lambda(cand) / 5]), 3)
mesh1 <- fm_mesh_1d(seq(0, 10, by = 1))
cuts <- c(0, 2.5, 5, 7.5, 10)
samplers <- cbind(cuts[-5], cuts[-1])
pts <- data.frame(x = x, .block = findInterval(x, cuts, rightmost.closed = TRUE))
gcpo_options <- list(enable = TRUE, type.cv = "joint")
lgcp_fit <- function(components, compress = FALSE) {
    lgcp(components, data = pts, formula = x ~ ., domain = list(x = mesh1), samplers = list(x = samplers),
         control.gcpo = gcpo_options,
         options = modifyList(ic_options, list(bru_compress_cp = compress)))
}
fit_a <- lgcp_fit(~ Intercept(1))
fit_ac <- lgcp_fit(~ Intercept(1), compress = TRUE)
fit_b <- lgcp_fit(~ Intercept(1) + beta(x, model = "linear"))
block_a <- bru_block_gcpo(fit_a)
table_ab <- bru_gcpo_table(A = fit_a, B = fit_b)
ic_a <- lgcp_IC(fit_a, pts, Intercept, domain = list(x = mesh1), samplers = list(x = samplers), n.samples = 2000L)
ic_b <- lgcp_IC(fit_b, pts, Intercept + beta, domain = list(x = mesh1), samplers = list(x = samplers),
                n.samples = 2000L)
delta <- delta_IC(rbind(cbind(ic_a, Model = "A"), cbind(ic_b, Model = "B")))
write_golden("bru_diagnostics_lgcp",
             inputs = list(x = golden_vec(x), block = golden_vec(pts$.block), knots = golden_vec(mesh1$loc),
                           samplers = golden_matrix(samplers)),
             output = list(fit_a = bru_extract(fit_a), fit_ac = bru_extract(fit_ac), fit_b = bru_extract(fit_b),
                           gcpo_a = golden_vec(fit_a$gcpo$gcpo), gcpo_ac = golden_vec(fit_ac$gcpo$gcpo),
                           gcpo_b = golden_vec(fit_b$gcpo$gcpo),
                           block_a = golden_vec(block_a$blocks[[1]]), block_gcpo_a = golden_vec(block_a$gcpo),
                           block_ac = golden_vec(bru_block_gcpo(fit_ac)$gcpo),
                           table = golden_df(table_ab),
                           ic_a = golden_df(as.data.frame(ic_a)), ic_b = golden_df(as.data.frame(ic_b)),
                           delta = golden_df(as.data.frame(delta))),
             description = "inlabru: block GCPO of 1-D LGCPs (four sampler blocks), bru_gcpo_table, lgcp_IC and delta_IC")
