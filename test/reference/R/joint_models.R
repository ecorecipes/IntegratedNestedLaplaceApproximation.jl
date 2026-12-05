## Joint models of longitudinal and time-to-event data, competing risks,
## multi-state and joint frailty models as INLAjoint builds them (Rustand et
## al. 2024, Biostatistics 25(2), 429-448; Rustand, van Niekerk, Krainski and
## Rue, "Bayesian survival and joint modeling with INLA", chapters 2-4).
## INLAjoint (GPL-3) is only run here: joint(..., run = FALSE) builds the
## model, and its inla() call (the expanded data, formula, families and
## options) is recorded as the input that the package's JointModel must
## reproduce, and run under the goldens' protocol. The data are simulated as
## in the book's examples, smaller. The goldens are INLAjoint 26.6.2's (CRAN),
## installed beside the reference INLA.
##
## Run all models, or only those named on the command line:
##   Rscript test/reference/R/joint_models.R sre_ind cv_cs
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(INLAjoint))
message("INLAjoint ", packageVersion("INLAjoint"))

## A data frame's columns, for the golden's inputs.
frame_columns <- function(df) lapply(as.list(df), function(x) if (is.factor(x)) as.character(x) else x)

## INLAjoint's inla() call: its data (each column, missing values "NA"), the
## response of each likelihood (inla.surv responses by their components),
## the formula's terms in order, the families and the options.
built_inputs <- function(M) {
    a <- M$.args
    d <- a$data
    Y <- d$Yjoint
    responses <- if (inherits(Y, "inla.surv") || !is.list(Y)) list(Y) else Y
    n <- NROW(if (inherits(responses[[1]], "inla.surv")) responses[[1]]$time else responses[[1]])
    response <- function(y) {
        if (inherits(y, "inla.surv")) {
            u <- unclass(y)
            return(list(time = u$time, lower = u$lower, upper = u$upper, event = u$event,
                        truncation = u$truncation))
        }
        y
    }
    columns <- d[vapply(d, function(x) !is.list(x) && length(x) == n, logical(1))]
    other <- d[vapply(d, function(x) !is.list(x) && length(x) != n, logical(1))]
    list(columns = columns, values = other, response = lapply(unname(responses), response),
         response_names = names(responses), E = a$E, offset = a$offset, Ntrials = a$Ntrials,
         family = a$family, control_family = a$control.family,
         control_fixed = a$control.fixed[c("mean", "prec", "mean.intercept", "prec.intercept", "remove.names")],
         term_labels = attr(terms(a$formula), "term.labels"),
         formula = paste(deparse(a$formula, width.cutoff = 500L), collapse = " "))
}

## The built model run under the protocol: INLAjoint's options, but the
## protocol's control.compute (no configurations or predictor marginals) and
## safe = FALSE; INLAjoint's safe mode would rerun the fit only if the
## Hessian of the hyperparameters' posterior were made diagonal, which the
## check below excludes.
run_built <- function(M) {
    a <- M$.args
    args <- list(formula = a$formula, family = a$family, data = a$data, E = a$E, offset = a$offset,
                 Ntrials = a$Ntrials, control.fixed = a$control.fixed, control.family = a$control.family,
                 control.predictor = a$control.predictor, control.inla = a$control.inla,
                 control.compute = list(config = FALSE, dic = TRUE, waic = TRUE, return.marginals.predictor = FALSE),
                 selection = a$selection)
    r <- do.call(golden_inla, args[!vapply(args, is.null, logical(1))])
    S <- r$misc$cov.intern
    if (nrow(S) > 1 && sum(abs(S[upper.tri(S)])) == 0 && !all(diag(S) == 1))
        stop("INLAjoint's safe mode would rerun this fit (negative eigenvalues of the Hessian)")
    r
}

joint_golden <- function(name, M, inputs, description) {
    r <- run_built(M)
    out <- golden_extract(r)
    out$marginals_random <- NULL
    out$summary_linear_predictor <- NULL
    out$summary_fitted_values <- NULL
    out$selection <- if (!is.null(r$selection)) list(names = r$selection$names, mean = golden_vec(r$selection$mean))
    write_golden(name, inputs = c(inputs, list(built = built_inputs(M))), output = out, description = description)
}

## Repeated measurements of a Gaussian marker with a random intercept and
## slope (RVKR section 4.3): n subjects measured at 0, 1, ..., 5, a binary
## treatment, the measurements after the event removed.
simulate_marker <- function(n, seed) {
    set.seed(seed)
    times <- 0:5
    Sigma <- matrix(c(1, 0.42, 0.42, 0.49), 2)
    b <- matrix(rnorm(2 * n), n) %*% chol(Sigma)
    trt <- rbinom(n, 1, 0.5)
    long <- data.frame(id = rep(1:n, each = length(times)), time = rep(times, n))
    long$trt <- trt[long$id]
    eta <- 1 + b[long$id, 1] + (-1 + b[long$id, 2]) * long$time + long$trt + 0.5 * long$trt * long$time
    long$Y <- round(rnorm(nrow(long), eta, 0.5), 4)
    list(long = long, b = b, trt = trt)
}

## Event times of hazard 0.15 t^0.5 exp(lp(i, t)) (a Weibull baseline of
## shape 1.5, so that the baseline's smoothing is identified), by inverting
## the cumulative hazard on a grid of step 0.001, censored at 5; the marker's
## later measurements dropped.
add_events <- function(m, lp) {
    n <- length(m$trt)
    grid <- seq(0, 5, by = 0.001)
    t <- vapply(1:n, function(i) {
        H <- cumsum(0.15 * sqrt(grid) * exp(lp(i, grid))) * 0.001
        k <- which(H >= -log(runif(1)))[1]
        if (is.na(k)) Inf else grid[k]
    }, numeric(1))
    surv <- data.frame(id = 1:n, eventTimes = round(pmin(t, 5), 4), eventIndic = as.numeric(t < 5), trt = m$trt)
    long <- m$long[m$long$time < surv$eventTimes[m$long$id], ]
    rownames(long) <- NULL
    list(long = long, surv = surv)
}

models <- list()

## Shared random effects, each scaled (assoc = "SRE_ind"), the default rw1
## baseline hazard on 15 intervals.
models$sre_ind <- function() {
    m <- simulate_marker(50, 20261204)
    d <- add_events(m, function(i, t) 0.5 * m$b[i, 1] + 0.3 * m$b[i, 2])
    M <- joint(formSurv = inla.surv(eventTimes, eventIndic) ~ trt, formLong = Y ~ time * trt + (1 + time | id),
               dataSurv = d$surv, dataLong = d$long, id = "id", timeVar = "time", assoc = "SRE_ind", run = FALSE)
    joint_golden("joint_sre_ind", M,
                 list(long = frame_columns(d$long), surv = frame_columns(d$surv),
                      call = paste("joint(formSurv = inla.surv(eventTimes, eventIndic) ~ trt,",
                                   "formLong = Y ~ time * trt + (1 + time | id), dataSurv, dataLong,",
                                   "id = \"id\", timeVar = \"time\", assoc = \"SRE_ind\")")),
                 "Gaussian marker (1 + time | id) and an event, shared random effects each scaled, rw1 baseline")
}

## The current value and slope of the marker (assoc = "CV_CS"), an rw2
## baseline hazard on 10 intervals.
models$cv_cs <- function() {
    m <- simulate_marker(60, 20261205)
    eta <- function(i, t) 1 + m$b[i, 1] + (-1 + m$b[i, 2]) * t + m$trt[i] + 0.5 * m$trt[i] * t
    d <- add_events(m, function(i, t) 0.4 * eta(i, t) + 0.5 * (-1 + m$b[i, 2] + 0.5 * m$trt[i]))
    M <- joint(formSurv = inla.surv(eventTimes, eventIndic) ~ trt, formLong = Y ~ time * trt + (1 + time | id),
               dataSurv = d$surv, dataLong = d$long, id = "id", timeVar = "time", assoc = "CV_CS",
               basRisk = "rw2", NbasRisk = 10, run = FALSE)
    joint_golden("joint_cv_cs", M,
                 list(long = frame_columns(d$long), surv = frame_columns(d$surv),
                      call = paste("joint(formSurv = inla.surv(eventTimes, eventIndic) ~ trt,",
                                   "formLong = Y ~ time * trt + (1 + time | id), dataSurv, dataLong,",
                                   "id = \"id\", timeVar = \"time\", assoc = \"CV_CS\", basRisk = \"rw2\", NbasRisk = 10)")),
                 "Gaussian marker and an event, current value and slope, rw2 baseline on 10 intervals")
}

## The individual deviation from the mean trajectory (assoc = "SRE") with a
## Weibull baseline: the event's likelihood split into the intervals of the
## shared term, each left-truncated.
models$sre_weibull <- function() {
    m <- simulate_marker(80, 20261206)
    d <- add_events(m, function(i, t) 0.6 * (m$b[i, 1] + m$b[i, 2] * t))
    M <- joint(formSurv = inla.surv(eventTimes, eventIndic) ~ trt, formLong = Y ~ time + trt + (1 + time | id),
               dataSurv = d$surv, dataLong = d$long, id = "id", timeVar = "time", assoc = "SRE",
               basRisk = "weibullsurv", NbasRisk = 8, run = FALSE)
    joint_golden("joint_sre_weibull", M,
                 list(long = frame_columns(d$long), surv = frame_columns(d$surv),
                      call = paste("joint(formSurv = inla.surv(eventTimes, eventIndic) ~ trt,",
                                   "formLong = Y ~ time + trt + (1 + time | id), dataSurv, dataLong,",
                                   "id = \"id\", timeVar = \"time\", assoc = \"SRE\", basRisk = \"weibullsurv\",",
                                   "NbasRisk = 8)")),
                 "Gaussian marker and an event, the deviation from the mean trajectory, Weibull baseline")
}

## Two markers (Gaussian and Poisson, correlated random intercepts) and two
## events: the first event takes both markers' current values, the second
## the first marker's random intercept (RVKR section 4.5).
models$multi <- function() {
    set.seed(20261207)
    n <- 40
    times <- 0:5
    b <- matrix(rnorm(2 * n), n) %*% chol(matrix(c(0.5, 0.15, 0.15, 0.3), 2))
    trt <- rbinom(n, 1, 0.5)
    long <- data.frame(id = rep(1:n, each = length(times)), time = rep(times, n))
    long$trt <- trt[long$id]
    eta1 <- 1 + b[long$id, 1] - 0.3 * long$time + 0.5 * long$trt
    eta2 <- 0.5 + b[long$id, 2] + 0.1 * long$time - 0.3 * long$trt
    long$Y1 <- round(rnorm(nrow(long), eta1, 0.4), 4)
    long$Y2 <- rpois(nrow(long), exp(eta2))
    t1 <- (-log(runif(n)) / (0.08 * exp(0.5 * b[, 1] + 0.4 * b[, 2])))^(1 / 1.5)
    t2 <- (-log(runif(n)) / (0.05 * exp(0.6 * b[, 1])))^(1 / 0.8)
    tt <- pmin(t1, t2, 5)
    surv <- data.frame(id = 1:n, eventTimes = round(tt, 4), eventIndic = as.numeric(t1 == tt),
                       eventIndic2 = as.numeric(t2 == tt), trt = trt)
    long <- long[long$time < surv$eventTimes[long$id], ]
    rownames(long) <- NULL
    M <- joint(formSurv = list(inla.surv(eventTimes, eventIndic) ~ -1, inla.surv(eventTimes, eventIndic2) ~ trt),
               formLong = list(Y1 ~ time + trt + (1 | id), Y2 ~ time + trt + (1 | id)),
               dataSurv = surv, dataLong = long, id = "id", timeVar = "time", corLong = TRUE,
               family = c("gaussian", "poisson"), assoc = list(c("CV", "SRE_ind"), c("CV", "")),
               NbasRisk = 8, run = FALSE)
    joint_golden("joint_multi", M,
                 list(long = frame_columns(long), surv = frame_columns(surv),
                      call = paste("joint(formSurv = list(inla.surv(eventTimes, eventIndic) ~ -1,",
                                   "inla.surv(eventTimes, eventIndic2) ~ trt), formLong = list(Y1 ~ time + trt + (1 | id),",
                                   "Y2 ~ time + trt + (1 | id)), dataSurv, dataLong, id = \"id\", timeVar = \"time\",",
                                   "corLong = TRUE, family = c(\"gaussian\", \"poisson\"),",
                                   "assoc = list(c(\"CV\", \"SRE_ind\"), c(\"CV\", \"\")), NbasRisk = 8)")),
                 "two markers with correlated random intercepts, two events, current values and a shared intercept")
}

## Competing risks: two cause-specific hazards (Weibull, shapes 1.5 and
## 0.7) fitted with rw2 baselines (RVKR section 2.8).
models$competing <- function() {
    set.seed(20261208)
    n <- 150
    trt <- rbinom(n, 1, 0.5)
    t1 <- (-log(runif(n)) / (0.5 * exp(0.5 * trt)))^(1 / 1.5)
    t2 <- (-log(runif(n)) / (0.3 * exp(-0.5 * trt)))^(1 / 0.7)
    tt <- pmin(t1, t2, 4)
    surv <- data.frame(id = 1:n, eventTimes = round(tt, 4), eventIndic1 = as.numeric(t1 == tt),
                       eventIndic2 = as.numeric(t2 == tt), trt = trt)
    M <- joint(formSurv = list(inla.surv(eventTimes, eventIndic1) ~ trt, inla.surv(eventTimes, eventIndic2) ~ trt),
               dataSurv = surv, basRisk = "rw2", run = FALSE)
    joint_golden("joint_competing", M,
                 list(surv = frame_columns(surv),
                      call = paste("joint(formSurv = list(inla.surv(eventTimes, eventIndic1) ~ trt,",
                                   "inla.surv(eventTimes, eventIndic2) ~ trt), dataSurv, basRisk = \"rw2\")")),
                 "competing risks: two cause-specific hazards, rw2 baselines")
}

## An illness-death model: three transitions, the last left-truncated at the
## time of illness, on 20 common intervals (RVKR section 2.9).
models$illness_death <- function() {
    set.seed(20261209)
    n <- 150
    trt <- rbinom(n, 1, 0.5)
    t12 <- pmin((-log(runif(n)) / (0.5 * exp(1.2 * trt)))^(1 / 1.5), 4)
    t13 <- pmin((-log(runif(n)) / (0.3 * exp(-0.2 * trt)))^(1 / 0.8), 4)
    t23 <- t12 + pmin((-log(runif(n)) / (0.1 * exp(-1.5 * trt)))^(1 / 1.3), 4)
    e12 <- as.numeric(t12 < 4 & t12 < t13)
    e13 <- as.numeric(t13 < 4 & t13 < t12)
    first <- round(pmin(t12, t13), 4)
    d1 <- data.frame(id = 1:n, eventTimes1 = first, eventIndic1 = e12, trt = trt)
    d2 <- data.frame(id = 1:n, eventTimes2 = first, eventIndic2 = e13, trt = trt)
    ill <- which(e12 == 1)
    d3 <- data.frame(id = ill, eventTimes3 = round(t23[ill], 4), eventIndic3 = as.numeric(t23[ill] < t12[ill] + 4),
                     eventStart3 = first[ill], trt = trt[ill])
    M <- joint(formSurv = list(inla.surv(eventTimes1, eventIndic1) ~ trt, inla.surv(eventTimes2, eventIndic2) ~ trt,
                               inla.surv(eventTimes3, eventIndic3, truncation = eventStart3) ~ trt),
               dataSurv = list(d1, d2, d3), cutpoints = seq(0, 8, len = 21), basRisk = "rw1", run = FALSE)
    joint_golden("joint_illness_death", M,
                 list(surv = list(frame_columns(d1), frame_columns(d2), frame_columns(d3)),
                      call = paste("joint(formSurv = list(inla.surv(eventTimes1, eventIndic1) ~ trt,",
                                   "inla.surv(eventTimes2, eventIndic2) ~ trt, inla.surv(eventTimes3, eventIndic3,",
                                   "truncation = eventStart3) ~ trt), dataSurv = list(d1, d2, d3),",
                                   "cutpoints = seq(0, 8, len = 21), basRisk = \"rw1\")")),
                 "illness-death model, three transitions, the last left-truncated, 20 common intervals")
}

## A joint frailty model: recurrent events with a frailty, shared and scaled
## in a terminal event's hazard (RVKR section 2.11).
models$frailty <- function() {
    set.seed(20261210)
    n <- 150
    trt <- rbinom(n, 1, 0.5)
    w <- rnorm(n, 0, 0.4)
    rate <- 0.2 * exp(1.2 * trt + w)
    rows <- list()
    for (i in 1:n) {
        t <- 0
        for (k in 1:3) {
            t <- t + rexp(1, rate[i])
            if (t >= 4) {
                rows[[length(rows) + 1]] <- data.frame(id = i, trt = trt[i], eventTimes = 4, eventIndic = 0)
                break
            }
            rows[[length(rows) + 1]] <- data.frame(id = i, trt = trt[i], eventTimes = round(t, 4), eventIndic = 1)
        }
    }
    recurrent <- do.call(rbind, rows)
    t2 <- (-log(runif(n)) / (0.3 * exp(-0.5 * trt + w)))^(1 / 1.5)
    terminal <- data.frame(id = 1:n, trt = trt, eventTimes2 = round(pmin(t2, 4), 4), eventIndic2 = as.numeric(t2 < 4))
    M <- joint(formSurv = list(inla.surv(eventTimes, eventIndic, subject = id) ~ trt + (1 | id),
                               inla.surv(eventTimes2, eventIndic2) ~ trt),
               dataSurv = list(recurrent, terminal), id = "id", assocSurv = TRUE, run = FALSE)
    joint_golden("joint_frailty", M,
                 list(surv = list(frame_columns(recurrent), frame_columns(terminal)),
                      call = paste("joint(formSurv = list(inla.surv(eventTimes, eventIndic, subject = id) ~ trt + (1 | id),",
                                   "inla.surv(eventTimes2, eventIndic2) ~ trt), dataSurv = list(recurrent, terminal),",
                                   "id = \"id\", assocSurv = TRUE)")),
                 "joint frailty model: recurrent events with a frailty shared and scaled in a terminal event")
}

## A two-part model of a semicontinuous marker: the probability of a
## positive value (binomial) and the positive values (log-normal), with
## correlated random intercepts (RVKR section 3.6).
models$two_part <- function() {
    set.seed(20261211)
    n <- 50
    times <- 0:5
    b <- matrix(rnorm(2 * n), n) %*% chol(matrix(c(0.6, 0.2, 0.2, 0.4), 2))
    trt <- rbinom(n, 1, 0.5)
    long <- data.frame(id = rep(1:n, each = length(times)), time = rep(times, n))
    long$trt <- trt[long$id]
    p <- plogis(0.5 + b[long$id, 1] - 0.2 * long$time + 0.4 * long$trt)
    B <- rbinom(nrow(long), 1, p)
    Y <- exp(rnorm(nrow(long), 1 + b[long$id, 2] + 0.1 * long$time - 0.3 * long$trt, 0.5))
    long$B <- B
    long$Y <- ifelse(B == 1, round(Y, 4), NA)
    M <- joint(formLong = list(B ~ time * trt + (1 | id), Y ~ time * trt + (1 | id)),
               family = c("binomial", "lognormal"), corLong = TRUE, dataLong = long, id = "id", timeVar = "time",
               run = FALSE)
    joint_golden("joint_two_part", M,
                 list(long = frame_columns(long),
                      call = paste("joint(formLong = list(B ~ time * trt + (1 | id), Y ~ time * trt + (1 | id)),",
                                   "family = c(\"binomial\", \"lognormal\"), corLong = TRUE, dataLong,",
                                   "id = \"id\", timeVar = \"time\")")),
                 "two-part model: binomial and log-normal parts with correlated random intercepts")
}

## Run as a script (Rscript); sourced (as by joint_predict.R), it only
## defines the models.
if (sys.nframe() == 0L) {
    selected <- commandArgs(trailingOnly = TRUE)
    if (length(selected) == 0) selected <- names(models)
    for (name in selected) {
        message("== ", name)
        models[[name]]()
    }
}
