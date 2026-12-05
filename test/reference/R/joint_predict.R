## Predictions of survival models for scenarios (INLAjoint's predict; RVKR
## sections 2.3, 2.8, 2.9 and 2.11). INLAjoint (GPL-3) is only run here: the
## models of joint_models.R are fitted by INLAjoint (joint.run of the built
## model, with the goldens' protocol's options), and predict() is run twice
## with different seeds for the untreated and the treated; the goldens record
## the new data, the options and both runs' summaries, against which the
## package's predict() is compared within Monte Carlo error (the runs'
## differences measure it). Its predictions for subjects with measurements
## are checked against the model's own posterior instead
## (test/frontend/test_joint_models.jl): INLAjoint's draws of a new subject's
## random effects are not conditioned on the draws of the fixed effects.
##
## Run all cases, or only those named on the command line:
##   Rscript test/reference/R/joint_predict.R competing frailty
source(file.path("test", "reference", "R", "joint_models.R"))

## joint_models.R's models, built but not written.
joint_golden <- function(name, M, inputs, description) M

## INLAjoint's fit of a built model, with the protocol's control.compute
## (no internal optimisation) and without safe mode's rerun (excluded below).
fit_built <- function(M) {
    M$.args$control.compute$internal.opt <- FALSE
    M$.args$num.threads <- "1:1"
    M$.args$safe <- FALSE
    fit <- joint.run(M, silentMode = TRUE)
    S <- fit$misc$cov.intern
    if (nrow(S) > 1 && sum(abs(S[upper.tri(S)])) == 0 && !all(diag(S) == 1))
        stop("INLAjoint's safe mode would rerun this fit (negative eigenvalues of the Hessian)")
    fit
}

cases <- list(
    competing = list(model = "competing", newdata = data.frame(id = 1:2, trt = 0:1),
                     options = list(horizon = 4, survival = TRUE, CIF = TRUE, id = "id"),
                     description = "competing risks, rw2 baselines: hazards, survival and cumulative incidences of the untreated and the treated"),
    illness_death = list(model = "illness_death", newdata = data.frame(id = 1:2, trt = 0:1),
                         options = list(horizon = 4, survival = TRUE, id = "id"),
                         description = "illness-death model: the transitions' hazards and survival of the untreated and the treated"),
    frailty = list(model = "frailty", newdata = data.frame(id = 1:2, trt = 0:1),
                   options = list(horizon = 4, survival = TRUE, id = "id"),
                   description = "joint frailty model: the recurrent and terminal events' hazards and survival of the untreated and the treated, each a new frailty group")
)

predict_case <- function(name, case, seeds = c(1, 2)) {
    message("== ", name)
    M <- models[[case$model]]()
    fit <- fit_built(M)
    ## The inla program now and then crashes (a segmentation fault) on one of
    ## INLAjoint's prediction models, with TAUCS more often than with the band
    ## solver: the band solver, and the same seed again after a crash.
    INLA::inla.setOption(smtp = "band")
    on.exit(INLA::inla.setOption(smtp = "taucs"))
    runs <- lapply(seeds, function(seed) {
        for (attempt in 1:5) {
            set.seed(seed)
            P <- tryCatch(do.call(predict, c(list(fit, case$newdata), case$options, list(silentMode = TRUE))),
                          error = function(e) { message("predict failed (", conditionMessage(e), "), again"); NULL })
            if (!is.null(P)) break
        }
        if (is.null(P)) stop("predict failed five times")
        list(seed = seed, PredL = if (!is.null(P$PredL)) frame_columns(P$PredL),
             PredS = if (!is.null(P$PredS)) frame_columns(P$PredS))
    })
    write_golden(paste0("joint_predict_", name),
                 inputs = list(model = paste0("joint_", case$model), newdata = frame_columns(case$newdata),
                               options = case$options,
                               samples = list(NsampleHY = 20, NsampleFE = 20, NsampleRE = 50, NtimePoints = 50)),
                 output = list(runs = runs), description = case$description)
}

selected <- commandArgs(trailingOnly = TRUE)
if (length(selected) == 0) selected <- names(cases)
for (name in selected) predict_case(name, cases[[name]])
