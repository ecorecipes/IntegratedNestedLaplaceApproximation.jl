## capture.R with more of each inla() call and each bru() fit: every
## INLA::inla() call's stack and likelihood inputs (control.predictor$A,
## offset, response, E, Ntrials, weights, scale, link, family, effects),
## controls and results, as hex floats; and for each bru() fit (lgcp() included)
## the range of its inla() calls, its linearisation states and the matrices of
## its SPDE components (param.inla's M0, M1, M2, B0, B1, B2, BLC). One
## INLA_DIAG_TRACE file per inla() call (trace-<k>.txt, with the trace build).
##   BRU_SCRIPT=<golden script> BRU_CAPTURE_DIR=<dir> INLA_GOLDEN_DIR=<dir> \
##     INLA_REFERENCE_BINARY=<inla.run> Rscript capture2.R
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(inlabru))
dir <- Sys.getenv("BRU_CAPTURE_DIR")
name <- Sys.getenv("BRU_CAPTURE_NAME", "capture")
hex <- function(x) if (is.null(x)) NULL else sprintf("%a", as.numeric(x))
sparse_hex <- function(m) {
    t <- as(as(m, "generalMatrix"), "TsparseMatrix")
    list(nrow = nrow(t), ncol = ncol(t), i = t@i + 1L, j = t@j + 1L, x = hex(t@x))
}
cap <- new.env()
cap$calls <- list()
cap$fits <- list()
Sys.setenv(INLA_DIAG_TRACE = file.path(dir, "trace-1.txt"))
trace("inla", where = asNamespace("INLA"), print = FALSE, exit = quote({
    r <- returnValue()
    a <- r$.args
    k <- length(.GlobalEnv$cap$calls) + 1L
    eff <- a$data[setdiff(names(a$data), c("BRU.response", "BRU.offset", "BRU.E", "BRU.Ntrials", "BRU.weights",
                                           "BRU.scale", "BRU.link"))]
    eff <- eff[vapply(eff, is.numeric, TRUE)]
    lp <- r$summary.linear.predictor
    num <- function(v) if (is.null(v) || !is.numeric(v)) NULL else hex(v)
    .GlobalEnv$cap$calls[[k]] <- list(
        pA = sparse_hex(a$control.predictor$A),
        offset = num(a$offset), response = hex(unlist(a$data$BRU.response)),
        E = num(a$E), Ntrials = num(a$Ntrials), weights = num(a$weights), scale = num(a$scale),
        response_ncol = NCOL(as.data.frame(a$data$BRU.response)), link = a$control.predictor$link,
        family = a$family,
        effects = lapply(eff, function(v) hex(v)),
        control_mode = list(theta = hex(a$control.mode$theta), x = hex(a$control.mode$x),
                            restart = a$control.mode$restart),
        control_inla = list(h = hex(a$control.inla$h), tolerance = hex(a$control.inla$tolerance),
                            stencil = a$control.inla$stencil, strategy = a$control.inla$strategy,
                            int.strategy = a$control.inla$int.strategy,
                            optimise.strategy = a$control.inla$optimise.strategy,
                            step.factor = hex(a$control.inla$step.factor),
                            tolerance.step = hex(a$control.inla$tolerance.step),
                            use.directions = if (is.null(a$control.inla$use.directions)) NULL else
                                hex(a$control.inla$use.directions)),
        mode = list(theta = hex(r$mode$theta), x = hex(r$mode$x), tags = r$mode$theta.tags),
        opt_directions = if (is.null(r$misc$opt.directions)) NULL else hex(r$misc$opt.directions),
        mlik = hex(r$mlik), lp_rownames = rownames(lp), lp_sd = hex(lp$sd), lp_mean = hex(lp$mean),
        contents = r$misc$configs$contents,
        fixed_sd = hex(r$summary.fixed$sd), fixed_mean = hex(r$summary.fixed$mean),
        fixed_names = rownames(r$summary.fixed),
        random_sd = lapply(r$summary.random, function(s) hex(s$sd)),
        random_mean = lapply(r$summary.random, function(s) hex(s$mean)),
        hyper_mean_internal = hex(r$internal.summary.hyperpar$mean),
        hyper_sd_internal = hex(r$internal.summary.hyperpar$sd))
    Sys.setenv(INLA_DIAG_TRACE = file.path(Sys.getenv("BRU_CAPTURE_DIR"), sprintf("trace-%d.txt", k + 1L)))
}))
bru_exit <- quote({
    fit <- returnValue()
    nf <- length(.GlobalEnv$cap$fits)
    if (nf > 0 && .GlobalEnv$cap$fits[[nf]]$last_call == length(.GlobalEnv$cap$calls)) return(invisible())
    spde <- list()
    for (lab in names(fit$bru_info$model$effects)) {
        m <- fit$bru_info$model$effects[[lab]]$main$model
        if (inherits(m, "inla.spde")) {
            p <- m$param.inla
            spde[[lab]] <- lapply(p[intersect(c("M0", "M1", "M2", "B0", "B1", "B2", "BLC"), names(p))],
                                  function(x) if (inherits(x, "Matrix") || is.matrix(x)) sparse_hex(x) else hex(x))
        }
    }
    .GlobalEnv$cap$fits[[length(.GlobalEnv$cap$fits) + 1L]] <- list(
        last_call = length(.GlobalEnv$cap$calls),
        states = lapply(fit$bru_iinla$states, function(s) lapply(s, hex)),
        spde = spde)
})
## bru() inside inlabru (lgcp()) and as the scripts call it
trace("bru", where = asNamespace("inlabru"), print = FALSE, exit = bru_exit)
trace("bru", where = as.environment("package:inlabru"), print = FALSE, exit = bru_exit)
src <- Sys.getenv("BRU_SCRIPT")
exprs <- parse(src)
## the script without its first source() (golden_io is loaded above)
for (e in exprs[-1]) eval(e, envir = .GlobalEnv)
jsonlite::write_json(list(calls = cap$calls, fits = cap$fits), file.path(dir, paste0(name, ".json")),
                     auto_unbox = TRUE, null = "null", digits = NA, pretty = FALSE)
message("captured ", length(cap$calls), " inla() calls in ", length(cap$fits), " fits")
