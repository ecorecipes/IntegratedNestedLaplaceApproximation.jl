## Runs one inlabru golden model (diagnosis/R/<case>.R, or BRU_SCRIPT) with
## every INLA::inla() call recorded in <dir>/<case>-capture.json: its stack
## (control.predictor$A, offset, response, effects, links), controls
## (control.mode, control.inla) and results (mode, opt.directions, mlik,
## predictor sds, summaries' sds), as hex floats; inlabru's linearisation
## points; one INLA_DIAG_TRACE file per run (trace-<k>.txt, with the trace
## build); and the golden itself in INLA_GOLDEN_DIR.
##   BRU_CASE=<case> BRU_CAPTURE_DIR=<dir> INLA_GOLDEN_DIR=<dir> \
##     INLA_REFERENCE_BINARY=<trace inla.run> Rscript .../bru_stack/capture.R
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(inlabru))
case <- Sys.getenv("BRU_CASE")
dir <- Sys.getenv("BRU_CAPTURE_DIR")
hex <- function(x) if (is.null(x)) NULL else sprintf("%a", as.numeric(x))
sparse_hex <- function(m) {
    t <- as(as(m, "generalMatrix"), "TsparseMatrix")
    list(nrow = nrow(t), ncol = ncol(t), i = t@i + 1L, j = t@j + 1L, x = hex(t@x))
}
cap <- new.env()
cap$calls <- list()
Sys.setenv(INLA_DIAG_TRACE = file.path(dir, "trace-1.txt"))
trace("inla", where = asNamespace("INLA"), print = FALSE, exit = quote({
    r <- returnValue()
    a <- r$.args
    k <- length(.GlobalEnv$cap$calls) + 1L
    eff <- a$data[setdiff(names(a$data), c("BRU.response", "BRU.offset", "BRU.E", "BRU.Ntrials", "BRU.weights",
                                           "BRU.scale", "BRU.link"))]
    eff <- eff[vapply(eff, is.numeric, TRUE)]
    lp <- r$summary.linear.predictor
    .GlobalEnv$cap$calls[[k]] <- list(
        pA = sparse_hex(a$control.predictor$A),
        offset = hex(a$offset), response = hex(unlist(a$data$BRU.response)),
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
        fixed_sd = hex(r$summary.fixed$sd), fixed_names = rownames(r$summary.fixed),
        random_sd = lapply(r$summary.random, function(s) hex(s$sd)),
        hyper_sd_internal = hex(r$internal.summary.hyperpar$sd))
    Sys.setenv(INLA_DIAG_TRACE = file.path(Sys.getenv("BRU_CAPTURE_DIR"), sprintf("trace-%d.txt", k + 1L)))
}))
src <- Sys.getenv("BRU_SCRIPT", file.path("test", "reference", "build_inla", "diagnosis", "R", paste0(case, ".R")))
exprs <- parse(src)
## the model script without its first source() (golden_io is loaded above)
for (e in exprs[-1]) eval(e, envir = .GlobalEnv)
st <- lapply(fit$bru_iinla$states, function(s) lapply(s, hex))
jsonlite::write_json(list(calls = cap$calls, states = st), file.path(dir, paste0(case, "-capture.json")),
                     auto_unbox = TRUE, null = "null", digits = NA, pretty = FALSE)
message("captured ", length(cap$calls), " inla() calls")
