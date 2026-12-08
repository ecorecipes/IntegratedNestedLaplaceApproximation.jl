## Times one model with R-INLA in this (fresh) R process, and appends its
## timings to results/timings.csv and its estimates to results/fits.csv.
##
##   Rscript --vanilla benchmark/run_r.R <setting> <model> [reps]
##
## setting a: the vignettes' parity settings, num.threads = "1:1",
##            smtp = "taucs", internal.opt = FALSE;
## setting b: R-INLA's defaults (all threads, internal.opt = TRUE) but
##            smtp = "taucs".
## R-INLA comes from the library path (R_LIBS), its program from INLA_CALL if
## that is set. The fit is timed with system.time(...)["elapsed"]: R-INLA's
## writing of its input files, the launch of its program and the reading of
## its results included. One fit warms up (`first_s`, which also gives the
## time to the first fit with `load_s`, library(INLA)); then `reps` fits are
## timed.
args <- commandArgs(trailingOnly = TRUE)
setting <- args[1]
model <- args[2]
reps <- if (length(args) >= 3) as.integer(args[3]) else 5L
stopifnot(setting %in% c("a", "b"))

here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])))
source(file.path(here, "common.R"))

load_before <- loadavg()
load_s <- system.time(suppressPackageStartupMessages(library(INLA)))[["elapsed"]]
if (nzchar(Sys.getenv("INLA_CALL"))) inla.setOption(inla.call = Sys.getenv("INLA_CALL"))
if (setting == "a") {
    inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
} else {
    inla.setOption(smtp = "taucs")
}
suppressPackageStartupMessages(library(fmesher))
source(file.path(here, "models.R"))

setup <- models[[model]]()
first_s <- system.time(fit <- setup$fit())[["elapsed"]]
times <- numeric(reps)
cpu <- matrix(NA_real_, reps, 3)
for (r in seq_len(reps)) {
    invisible(gc())
    times[r] <- system.time(fit <- setup$fit())[["elapsed"]]
    cpu[r, ] <- fit$cpu.used[c("Pre", "Running", "Post")]
}
load_after <- loadavg()

date <- format(Sys.time(), "%Y-%m-%dT%H:%M:%S")
threads <- fit$.args$num.threads
if (is.null(threads)) threads <- inla.getOption("num.threads")
append_timing(engine = "R-INLA", setting = setting, threads = threads, model = model, n = setup$n,
              latent = sum(vapply(fit$summary.random, nrow, 0L)) + nrow(fit$summary.fixed),
              nhyper = nrow(fit$summary.hyperpar), load_s = load_s, first_s = first_s, times = times,
              mlik = fit$mlik[1, 1], cpu = apply(cpu, 2, median), load_before = load_before,
              load_after = load_after, date = date)
append_fits(engine = "R-INLA", setting = setting, threads = threads, model = model, fit = fit, date = date)
cat(sprintf("R-INLA (%s) %-15s median %.3f s (%s), first %.3f s, load %.3f s; load %.1f -> %.1f\n", setting, model,
            median(times), paste(sprintf("%.3f", times), collapse = " "), first_s, load_s, load_before, load_after))
