## Helpers of run_r.R: the load average, and rows of results/timings.csv and
## results/fits.csv (whose columns run_julia.jl writes too).
results_dir <- Sys.getenv("BENCHMARK_RESULTS", file.path(here, "results"))
dir.create(results_dir, showWarnings = FALSE)

## The 1-minute load average.
loadavg <- function() {
    if (file.exists("/proc/loadavg")) return(as.numeric(strsplit(readLines("/proc/loadavg"), " ")[[1]][1]))
    out <- tryCatch(system2("sysctl", c("-n", "vm.loadavg"), stdout = TRUE), error = function(e) "")
    as.numeric(regmatches(out, regexpr("[0-9]+[.,][0-9]+", out)))
}

append_row <- function(row, file) {
    path <- file.path(results_dir, file)
    write.table(row, path, append = file.exists(path), sep = ",", row.names = FALSE, col.names = !file.exists(path),
                qmethod = "double")
}

append_timing <- function(engine, setting, threads, model, n, latent, nhyper, load_s, first_s, times, mlik, cpu,
                          load_before, load_after, date) {
    append_row(data.frame(date = date, engine = engine, setting = setting,
                          threads = threads, model = model, n = n, latent = latent, nhyper = nhyper,
                          load_s = load_s, first_s = first_s, median_s = median(times), min_s = min(times),
                          max_s = max(times), reps = length(times),
                          times = paste(sprintf("%.4f", times), collapse = ";"), mlik = mlik,
                          cpu_pre = cpu[1], cpu_running = cpu[2], cpu_post = cpu[3], alloc_mb = NA, gc_frac = NA,
                          load_before = load_before, load_after = load_after),
               "timings.csv")
}

## The fixed effects' and the hyperparameters' posterior means and sds, and
## the marginal likelihood, for the engines' sanity check.
append_fits <- function(engine, setting, threads, model, fit, date) {
    part <- function(kind, table) {
        data.frame(date = date, engine = engine, setting = setting, threads = threads, model = model, kind = kind,
                   name = rownames(table), mean = table[, "mean"], sd = table[, "sd"])
    }
    rows <- rbind(part("fixed", fit$summary.fixed), part("hyper", fit$summary.hyperpar),
                  data.frame(date = date, engine = engine, setting = setting, threads = threads, model = model,
                             kind = "mlik", name = "log marginal likelihood", mean = fit$mlik[1, 1], sd = NA))
    append_row(rows, "fits.csv")
}
