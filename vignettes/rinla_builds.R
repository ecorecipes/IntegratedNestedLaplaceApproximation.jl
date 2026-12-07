## R-INLA's builds for the R vignettes.
##
## The vignettes fit their models with R-INLA as installed (the official
## build). Their section "Official and forked R-INLA" refits the same models
## with the forked build, which carries the fixes of the R-INLA bugs that
## IntegratedNestedLaplaceApproximation.jl fixes
## (https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
## in a child R process (callr), so that the two builds never share a session.
## Two environment variables locate the forked build:
##
##   INLA_FORK_LIB   the R library holding the forked INLA package (and the
##                   forked fmesher and inlabru, if a vignette uses them);
##                   several libraries are separated as in R_LIBS.
##   INLA_FORK_CALL  the forked inla program (its inla.run), unless it is
##                   installed in the library, as INLA/bin/<version>/bin/inla.run.
##
## Without them the section is skipped. Nothing here prints a path.

## This file, for the child process to source.
rinla_builds_file <- local({
    file <- NULL
    for (i in rev(seq_len(sys.nframe()))) {
        file <- sys.frame(i)$ofile
        if (!is.null(file)) break
    }
    if (is.null(file)) NA_character_ else normalizePath(file)
})

## The forked build: its libraries, its program, and whether both exist.
rinla_fork <- function() {
    libs <- strsplit(Sys.getenv("INLA_FORK_LIB"), .Platform$path.sep, fixed = TRUE)[[1]]
    libs <- libs[nzchar(libs) & dir.exists(libs)]
    has_inla <- any(file.exists(file.path(libs, "INLA", "DESCRIPTION")))
    call <- Sys.getenv("INLA_FORK_CALL")
    if (!nzchar(call) && has_inla) {
        call <- c(Sys.glob(file.path(libs, "INLA", "bin", "*", "bin", "inla.run")), "")[1]
    }
    available <- has_inla && nzchar(call) && file.exists(call)
    list(available = available, libs = normalizePath(libs),
         call = if (available) normalizePath(call) else "")
}

rinla_fork_available <- function() rinla_fork()$available

## The build in this session: R-INLA's version, its program's build tag (from
## the BUILDINFO file beside the program, if there is one) and the versions
## of fmesher and inlabru.
rinla_build <- function() {
    program <- Sys.getenv("INLA_CALL")
    if (!nzchar(program)) program <- c(INLA::inla.getOption("inla.call"), "")[1]
    if (!nzchar(program)) {
        program <- tryCatch(utils::getFromNamespace("inla.binary.path", "INLA")(check = FALSE),
                            error = function(e) "")
        program <- c(program, "")[1]
    }
    tag <- NA_character_
    info <- if (nzchar(program)) file.path(dirname(dirname(program)), "BUILDINFO") else ""
    if (nzchar(info) && file.exists(info)) {
        lines <- readLines(info, warn = FALSE)
        built <- sub("^build tag:[[:space:]]*", "", grep("^build tag:", lines, value = TRUE))
        flag <- regmatches(lines, regexpr("INLA_TAG='\"[^\"]+\"'", lines))
        tag <- if (length(built)) built[1] else if (length(flag)) sub("INLA_TAG='\"([^\"]+)\"'", "\\1", flag[1]) else tag
    }
    ## A package's version, or the line naming its build in BUILDS.txt beside
    ## it, as the scripts that build the forks write one.
    version <- function(pkg) {
        path <- system.file(package = pkg)
        if (!nzchar(path)) return(NA_character_)
        builds <- file.path(dirname(path), "BUILDS.txt")
        line <- if (file.exists(builds)) grep(paste0("^", pkg, " "), readLines(builds, warn = FALSE), value = TRUE)
        if (length(line)) trimws(sub(paste0("^", pkg, " +"), "", line[1])) else as.character(utils::packageVersion(pkg))
    }
    list(INLA = version("INLA"), program = tag, fmesher = version("fmesher"), inlabru = version("inlabru"))
}

## Calls fun(...) in a child R process with the forked build, with this
## session's R-INLA options (`options`), and returns its value.
with_rinla_fork <- function(fun, ..., options = c("num.threads", "smtp", "internal.opt", "safe")) {
    fork <- rinla_fork()
    if (!fork$available) stop("the forked R-INLA build is not available: set INLA_FORK_LIB")
    opts <- INLA::inla.getOption(options)
    if (!is.list(opts)) opts <- stats::setNames(list(opts), options)
    callr::r(function(helpers, opts, fun, args) {
        suppressPackageStartupMessages(library(INLA))
        do.call(INLA::inla.setOption, opts)
        source(helpers)
        do.call(fun, args)
    }, args = list(helpers = rinla_builds_file, opts = opts, fun = fun, args = list(...)),
    libpath = c(fork$libs, .libPaths()),
    env = c(callr::rcmd_safe_env(), INLA_CALL = fork$call))
}

## What the comparisons need of a fit: the summaries of the fixed effects and
## the hyperparameters, the log marginal likelihood, and DIC and WAIC. The
## tables' columns are arrays even with one row (I() keeps them from being
## unboxed).
rinla_summary <- function(fit) {
    table <- function(s) {
        if (is.null(s) || nrow(s) == 0) return(NULL)
        list(name = I(rownames(s)), mean = I(s$mean), sd = I(s$sd), q025 = I(s$`0.025quant`),
             q50 = I(s$`0.5quant`), q975 = I(s$`0.975quant`))
    }
    list(fixed = table(fit$summary.fixed), hyperpar = table(fit$summary.hyperpar),
         mlik = list(integration = unname(fit$mlik[1, 1]), gaussian = unname(fit$mlik[2, 1])),
         dic = if (!is.null(fit$dic)) fit$dic$dic, waic = if (!is.null(fit$waic)) fit$waic$waic)
}

## Writes results_<build>.json ("official" or "fixes") beside the R vignette:
## the build and the summaries of the fits (a named list), for the Julia
## vignette's comparison.
write_rinla_results <- function(fits, build = c("official", "fixes"), info = rinla_build()) {
    build <- match.arg(build)
    results <- list(build = info, fits = lapply(fits, rinla_summary))
    jsonlite::write_json(results, paste0("results_", build, ".json"), auto_unbox = TRUE, digits = I(17),
                         pretty = TRUE, null = "null", na = "null")
}
