## Shared by the R companion vignettes (sourced from <vignette>/R/): R-INLA
## under the parity protocol, and the export of results to
## results_<reference>.json for the Julia vignette.
if (nzchar(Sys.getenv("INLA_REFERENCE_SETUP"))) source(Sys.getenv("INLA_REFERENCE_SETUP"))
suppressPackageStartupMessages({
    library(INLA)
    library(jsonlite)
})

## The R-INLA, fmesher and inlabru that the companion runs, VIGNETTE_REFERENCE:
## "official" (the default: the packages and inla program on the library
## path, which users have) or "fixes" (the builds with the fixes of the bugs
## that the package fixes, which INLACompat follows; see
## test/reference/README.md): R-INLA's program Version_26.11.21-fixes beside
## the setup script's official one, with its R package from INLA_FIXES_RLIB
## (the reference directory's Rlib-fixes), and fmesher and inlabru from
## FMESHER_FIXES_RLIB (Rlib-fmesher-fixes). The results go to
## results_<reference>.json.
vignette_reference <- Sys.getenv("VIGNETTE_REFERENCE", "official")
vignette_builds <- local({
    call <- inla.getOption("inla.call")
    bundle <- dirname(dirname(call))
    if (vignette_reference == "fixes") {
        reference_dir <- dirname(dirname(bundle))
        bundle <- file.path(dirname(bundle), "Version_26.11.21-fixes")
        call <- file.path(bundle, "bin", "inla.run")
        inla_lib <- Sys.getenv("INLA_FIXES_RLIB", file.path(reference_dir, "Rlib-fixes"))
        fmesher_lib <- Sys.getenv("FMESHER_FIXES_RLIB", file.path(reference_dir, "Rlib-fmesher-fixes"))
        if (!file.exists(call)) stop("no inla.run at ", call)
        for (lib in c(file.path(inla_lib, "INLA"), file.path(fmesher_lib, c("fmesher", "inlabru")))) {
            if (!file.exists(file.path(lib, "DESCRIPTION"))) stop("no package at ", lib)
        }
        ## INLA imports fmesher: unload both, and load INLA again over the
        ## fixed fmesher.
        for (pkg in c("inlabru", "INLA", "fmesher")) {
            if (pkg %in% loadedNamespaces()) unloadNamespace(pkg)
        }
        .libPaths(c(inla_lib, fmesher_lib, .libPaths()))
        suppressPackageStartupMessages(library(INLA))
        inla.setOption(inla.call = normalizePath(call))
    } else if (vignette_reference != "official") {
        stop("VIGNETTE_REFERENCE is \"official\" or \"fixes\", not ", vignette_reference)
    }
    ## The builds as results_<reference>.json records them: the inla
    ## program's build tag (its BUILDINFO, if it has one) and the lines of
    ## BUILDS.txt beside fmesher and inlabru, or their versions.
    buildinfo <- file.path(bundle, "BUILDINFO")
    tag <- if (file.exists(buildinfo)) grep("^build tag:", readLines(buildinfo), value = TRUE) else character()
    package_build <- function(pkg) {
        path <- find.package(pkg, quiet = TRUE)
        if (length(path) == 0) return(NA_character_)
        builds <- file.path(dirname(path), "BUILDS.txt")
        line <- if (file.exists(builds)) grep(paste0("^", pkg, " "), readLines(builds), value = TRUE) else character()
        if (length(line) > 0) trimws(sub(paste0("^", pkg, " +"), "", line[1])) else as.character(packageVersion(pkg))
    }
    list(inla_program = if (length(tag) > 0) trimws(sub("^build tag:", "", tag[1])) else basename(bundle),
         fmesher = package_build("fmesher"), inlabru = package_build("inlabru"))
})
message("R-INLA, fmesher and inlabru: ", vignette_reference, " (inla program ", vignette_builds$inla_program, ")")

## One thread, the TAUCS sparse solver and no internal re-optimisation make
## R-INLA's results repeatable from run to run (to about 1e-8). Each inla()
## call also passes control.inla = list(cmin = 0): the default, -Inf,
## behaves differently on macOS and Linux.
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE, safe = FALSE)

## With the constant clock of test/reference/deterministic built, R-INLA's
## runs are also bitwise repeatable (its start-up tuning by timing takes the
## same branch every time); see test/reference/README.md.
vignette_deterministic <- local({
    dir <- file.path("..", "..", "..", "test", "reference", "deterministic")
    if (!file.exists(file.path(dir, "use_deterministic.R"))) return(FALSE)
    source(file.path(dir, "use_deterministic.R"), local = TRUE)
    deterministic <- use_deterministic_inla(dir)
    if (deterministic) message("deterministic R-INLA runs")
    deterministic
})

## A summary data frame as named columns, with its row names as `name`.
columns <- function(df) c(list(name = rownames(df)), as.list(df))

## Scalars, written as JSON numbers rather than arrays.
scalars <- function(x) lapply(x, function(v) unbox(unname(v)))

## The parts of an inla() result that the Julia vignettes compare.
inla_results <- function(fit) {
    out <- list(
        summary_fixed = columns(fit$summary.fixed),
        summary_random = lapply(fit$summary.random, as.list),
        mlik = scalars(list(integration = fit$mlik[1, 1], gaussian = fit$mlik[2, 1])),
        mode_theta = fit$mode$theta,
        cpu_total = unbox(unname(fit$cpu.used["Total"]))
    )
    if (!is.null(fit$summary.hyperpar)) out$summary_hyperpar <- columns(fit$summary.hyperpar)
    if (!is.null(fit$summary.fitted.values)) out$summary_fitted_values <- columns(fit$summary.fitted.values)
    if (!is.null(fit$dic)) out$dic <- scalars(fit$dic[c("dic", "p.eff", "mean.deviance", "deviance.mean")])
    if (!is.null(fit$waic)) out$waic <- scalars(fit$waic[c("waic", "p.eff")])
    if (!is.null(fit$cpo) && length(fit$cpo$cpo)) out$cpo <- fit$cpo[c("cpo", "pit", "failure")]
    out
}

## Write named results (each usually inla_results(fit)) to
## results_<reference>.json, for the Julia vignette, with the builds that
## computed them.
write_results <- function(...) {
    out <- c(scalars(list(r = R.version.string, inla = as.character(packageVersion("INLA")),
                          reference = vignette_reference, deterministic = vignette_deterministic)),
             list(builds = scalars(vignette_builds)), list(...))
    write_json(out, sprintf("results_%s.json", vignette_reference), digits = I(17), null = "null", na = "null")
}

## The same protocol for inlabru, through bru's options.
bru_parity <- list(num.threads = "1:1", safe = FALSE, bru_verbose = 0, control.inla = list(cmin = 0),
                   control.compute = list(internal.opt = FALSE, smtp = "taucs"))

## inla_results() of a bru fit, with the number of INLA runs of its iterations.
## The fitted values are left out: a bru predictor stacks every observation,
## integration point and component row, which would make the results large.
bru_results <- function(fit) {
    out <- inla_results(fit)
    out$summary_fitted_values <- NULL
    c(out, list(n_inla = unbox(length(fit$bru_iinla$states))))
}

## Write a data frame to CSV with its doubles at 17 significant digits and
## unquoted, so that Julia reads exactly the doubles R holds.
write_exact_csv <- function(df, path) {
    df[] <- lapply(df, function(v) if (is.double(v)) sprintf("%.17g", v) else v)
    write.csv(df, path, row.names = FALSE, quote = FALSE)
}

## The vertices (17 digits) and triangles of an fmesher mesh, as
## mesh_vertices.csv and mesh_triangles.csv in `dir`.
write_mesh_csv <- function(mesh, dir) {
    write_exact_csv(data.frame(x = mesh$loc[, 1], y = mesh$loc[, 2]), file.path(dir, "mesh_vertices.csv"))
    write.csv(setNames(as.data.frame(mesh$graph$tv), c("v1", "v2", "v3")), file.path(dir, "mesh_triangles.csv"),
              row.names = FALSE)
}
