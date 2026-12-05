## Golden-output helpers for parity tests of IntegratedNestedLaplaceApproximation.jl.
##
## Usage (from the package root):
##   INLA_REFERENCE_SETUP=/path/to/setup.R Rscript test/reference/R/<model>.R
## The setup script must put the reference INLA (26.11.21) on .libPaths() and
## set inla.call; see test/reference/README.md.

local({
    setup <- Sys.getenv("INLA_REFERENCE_SETUP")
    if (!nzchar(setup)) stop("set INLA_REFERENCE_SETUP to the reference environment's setup.R")
    source(setup)
})
suppressPackageStartupMessages(library(jsonlite))

## fmesher and inlabru: FMESHER_REFERENCE = "fixes" (the default: the fixed
## builds that INLACompat follows, docs/src/design.md "Upstream bugs": the
## `reference` branch of ecorecipes/fmesher, its `fixes` without 006 and 016,
## which change the geometric predicates, and the `fixes` branch of
## ecorecipes/inlabru, installed in FMESHER_FIXES_RLIB [the reference
## directory's library FMESHER_FIXES_BUILD, Rlib-fmesher-fixes]; see
## test/reference/README.md) or "official" (the packages the setup script
## names). The goldens of the predicates' fixes come from builds of fmesher
## alone in libraries of their own, which their scripts name: all of its
## fixes for `exact_predicates = true` (Rlib-fmesher-fixes-all), and
## `reference` with 006 for ExactNumerics' predicates (Rlib-fmesher-exactinit);
## test/reference/build_fmesher/build.sh makes all three.
golden_fmesher <- Sys.getenv("FMESHER_REFERENCE", "fixes")
## The build, as the golden records it: its line of BUILDS.txt beside the
## packages (written by test/reference/build_fmesher/build.sh), if there is one.
golden_fmesher_build <- golden_fmesher
local({
    if (golden_fmesher == "official") return(invisible())
    if (golden_fmesher != "fixes") stop("FMESHER_REFERENCE is \"fixes\" or \"official\", not ", golden_fmesher)
    call <- INLA::inla.getOption("inla.call")
    ref <- dirname(dirname(dirname(dirname(call))))
    lib <- Sys.getenv("FMESHER_FIXES_RLIB", file.path(ref, Sys.getenv("FMESHER_FIXES_BUILD", "Rlib-fmesher-fixes")))
    if (!file.exists(file.path(lib, "fmesher", "DESCRIPTION"))) stop("no fmesher package in ", lib)
    builds <- file.path(lib, "BUILDS.txt")
    line <- if (file.exists(builds)) grep("^fmesher ", readLines(builds), value = TRUE) else character()
    if (length(line) > 0) golden_fmesher_build <<- paste("fixes:", trimws(sub("^fmesher +", "", line[1])))
    ## INLA imports fmesher: unload both, and load INLA again over the fixed fmesher.
    for (pkg in c("inlabru", "INLA", "fmesher")) {
        if (pkg %in% loadedNamespaces()) unloadNamespace(pkg)
    }
    .libPaths(c(lib, .libPaths()))
    suppressPackageStartupMessages(library(INLA))
    INLA::inla.setOption(inla.call = call)
    message("fmesher package: ", normalizePath(find.package("fmesher")),
            if (file.exists(file.path(lib, "inlabru", "DESCRIPTION"))) {
                paste0("; inlabru package: ", normalizePath(file.path(lib, "inlabru")))
            } else {
                "; inlabru: the setup script's"
            })
})

## The inla program: INLA_REFERENCE_BINARY = "fixes" (the default: R-INLA
## 26.11.21 with the fixes of the `fixes` branch of ecorecipes/r-inla, the
## bugs that the package fixes under both numerics; its program, installed
## beside the official bundle as Version_26.11.21-fixes by
## test/reference/build_inla/build.sh, or the inla.run that INLA_FIXES_CALL
## names (another build of the fixes, by its own path, such as an
## instrumented one), and its R package, from INLA_FIXES_RLIB
## [the reference directory's Rlib-fixes]; see test/reference/build_inla/NOTES.md),
## "official" (the binary and R package the setup script names), "rmathjl"
## (R-INLA 26.11.21 built from source with Julia's Rmath_jll for Rmath,
## installed beside the official bundle by build.sh), or the path of another
## inla.run (with the setup script's R package).
golden_binary <- Sys.getenv("INLA_REFERENCE_BINARY", "fixes")
local({
    if (golden_binary == "official") return(invisible())
    bundles <- dirname(dirname(dirname(INLA::inla.getOption("inla.call"))))
    run <- switch(golden_binary,
                  rmathjl = file.path(bundles, "Version_26.11.21-rmathjl", "bin", "inla.run"),
                  fixes = Sys.getenv("INLA_FIXES_CALL", file.path(bundles, "Version_26.11.21-fixes", "bin", "inla.run")),
                  golden_binary)
    if (!file.exists(run)) stop("no inla.run at ", run, " (INLA_REFERENCE_BINARY = ", golden_binary, ")")
    if (golden_binary == "fixes") {
        ## the R package of the same commit, in place of the setup script's
        lib <- Sys.getenv("INLA_FIXES_RLIB", file.path(dirname(bundles), "Rlib-fixes"))
        if (!file.exists(file.path(lib, "INLA", "DESCRIPTION"))) stop("no INLA package in ", lib)
        unloadNamespace("INLA")
        .libPaths(c(lib, .libPaths()))
        suppressPackageStartupMessages(library(INLA, lib.loc = lib))
        message("INLA package: ", normalizePath(find.package("INLA")))
    }
    INLA::inla.setOption(inla.call = normalizePath(run))
    message("inla program: ", normalizePath(run))
})

## TAUCS for every sparse solve, also R's own inla.qinv calls (inla.scale.model,
## bym2's PC prior for phi, ...), which otherwise pass R-INLA's default solver
## (sTiles, an evaluation licence) to the inla program. TAUCS is the solver the
## package ports, and needs no licence.
INLA::inla.setOption(smtp = "taucs")

## With the constant clock built (test/reference/deterministic), R-INLA's
## reruns agree bit for bit; see test/reference/README.md.
source(file.path("test", "reference", "deterministic", "use_deterministic.R"))
if (use_deterministic_inla(file.path("test", "reference", "deterministic"))) message("deterministic R-INLA runs")

## ---------------------------------------------------------------------------
## Encoders. Every numeric vector is written with 17 significant digits, which
## round-trips IEEE doubles exactly (jsonlite's digits = NA keeps only 15).
## Non-finite values become the strings "NA", "NaN", "Inf", "-Inf".
## Matrices are written column-major with explicit dimensions.

golden_vec <- function(x) {
    if (is.null(x)) return(NULL)
    as.vector(unname(x))
}

golden_matrix <- function(m) {
    if (is.null(m)) return(NULL)
    m <- as.matrix(m)
    list(nrow = nrow(m), ncol = ncol(m), colnames = colnames(m), data = as.vector(unname(m)))
}

## Sparse matrices as 1-based triplets. `upper = TRUE` marks R-INLA config
## matrices that hold only the upper triangle (see stored-configurations).
golden_sparse <- function(m, upper = FALSE) {
    if (is.null(m) || length(dim(m)) != 2 || prod(dim(m)) == 0) return(NULL)
    t <- as(as(m, "generalMatrix"), "TsparseMatrix")
    list(nrow = nrow(t), ncol = ncol(t), i = t@i + 1L, j = t@j + 1L, x = t@x, upper = upper)
}

golden_df <- function(df) {
    if (is.null(df) || length(df) == 0) return(NULL)
    df <- as.data.frame(df)
    list(rownames = rownames(df), columns = names(df), data = lapply(as.list(df), unname))
}

golden_marginals <- function(ms) {
    if (is.null(ms) || length(ms) == 0) return(NULL)
    if (is.matrix(ms)) return(list(x = ms[, 1], y = ms[, 2]))
    lapply(ms, golden_marginals)
}

golden_configs <- function(cf) {
    if (is.null(cf)) return(NULL)
    list(
        n = cf$n, nz = cf$nz, prior_nz = cf$prior_nz, ntheta = cf$ntheta,
        mpred = cf$mpred, npred = cf$npred, mnpred = cf$mnpred, Npred = cf$Npred,
        nconfig = cf$nconfig, lite = cf$lite,
        contents = list(tag = cf$contents$tag, start = cf$contents$start,
                        length = cf$contents$length),
        A = golden_sparse(cf$A), pA = golden_sparse(cf$pA),
        offsets = golden_vec(cf$offsets),
        constr = if (is.null(cf$constr)) NULL else
            list(nc = cf$constr$nc, A = golden_matrix(cf$constr$A), e = golden_vec(cf$constr$e)),
        max_log_posterior = cf$max.log.posterior,
        config = lapply(cf$config, function(k) drop_null(list(
            theta = golden_vec(k$theta),
            log_posterior = k$log.posterior,
            log_posterior_orig = k$log.posterior.orig,
            mean = golden_vec(k$mean),
            improved_mean = golden_vec(k$improved.mean),
            Q = golden_sparse(k$Q, upper = TRUE),
            Qinv = golden_sparse(k$Qinv, upper = TRUE),
            Qprior = golden_sparse(k$Qprior, upper = TRUE),
            Predictor = golden_matrix(k$Predictor),
            APredictor = if (nrow(k$APredictor) > 0) golden_matrix(k$APredictor),
            cpodens_moments = if (nrow(k$cpodens.moments) > 0) golden_matrix(k$cpodens.moments),
            gcpodens_moments = if (nrow(k$gcpodens.moments) > 0) golden_matrix(k$gcpodens.moments),
            ll_info = golden_matrix(k$ll.info)
        )))
    )
}

drop_null <- function(l) l[!vapply(l, is.null, logical(1))]

## The standard extraction of an inla result.
golden_extract <- function(r) {
    m <- r$misc
    drop_null(list(
        version = r$version$inla,
        rerun_noise = attr(r, "rerun_noise"),
        names_fixed = r$names.fixed,
        summary_fixed = golden_df(r$summary.fixed),
        summary_random = lapply(r$summary.random, golden_df),
        summary_hyperpar = golden_df(r$summary.hyperpar),
        internal_summary_hyperpar = golden_df(r$internal.summary.hyperpar),
        summary_linear_predictor = golden_df(r$summary.linear.predictor),
        summary_fitted_values = golden_df(r$summary.fitted.values),
        summary_lincomb_derived = golden_df(r$summary.lincomb.derived),
        marginals_fixed = golden_marginals(r$marginals.fixed),
        marginals_random = lapply(r$marginals.random, golden_marginals),
        marginals_hyperpar = golden_marginals(r$marginals.hyperpar),
        internal_marginals_hyperpar = golden_marginals(r$internal.marginals.hyperpar),
        mlik = golden_vec(r$mlik), mlik_names = rownames(r$mlik),
        mode = list(theta = golden_vec(r$mode$theta), x = golden_vec(r$mode$x),
                    theta_tags = r$mode$theta.tags,
                    log_posterior_mode = r$mode$log.posterior.mode),
        misc = drop_null(list(
            cov_intern = golden_matrix(m$cov.intern),
            cov_intern_eigenvalues = golden_vec(m$cov.intern.eigenvalues),
            cov_intern_eigenvectors = golden_matrix(m$cov.intern.eigenvectors),
            stdev_corr_negative = golden_vec(m$stdev.corr.negative),
            stdev_corr_positive = golden_vec(m$stdev.corr.positive),
            theta_tags = m$theta.tags,
            log_posterior_mode = m$log.posterior.mode,
            opt_directions = golden_matrix(m$opt.directions),
            ## Every improvement of the optimiser's best point: -log posterior,
            ## evaluation counter and theta (see GMRFLib_opt_trace_append).
            opt_trace = if (!is.null(m$opt.trace)) list(
                f = golden_vec(m$opt.trace$f), nfunc = golden_vec(m$opt.trace$nfunc),
                theta = golden_matrix(m$opt.trace$theta)),
            nfunc = m$nfunc
        )),
        joint_hyper = golden_matrix(r$joint.hyper),
        configs = golden_configs(m$configs),
        dic = if (!is.null(r$dic)) drop_null(lapply(r$dic, golden_vec)),
        waic = if (!is.null(r$waic)) drop_null(lapply(r$waic, golden_vec)),
        cpo = if (length(r$cpo$cpo)) lapply(r$cpo, golden_vec),
        po = if (length(r$po$po)) lapply(r$po, golden_vec),
        residuals = if (!is.null(r$residuals$deviance.residuals))
            list(deviance_residuals = golden_vec(r$residuals$deviance.residuals)),
        gcpo = if (length(r$gcpo$gcpo)) list(
            gcpo = golden_vec(r$gcpo$gcpo), pit = golden_vec(r$gcpo$pit), kld = golden_vec(r$gcpo$kld),
            mean = golden_vec(r$gcpo$mean), sd = golden_vec(r$gcpo$sd), type_cv = r$gcpo$type.cv,
            groups = lapply(r$gcpo$groups, function(g)
                list(idx = if (length(g$idx)) golden_vec(g$idx) else numeric(0),
                     corr = if (length(g$corr)) golden_vec(g$corr) else numeric(0))))
    ))
}

## ---------------------------------------------------------------------------
## Golden-run protocol: one thread, TAUCS solver, no timing-based
## Qx/predictor kernels, no silent reruns, explicit cmin, stored
## configurations.
##
## R-INLA is still not bitwise reproducible across runs: the BLAS-1 cut-offs
## (ddot/dscale/daxpy) are re-tuned by timing in every inla process
## (inlaprog/src/inla.c L6264-6266, no override), and the theta optimiser
## amplifies last-bit differences to ~1e-6 in theta*. golden_inla() therefore
## reruns the model and records the observed spread as `rerun_noise`;
## per-theta (conditional) parity tests use the stored configurations of the
## first run and are unaffected.

golden_inla <- function(..., control.compute = list(), control.inla = list(),
                        rerun = TRUE) {
    ## smtp = "taucs": the default sTiles solver adds further run-to-run noise.
    cc <- modifyList(list(config = TRUE, internal.opt = FALSE, smtp = "taucs"), control.compute)
    ci <- modifyList(list(cmin = 0), control.inla)
    run <- function() {
        INLA::inla(..., control.compute = cc, control.inla = ci,
                   num.threads = "1:1", safe = FALSE)
    }
    r <- run()
    if (!isTRUE(r$ok)) stop("inla() failed")
    if (rerun) {
        r2 <- run()
        rel <- function(a, b) if (length(a) == 0) 0 else max(abs(a - b) / pmax(abs(a), 1e-300), na.rm = TRUE)
        noise <- list(
            theta_mode = rel(r$mode$theta, r2$mode$theta),
            mlik = rel(r$mlik, r2$mlik),
            fixed_mean = rel(r$summary.fixed$mean, r2$summary.fixed$mean),
            fixed_sd = rel(r$summary.fixed$sd, r2$summary.fixed$sd)
        )
        if (any(unlist(noise) > 1e-3)) {
            print(noise)
            stop("rerun differs by more than 1e-3 relative; check the protocol")
        }
        attr(r, "rerun_noise") <- noise
    }
    r
}

## Write a golden file: `inputs` (data and settings needed to rebuild the
## model in Julia) and `output` (usually golden_extract(r)). INLA_GOLDEN_DIR
## redirects the files (e.g. to compare two inla programs); `reference.binary`
## names the inla program ("fixes" for the goldens' reference) unless it is the
## official one, and `reference.fmesher` the fmesher and inlabru builds
## ("fixes", FMESHER_REFERENCE's) unless they are the official ones.
write_golden <- function(name, inputs, output, description = "") {
    dir <- Sys.getenv("INLA_GOLDEN_DIR", file.path("test", "reference", "golden"))
    dir.create(dir, showWarnings = FALSE, recursive = TRUE)
    reference <- list(inla = as.character(packageVersion("INLA")), r = R.version.string)
    if (golden_binary != "official") reference$binary <- golden_binary
    if (golden_fmesher != "official") reference$fmesher <- golden_fmesher_build
    obj <- list(
        name = name, description = description,
        reference = reference,
        inputs = inputs, output = output
    )
    json <- jsonlite::toJSON(obj, digits = I(17), na = "string", null = "null",
                             auto_unbox = FALSE, pretty = FALSE)
    path <- file.path(dir, paste0(name, ".json"))
    writeLines(json, path)
    message("wrote ", path)
    invisible(path)
}
