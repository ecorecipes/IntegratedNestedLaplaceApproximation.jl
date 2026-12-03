## Runs R-INLA through the constant-clock wrapper in this directory when the
## clock has been built (see test/reference/README.md), or through the
## wrapper named by INLA_DETERMINISTIC_RUN. Returns whether it does.
use_deterministic_inla <- function(dir = dirname(Sys.getenv("INLA_DETERMINISTIC_RUN", "."))) {
    run <- Sys.getenv("INLA_DETERMINISTIC_RUN", file.path(dir, "inla.run"))
    if (!file.exists(run) || !file.exists(file.path(dirname(run), "libfakeclock.dylib"))) return(invisible(FALSE))
    call <- INLA::inla.getOption("inla.call")
    binary <- sub("\\.run$", "", call)
    if (!file.exists(binary)) return(invisible(FALSE))
    Sys.setenv(INLA_BIN = normalizePath(binary))
    link <- file.path(dirname(run), "inla")                  # inlabru checks that it exists
    if (!file.exists(link)) file.symlink(normalizePath(binary), link)
    INLA::inla.setOption(inla.call = normalizePath(run))
    invisible(TRUE)
}
