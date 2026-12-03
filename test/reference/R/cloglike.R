## cloglike: a user-defined likelihood in C (inla.cloglike.define), R-INLA's
## own Gaussian demo (cgeneric/cloglike-demo-gaussian.c in the installed
## INLA: log precision theta[1], initial value 4, a Gamma(1, 1) prior on the
## precision, Phi for the CDF), compiled into test/reference/cloglike (not
## committed), in a model with an iid group effect.
source(file.path("test", "reference", "R", "golden_io.R"))

inla_dir <- system.file(package = "INLA")
build <- file.path("test", "reference", "cloglike")
dir.create(build, showWarnings = FALSE)
shlib <- normalizePath(file.path(build, "cloglike-demo-gaussian.dylib"), mustWork = FALSE)
## cgeneric.h includes omp.h, which Apple's compiler lacks; the demo uses no OpenMP.
writeLines("", file.path(build, "omp.h"))
status <- system2("cc", c("-O2", "-fPIC", "-shared", "-I", shQuote(build), "-I", shQuote(file.path(inla_dir, "include")),
                          "-o", shQuote(shlib), shQuote(file.path(inla_dir, "cgeneric", "cloglike-demo-gaussian.c"))))
if (status != 0) stop("cannot compile the cloglike demo")
model <- inla.cloglike.define(model = "inla_cloglike_gaussian", shlib = shlib)

set.seed(2701)
n <- 60
d <- data.frame(x = round(rnorm(n), 4), g = rep(1:6, length.out = n))
d$y <- round(1 + 0.5 * d$x + c(-0.4, 0.3, 0.1, -0.2, 0.35, -0.15)[d$g] + rnorm(n, sd = 0.4), 4)
Y <- inla.mdata(d$y)
r <- golden_inla(Y ~ 1 + x + f(g, model = "iid"), family = "cloglike", data = list(Y = Y, x = d$x, g = d$g),
                 control.family = list(cloglike = model), control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE))
write_golden("family_cloglike", inputs = list(data = as.list(d)), output = golden_extract(r),
             description = "cloglike: R-INLA's Gaussian demo (log precision, Gamma(1, 1) prior) with an iid group effect")
