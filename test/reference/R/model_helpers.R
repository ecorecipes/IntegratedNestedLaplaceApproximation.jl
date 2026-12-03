## R-INLA's model helpers: the AR(p) parameter maps (inla.ar.pacf2phi,
## inla.ar.phi2pacf, inla.ar.phi2acf, inla.ar.pacf2acf), FGN's mixture of
## AR(1)s (inla.fgn, with its approximate and exact autocorrelations), and the
## SPDE parameter maps and precisions (inla.spde2.theta2phi0/1/2,
## inla.spde2.precision, inla.spde3.theta2phi0..3, inla.spde3.precision and
## the generic inla.spde.precision) of a PC Matérn model, a non-stationary
## Matérn model with the logit transform and an spde3 model, with their
## parameter matrices recorded. Deterministic, TAUCS.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(Matrix))
suppressPackageStartupMessages(library(fmesher))

csc <- function(M) {
    M <- as(as(M, "CsparseMatrix"), "generalMatrix")
    list(i = M@i + 1L, p = M@p, x = M@x, nrow = nrow(M), ncol = ncol(M))
}

## AR(p)
pacs <- list(c(0.9), c(0.5, -0.3, 0.2), c(-0.7, 0.4, 0.3, -0.2, 0.1))
ar <- lapply(pacs, function(pac) {
    phi <- INLA::inla.ar.pacf2phi(pac)
    list(pac = pac, phi = phi, pac_back = INLA::inla.ar.phi2pacf(phi),
         acf = INLA::inla.ar.phi2acf(phi), acf_12 = INLA::inla.ar.phi2acf(phi, lag.max = 12),
         pacf2acf_3 = INLA::inla.ar.pacf2acf(pac, lag.max = 3))
})

## FGN
H <- c(0.55, 0.7, 0.9, 0.99)
fgn <- list(H = H, K4 = golden_matrix(INLA::inla.fgn(H)), K3 = golden_matrix(INLA::inla.fgn(H, K = 3)),
            acf = golden_matrix(INLA::inla.fgn(H, lag.max = 20)),
            acf_exact = golden_matrix(INLA::inla.fgn(H, lag.max = 20, approx = FALSE)))

## SPDE models on one mesh
mesh <- fm_mesh_2d(loc.domain = matrix(c(0, 0, 1, 0, 1, 1, 0, 1), ncol = 2, byrow = TRUE),
                   max.edge = c(0.2, 0.4), offset = c(0.1, 0.3), cutoff = 0.05)
spde_record <- function(spde, theta, k = 2) {
    p <- spde$param.inla
    phis <- lapply(0:k, function(i) as.vector(get(paste0(class(spde)[1], ".theta2phi", i),
                                                    envir = asNamespace("INLA"))(spde, theta)))
    names(phis) <- paste0("phi", 0:k)
    c(list(theta = theta, transform = p$transform,
           M0 = csc(p$M0), M1 = csc(p$M1), M2 = csc(p$M2),
           B0 = golden_matrix(p$B0), B1 = golden_matrix(p$B1), B2 = golden_matrix(p$B2),
           Q = csc(INLA::inla.spde.precision(spde, theta = theta))), phis)
}
pc <- INLA::inla.spde2.pcmatern(mesh, prior.range = c(0.3, 0.5), prior.sigma = c(1, 0.5))
x <- mesh$loc[, 1]
ns <- INLA::inla.spde2.matern(mesh, B.tau = cbind(0, 1, 0, x), B.kappa = cbind(0, 0, 1, 0),
                              theta.prior.mean = c(0, 0, 0), theta.prior.prec = c(1, 1, 1))
## spde3: a Matérn field plus a penalty t(M3) D3 M3, built with
## INLA:::inla.spde3.generic (inla.spde3.matern, internal, omits M3 and fails).
fem <- fm_fem(mesh, order = 2)
s3 <- suppressWarnings(INLA:::inla.spde3.generic(
    M0 = fem$c0, M1 = fem$g1, M2 = fem$g2, M3 = fem$g1,
    B0 = matrix(c(0, 1, 0, 0), 1, 4), B1 = matrix(c(0, 0, 2, 0), 1, 4), B2 = matrix(c(0.5, 0, 0, 1), 1, 4),
    B3 = matrix(c(0, 0, 0, 1), 1, 4), theta.mu = c(0, 1, 0), theta.Q = diag(3), transform = "logit"))
r3 <- spde_record(s3, c(0.2, -0.4, 0.3), k = 3)
r3$M3 <- csc(s3$param.inla$M3)
r3$B3 <- golden_matrix(s3$param.inla$B3)

write_golden("model_helpers",
             inputs = list(loc = golden_matrix(mesh$loc), tv = golden_matrix(mesh$graph$tv)),
             output = list(ar = ar, fgn = fgn, pcmatern = spde_record(pc, c(0.3, -0.5)),
                           nonstationary = spde_record(ns, c(0.3, -0.5, 0.8)), spde3 = r3),
             description = "R-INLA's AR(p) maps, inla.fgn, and the SPDE models' theta2phi maps and precisions")
