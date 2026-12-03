## R-INLA's barrier model (inla.barrier.pcmatern; Bakka et al., 2019) as the
## reference environment fits it: without INLAspacetime, R-INLA's own
## rgeneric model and FEM loops (barrier.R). A unit square with a wall
## (triangles whose centroids lie in 0.45 < x < 0.55, y < 0.7), Gaussian
## observations at mesh nodes on both sides of it. Recorded: the mesh, the
## barrier triangles, the FEM matrices (duplicates summed, as inla.barrier.q
## uses them), Q at one θ, two fits (range fraction 0.2 and 0.1), and the
## barrier's outline from inla.barrier.polygon (sp, through sf's union).
## Deterministic, TAUCS.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))

csc <- function(M) {
    M <- as(as(M, "CsparseMatrix"), "generalMatrix")
    list(i = M@i + 1L, p = M@p, x = M@x, nrow = nrow(M), ncol = ncol(M))
}

domain <- matrix(c(0, 0, 1, 0, 1, 1, 0, 1), ncol = 2, byrow = TRUE)
mesh <- fm_mesh_2d(loc.domain = domain, max.edge = c(0.15, 0.3), offset = c(0.1, 0.2), cutoff = 0.04)
tv <- mesh$graph$tv
centroid <- (mesh$loc[tv[, 1], 1:2] + mesh$loc[tv[, 2], 1:2] + mesh$loc[tv[, 3], 1:2]) / 3
barrier <- which(centroid[, 1] > 0.45 & centroid[, 1] < 0.55 & centroid[, 2] < 0.7)
fem <- suppressWarnings(INLA::inla.barrier.fem(mesh, barrier.triangles = barrier))
theta <- c(0, log(0.3))
Q <- INLA::inla.barrier.q(fem, ranges = exp(theta[2]) * c(1, 0.2), sigma = exp(theta[1]))

set.seed(20261205)
inside <- which(mesh$loc[, 1] > 0.02 & mesh$loc[, 1] < 0.98 & mesh$loc[, 2] > 0.02 & mesh$loc[, 2] < 0.98)
s <- sort(sample(inside, 70))
xy <- mesh$loc[s, 1:2]
d <- data.frame(s = s, y = round(ifelse(xy[, 1] < 0.5 | xy[, 2] > 0.7, 0.6, -0.6) + 0.4 * sin(4 * xy[, 2]) +
                                     rnorm(length(s), sd = 0.2), 4))

## The summaries, modes and marginal likelihoods (not the configurations and marginals).
extract <- function(r) {
    out <- golden_extract(r)
    out[c("configs", "marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar")] <- NULL
    out
}
fit <- function(range.fraction) {
    model <- suppressWarnings(INLA::inla.barrier.pcmatern(mesh, barrier.triangles = barrier, prior.range = c(0.5, 0.5),
                                                          prior.sigma = c(1, 0.5), range.fraction = range.fraction))
    extract(golden_inla(y ~ 1 + f(s, model = model), data = d, family = "gaussian"))
}

polygon <- sf::st_coordinates(sf::st_as_sf(INLA::inla.barrier.polygon(mesh, barrier.triangles = barrier)))

write_golden("barrier",
             inputs = list(loc = golden_matrix(mesh$loc), tv = golden_matrix(tv), barrier = barrier,
                           data = as.list(d)),
             output = list(fem = list(I = csc(fem$I), D1 = csc(fem$D[[1]]), D2 = csc(fem$D[[2]]), C1 = fem$C[[1]],
                                      C2 = fem$C[[2]]),
                           Q = list(theta = theta, Q = csc(Q)),
                           fit = fit(0.2), fit_fraction_0.1 = fit(0.1), polygon = golden_matrix(polygon)),
             description = "R-INLA's barrier model: FEM, Q and Gaussian fits (rgeneric, no INLAspacetime)")
