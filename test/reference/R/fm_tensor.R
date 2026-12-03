## fmesher's tensor product function spaces (fm_tensor), and inlabru with one:
##   fm_tensor: three tensor spaces (a planar mesh and a 1-D mesh; a sphere
##              mesh, a degree-2 and a free-ended 1-D mesh; two unnamed
##              1-D meshes, a bilinear basis), their fm_dof, manifold and
##              fm_diameter, fm_basis at points (missing, outside and
##              weighted ones) and fm_fem (cc, g1, g2);
##   bru_tensor: a space-time generic0 field on the first space, through
##              bm_fmesher(fm_tensor), Gaussian data.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages({
    library(inlabru)
    library(fmesher)
})
set.seed(20261202)

golden_tensor <- function(tensor, loc, weights = NULL) {
    b <- fm_basis(tensor, loc = loc, weights = weights, full = TRUE)
    fem <- fm_fem(tensor)
    list(loc = lapply(loc, function(l) if (is.matrix(l)) golden_matrix(l) else golden_vec(l)),
         weights = golden_vec(weights),
         dof = fm_dof(tensor), manifold = tensor$manifold, names = names(tensor$fun_spaces),
         diameter = fm_diameter(tensor), diameters = golden_vec(fm_diameter(tensor, multi = TRUE)),
         A = golden_sparse(b$A), ok = golden_vec(b$ok),
         cc = golden_sparse(fem$cc), g1 = golden_sparse(fem$g1), g2 = golden_sparse(fem$g2))
}

## A planar mesh (a 6 x 6 lattice's) and a 1-D mesh (space fastest), at
## points with a missing coordinate, a missing time and times outside the
## interval.
planar <- fm_rcdt_2d_inla(lattice = fm_lattice_2d(x = seq(-3, 3, length.out = 6), y = seq(-3, 3, length.out = 6)),
                          extend = FALSE)
time <- fm_mesh_1d(c(1, 2.5, 4, 7))
space_points <- rbind(cbind(runif(20, -3, 3), runif(20, -3, 3)), c(NA, 0), c(0, 0), c(0.5, -0.5))
times <- c(runif(20, 1, 7), 2.5, NA, 8)
planar_time <- golden_tensor(fm_tensor(list(space = planar, time = time)), list(space = space_points, time = times),
                             weights = round(runif(23, 0.5, 2), 3))

## A sphere mesh, a degree-2 1-D mesh and a free-ended one: three factors.
sphere <- fm_rcdt_2d_inla(globe = 1)
s <- matrix(rnorm(3 * 15), 15, 3)
s <- s / sqrt(rowSums(s^2))
quadratic <- fm_mesh_1d(c(0, 1, 3), degree = 2)
free <- fm_mesh_1d(c(-1, 0, 1, 2), boundary = "free")
three <- golden_tensor(fm_tensor(list(space = sphere, time = quadratic, z = free)),
                       list(space = s, time = runif(15, 0, 3), z = runif(15, -1, 2)))

## Two unnamed 1-D meshes: a bilinear basis on a grid, the locations by position.
x_mesh <- fm_mesh_1d(c(0, 0.5, 2, 3))
y_mesh <- fm_mesh_1d(c(-1, 1, 2))
bilinear <- golden_tensor(fm_tensor(list(x_mesh, y_mesh)), list(runif(12, 0, 3), runif(12, -1, 2)))

## inlabru: a space-time field with the planar tensor's structure,
## Q = cc + g1, mapped by bm_fmesher; its input a tibble (a list's length
## would be taken for its rows). Q stores explicit zeros (the lattice mesh's
## right angles), which R-INLA makes edges of the model's graph.
bru_golden_options <- list(
    num.threads = "1:1", safe = FALSE, bru_verbose = 0,
    control.inla = list(cmin = 0),
    control.compute = list(config = TRUE, internal.opt = FALSE, smtp = "taucs")
)
bru_extract <- function(fit) {
    out <- golden_extract(fit)
    out$bru <- list(inlabru = as.character(packageVersion("inlabru")),
                    states = lapply(fit$bru_iinla$states, function(s) lapply(s, golden_vec)),
                    n_inla = length(fit$bru_iinla$states))
    cf <- out$configs
    cf$config <- lapply(cf$config, function(c) {
        c$Predictor <- NULL
        c$APredictor <- NULL
        c$Qinv <- NULL
        c$Q <- c$Qprior <- c$ll_info <- NULL
        c
    })
    out$configs <- cf
    out
}
tensor <- fm_tensor(list(space = planar, time = fm_mesh_1d(c(1, 2.5, 4))))
fem <- fm_fem(tensor)
Q <- fem$cc + fem$g1
d <- data.frame(x = round(runif(150, -3, 3), 4), y = round(runif(150, -3, 3), 4), t = round(runif(150, 1, 4), 4))
d$z <- round(sin(d$x) + 0.5 * cos(d$y) + 0.3 * d$t + rnorm(150, sd = 0.3), 4)
fit <- bru(~ Intercept(1) + field(tibble::tibble(space = cbind(x, y), time = t), model = "generic0", Cmatrix = Q,
                                  mapper = bm_fmesher(tensor)),
           bru_obs(z ~ ., family = "gaussian", data = d), options = bru_golden_options)
write_golden("bru_tensor",
             inputs = list(data = as.list(d), time_knots = c(1, 2.5, 4),
                           components = paste("~ Intercept(1) + field(tibble(space = cbind(x, y), time = t),",
                                              "model = \"generic0\", Cmatrix = cc + g1, mapper = bm_fmesher(tensor))")),
             output = bru_extract(fit),
             description = "inlabru, a space-time generic0 field through bm_fmesher(fm_tensor(list(space = <6 x 6 lattice mesh>, time = fm_mesh_1d(c(1, 2.5, 4)))))")

write_golden("fm_tensor",
             inputs = list(planar = list(loc = golden_matrix(planar$loc), tv = golden_matrix(planar$graph$tv)),
                           sphere = list(loc = golden_matrix(sphere$loc), tv = golden_matrix(sphere$graph$tv))),
             output = list(planar_time = planar_time, three = three, bilinear = bilinear),
             description = "fm_tensor: fm_dof, manifold, fm_diameter, fm_basis and fm_fem of tensor product spaces")
