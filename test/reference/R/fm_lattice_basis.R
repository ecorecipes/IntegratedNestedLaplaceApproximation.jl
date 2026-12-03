## fmesher's bilinear and multilinear lattice bases (fm_basis on fm_lattice_2d
## and fm_lattice_Nd): points in a 2-D lattice (fmesher fails for points
## outside one), on cell edges, at lattice points and at the far corner, with
## and without weights; points inside and outside 2-D and 3-D N-d lattices;
## fm_dof, fm_diameter; and a tensor space of a lattice and a 1-D mesh.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261203)

basis_case <- function(space, loc, weights = NULL) {
    b <- fm_basis(space, loc = loc, weights = weights, full = TRUE)
    list(A = golden_sparse(b$A), ok = golden_vec(b$ok), dof = fm_dof(space))
}

x <- c(0, 0.7, 1.5, 3)
y <- c(-1, 0.2, 2)
z <- c(5, 6, 8)
lattice <- fm_lattice_2d(x = x, y = y)
inside <- rbind(cbind(runif(20, 0, 3), runif(20, -1, 2)),
                c(0.7, 0.2), c(3, 2), c(0, -1), c(1.5, 1), c(2, 0.2), c(3, 0))
weights <- round(runif(nrow(inside), 0.5, 2), 3)
outside <- rbind(inside, c(-0.1, 0), c(3.1, 1), c(1, 2.5))
p3 <- rbind(cbind(runif(15, 0, 3), runif(15, -1, 2), runif(15, 5, 8)), c(3, 2, 8), c(0.7, 0.2, 6), c(1, 1, 9))
times <- runif(nrow(inside), 0, 5)

write_golden("fm_lattice_basis",
             inputs = list(x = x, y = y, z = z, inside = golden_matrix(inside), weights = weights,
                           outside = golden_matrix(outside), p3 = golden_matrix(p3), times = times),
             output = list(lattice_2d = basis_case(lattice, inside, weights = weights),
                           lattice_2d_plain = basis_case(lattice, inside),
                           diameter = fm_diameter(lattice),
                           lattice_nd2 = basis_case(fm_lattice_Nd(list(x, y)), outside),
                           lattice_nd3 = basis_case(fm_lattice_Nd(list(x, y, z)), p3),
                           tensor = basis_case(fm_tensor(list(space = lattice, time = fm_mesh_1d(c(1, 2, 4)))),
                                               list(space = inside, time = times))),
             description = "fm_basis on fm_lattice_2d and fm_lattice_Nd (bilinear and multilinear bases), and in fm_tensor")
