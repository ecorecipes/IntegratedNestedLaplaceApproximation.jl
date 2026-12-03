## The last R-INLA helpers of the coverage sweep: inla.stack.LHS and
## inla.stack.RHS of a joined stack, inla.link.invqpoisson, inla.mesh.query's
## triangle and vertex neighbourhoods, inla.mesh.assessment on a small
## lattice, and inla.diameter. Deterministic, TAUCS.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(Matrix))
suppressPackageStartupMessages(library(fmesher))

## Stacks: an estimation and a prediction block, joined.
A1 <- sparseMatrix(i = c(1, 1, 2, 3, 3), j = c(1, 2, 2, 3, 4), x = c(0.5, 0.5, 1, 0.25, 0.75), dims = c(3, 4))
A2 <- sparseMatrix(i = c(1, 1), j = c(2, 4), x = c(0.4, 0.6), dims = c(1, 4))
s1 <- INLA::inla.stack(data = list(y = c(1, 2, NA), w = c(1, 1, 2)), A = list(A1, 1),
                       effects = list(list(field = 1:4), list(x = c(0.5, 1, 1.5))), tag = "est")
s2 <- INLA::inla.stack(data = list(y = NA, w = 1), A = list(A2, 1), effects = list(list(field = 1:4), list(x = 2)),
                       tag = "pred")
s <- INLA::inla.stack(s1, s2)
side <- function(l) lapply(l, function(v) as.vector(v))

## inla.link.invqpoisson
x <- c(-2, -0.5, 0, 1.5, 3)
invq <- lapply(c(0.5, 0.9, 0.1), function(q) list(quantile = q, value = INLA::inla.link.invqpoisson(x, quantile = q)))

## A mesh, its neighbourhoods and its assessment
mesh <- fm_mesh_2d(loc.domain = matrix(c(0, 0, 1, 0, 1, 1, 0, 1), ncol = 2, byrow = TRUE),
                   max.edge = c(0.25, 0.5), offset = c(0.1, 0.3), cutoff = 0.08)
q <- function(...) as.vector(INLA::inla.mesh.query(mesh, ...)[[1]])
queries <- list(tt_5_9_1to2 = q(tt.neighbours = list(c(5, 9), 1:2)), tt_1_2 = q(tt.neighbours = list(1, 2)),
                tt_7_0to1 = q(tt.neighbours = list(7, 0:1)),
                vt_3_1to3 = q(vt.neighbours = list(3, 1:3)), vt_10_11_2 = q(vt.neighbours = list(c(10, 11), 2)),
                vt_4_0to1 = q(vt.neighbours = list(4, 0:1)))
assessment <- INLA::inla.mesh.assessment(mesh, spatial.range = 0.3, dims = c(15, 12))
assessment <- as.data.frame(assessment)

## inla.diameter (fmesher's fm_diameter) of point sets in one to three
## dimensions, and of the mesh
points <- list(d1 = matrix(c(0.3, -1.2, 2.5, 0.7), ncol = 1),
               d2 = matrix(c(0, 1, 1, 0, 0.2, 0, 0, 1, 1, 0.5), ncol = 2),
               d3 = cbind(mesh$loc[1:20, 1:2], seq(0, 1, length.out = 20)))
diameters <- lapply(points, function(p) list(points = golden_matrix(p), diameter = INLA::inla.diameter(p)))
diameters$mesh <- list(diameter = INLA::inla.diameter(mesh))

write_golden("rinla_sweep",
             inputs = list(A1 = golden_matrix(as.matrix(A1)), A2 = golden_matrix(as.matrix(A2)), x = x,
                           loc = golden_matrix(mesh$loc), tv = golden_matrix(mesh$graph$tv)),
             output = list(lhs = side(INLA::inla.stack.LHS(s)), rhs = side(INLA::inla.stack.RHS(s)),
                           invqpoisson = invq, queries = queries, diameters = diameters,
                           assessment = lapply(assessment[c("x", "y", "sd", "sd.dev", "edge.len")], as.vector)),
             description = paste("R-INLA's inla.stack.LHS/RHS, inla.link.invqpoisson, inla.mesh.query,",
                                 "inla.mesh.assessment, inla.diameter"))
