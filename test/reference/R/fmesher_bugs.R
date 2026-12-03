## fmesher behaviours that IntegratedNestedLaplaceApproximation.jl reproduces
## under INLACompat only, on 1-D meshes:
##   fmesher_bugs: the direct integration rule on cyclic meshes, which leaves
##                 out the knot interval wrapping round from the last knot; a
##                 cyclic degree-2 mesh whose first knot is after the start
##                 of its interval, whose finite element matrices integrate
##                 only up to the end of the interval, and whose basis rows
##                 shift when some points are NA.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))

ips_1d <- function(ips) {
    list(x = golden_vec(ips$x), weight = golden_vec(ips$weight), block = golden_vec(ips$.block))
}

## Direct integration rule (midpoints) on cyclic meshes.
mc <- fm_mesh_1d(c(0, 1, 2, 3), interval = c(0, 4), boundary = "cyclic")
ms <- fm_mesh_1d(c(0.5, 1.2, 2, 2.8), interval = c(0, 3.5), boundary = "cyclic")
direct <- function(mesh, samplers = NULL) {
    ips_1d(fm_int(mesh, samplers = samplers, int.args = list(method = "direct", nsub1 = 3)))
}
cyclic_direct <- list(
    knots = golden_vec(mc$loc), interval = golden_vec(mc$interval),
    full = direct(mc), wrap = direct(mc, rbind(c(3.5, 4.5))), inside = direct(mc, rbind(c(1.25, 2.5))),
    shifted_knots = golden_vec(ms$loc), shifted_interval = golden_vec(ms$interval), shifted_full = direct(ms)
)

## A cyclic degree-2 mesh starting after the beginning of its interval.
m2 <- fm_mesh_1d(c(0.5, 1.2, 2, 2.8), interval = c(0, 3.5), boundary = "cyclic", degree = 2)
fem <- fm_fem(m2, order = 2)
points <- c(0.2, NA, 1.0, 3.3, NA, 2.4)
b <- fm_basis(m2, points, derivatives = TRUE)
cyclic_degree2 <- list(
    knots = golden_vec(m2$loc), interval = golden_vec(m2$interval), m = m2$m, points = golden_vec(points),
    fem = lapply(fem[c("c0", "c1", "g1", "g2")], golden_sparse),
    A = golden_sparse(b$A), dA = golden_sparse(b$dA), d2A = golden_sparse(b$d2A)
)

write_golden("fmesher_bugs", inputs = list(),
             output = list(cyclic_direct = cyclic_direct, cyclic_degree2 = cyclic_degree2),
             description = "fmesher behaviours reproduced under INLACompat: cyclic direct rule, cyclic degree-2 meshes")
