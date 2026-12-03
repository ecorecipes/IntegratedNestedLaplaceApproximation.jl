## Point samplers, and samplers mixing geometry types:
##   fm_int_points: fmesher::fm_int on a 2-D mesh with POINT samplers (one
##                  outside the mesh) and MULTIPOINT samplers, with weights;
##                  and a GEOMETRY column mixing points, multipoints, a
##                  polygon, a line and a multi-line, integrated directly,
##                  through a list domain (inlabru's path, weights applied
##                  after projection) and crossed with a 1-D distance mesh.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages({
    library(fmesher)
    library(sf)
})

## Vertex-projected points are XYZ and sampler points XY, so st_coordinates()
## cannot take a mixture; read x and y from each point instead.
ips_2d <- function(ips) {
    g <- st_geometry(ips)
    xy <- t(vapply(seq_along(g), function(i) as.numeric(unclass(g[[i]]))[1:2], numeric(2)))
    out <- list(x = golden_vec(xy[, 1]), y = golden_vec(xy[, 2]), weight = golden_vec(ips$weight),
                block = golden_vec(ips$.block))
    if ("distance" %in% names(ips)) out$distance <- golden_vec(ips$distance)
    out
}

boundary <- matrix(c(0, 0, 10, 0, 10, 10, 0, 10), ncol = 2, byrow = TRUE)
mesh <- fm_mesh_2d_inla(loc.domain = boundary, max.edge = c(1.2, 3), offset = c(0.5, 2))

set.seed(20270601)
pts <- round(cbind(runif(4, 0.5, 9.5), runif(4, 0.5, 9.5)), 4)
outside <- c(-30.5, 4.25)
mp1 <- round(cbind(runif(3, 1, 4), runif(3, 6, 9)), 4)
mp2 <- round(cbind(runif(2, 6, 9), runif(2, 1, 4)), 4)
square <- rbind(c(2, 2), c(6, 2), c(6, 6), c(2, 6), c(2, 2))
line <- round(cbind(c(1.2, 4.7, 8.6), c(7.1, 7.6, 7.3)), 4)
part1 <- round(cbind(c(2.1, 3.9), c(1.15, 1.6)), 4)
part2 <- round(cbind(c(5.3, 7.85, 8.2), c(1.4, 0.95, 1.7)), 4)

points <- st_sfc(c(lapply(1:4, function(i) st_point(pts[i, ])), list(st_point(outside))))
point_weight <- c(1, 2, 0.5, 1.5, 3)
multipoints <- st_sfc(st_multipoint(mp1), st_multipoint(mp2))
multipoint_weight <- c(2, 0.25)
mixed <- st_sfc(list(st_point(pts[1, ]), st_multipoint(mp1), st_polygon(list(square)), st_point(pts[2, ]),
                     st_linestring(line), st_multilinestring(list(part1, part2)), st_point(outside),
                     st_multipoint(mp2), st_point(pts[3, ])))
mixed_weight <- c(1, 2, 0.5, 1.5, 1, 3, 0.25, 1, 2)
dmesh <- fm_mesh_1d(seq(0, 1, by = 0.25))

write_golden("fm_int_points",
             inputs = list(loc = golden_matrix(mesh$loc[, 1:2]), tv = golden_matrix(mesh$graph$tv),
                           points = golden_matrix(pts), outside = golden_vec(outside), mp1 = golden_matrix(mp1),
                           mp2 = golden_matrix(mp2), square = golden_matrix(square), line = golden_matrix(line),
                           part1 = golden_matrix(part1), part2 = golden_matrix(part2),
                           point_weight = golden_vec(point_weight), multipoint_weight = golden_vec(multipoint_weight),
                           mixed_weight = golden_vec(mixed_weight), distance_knots = golden_vec(dmesh$loc)),
             output = list(
                 points = ips_2d(fm_int(mesh, samplers = st_sf(weight = point_weight, geometry = points))),
                 multipoints = ips_2d(fm_int(mesh, samplers = st_sf(weight = multipoint_weight,
                                                                    geometry = multipoints))),
                 mixed_direct = ips_2d(fm_int(mesh, samplers = mixed, int.args = list(method = "direct"))),
                 mixed_stable = ips_2d(fm_int(mesh, samplers = mixed)),
                 mixed_list = ips_2d(fm_int(list(geometry = mesh),
                                            samplers = st_sf(weight = mixed_weight, geometry = mixed))),
                 product = ips_2d(fm_int(list(geometry = mesh, distance = dmesh),
                                         samplers = st_sf(weight = mixed_weight, geometry = mixed)))),
             description = "fmesher::fm_int with point, multipoint and mixed-geometry samplers on a 2-D mesh")
