## fmesher's line samplers on sphere meshes (fm_int_mesh_2d_lines on an S2
## fm_mesh_2d), with both methods ("stable", the default, and "direct"):
##   plain:   lines in 3-D coordinates (no CRS) on a globe mesh without a
##            CRS, one of two parts (a MULTILINESTRING) and one along a
##            great circle through mesh vertices; fmesher's weights are half
##            the arc lengths (asin of half the chord);
##   radius:  the same lines on the mesh scaled to radius 2;
##   sphere:  the lines on the mesh with the "sphere" CRS;
##   lonlat:  longitude-latitude lines (EPSG:4326) on the mesh with the
##            "sphere" CRS, whose weights fmesher takes from sp::spDists
##            (kilometres on the WGS 84 ellipsoid);
##   gcdist:  sp's great-circle distances (sp_gcdist) of pairs of points.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages({
    library(fmesher)
    library(sf)
})
set.seed(20261205)

ips_case <- function(ips) {
    xyz <- sf::st_coordinates(ips)
    list(loc = golden_matrix(xyz[, intersect(colnames(xyz), c("X", "Y", "Z")), drop = FALSE]),
         weight = golden_vec(ips$weight), block = golden_vec(ips$.block))
}
both <- function(mesh, samplers) {
    list(stable = ips_case(fm_int(mesh, samplers = samplers)),
         direct = ips_case(fm_int(mesh, samplers = samplers, int.args = list(method = "direct"))))
}

unit <- function(p) p / sqrt(rowSums(p^2))
globe <- fm_rcdt_2d_inla(globe = 3)
radius2 <- globe
radius2$loc <- globe$loc * 2
sphere <- fm_rcdt_2d_inla(globe = 3, crs = fm_crs("sphere"))

line1 <- unit(rbind(c(1, 0, 0.2), c(0.3, 1, 0.1), c(-0.5, 0.6, 0.8)))
part1 <- unit(rbind(c(0.2, -1, -0.3), c(0.6, -0.7, -0.5)))
part2 <- unit(rbind(c(-0.4, -0.2, -1), c(-0.9, 0.1, -0.4), c(-0.7, 0.6, -0.3)))
## A great circle through two of the mesh's vertices.
along <- globe$loc[c(1, 2), ] * c(1, 1)
lines3d <- sf::st_sfc(sf::st_linestring(line1, dim = "XYZ"),
                      sf::st_multilinestring(list(part1, part2), dim = "XYZ"),
                      sf::st_linestring(along, dim = "XYZ"))
radius_lines <- sf::st_sfc(lapply(lines3d, function(g) g * 2))

lonlat <- sf::st_sfc(sf::st_linestring(rbind(c(0, 0), c(40, 30), c(80, 10))),
                     sf::st_linestring(rbind(c(-120, -50), c(-60, -20))),
                     crs = sf::st_crs("EPSG:4326"))

pts1 <- cbind(runif(20, -180, 180), runif(20, -89, 89))
pts2 <- cbind(runif(20, -180, 180), runif(20, -89, 89))
pts2[1, ] <- pts1[1, ]
pts2[2, ] <- c(pts1[2, 1] + 360, pts1[2, 2])
gcdist <- sp::spDists(pts1, pts2, longlat = TRUE, diagonal = TRUE)

write_golden("fm_int_sphere_lines",
             inputs = list(globe_loc = golden_matrix(globe$loc), globe_tv = golden_matrix(globe$graph$tv),
                           line1 = golden_matrix(line1), part1 = golden_matrix(part1), part2 = golden_matrix(part2),
                           along = golden_matrix(along), pts1 = golden_matrix(pts1), pts2 = golden_matrix(pts2)),
             output = list(plain = both(globe, lines3d),
                           radius = both(radius2, radius_lines),
                           sphere = both(sphere, lines3d),
                           lonlat = both(sphere, lonlat),
                           gcdist = golden_vec(gcdist)),
             description = "fmesher's line samplers on sphere meshes (fm_int_mesh_2d_lines on S2); sp's gcdist")
