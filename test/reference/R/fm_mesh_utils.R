## fmesher's mesh utilities:
##   subdivide:  fm_subdivide of a planar mesh (n = 2) and a sphere mesh (n = 1):
##               the new points, triangles and their barycentric coordinates
##               in the original mesh;
##   subset:     fm_subset of a planar mesh;
##   segm:       the boundary and interior segments of these meshes;
##   components: fm_components of a mesh of two copies of a mesh;
##   bbox, centroids, sizes (R's and C++'s methods, and on a sphere);
##   contains:   fm_contains of polygons (planar, and longitude-latitude on a
##               sphere mesh), by centroids and vertices;
##   hexagon:    fm_hexagon_lattice in a polygon, aligned with the origin,
##               the bounding box and the polygon's centroid (sf's).
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages({
    library(fmesher)
    library(sf)
})
set.seed(20261203)

mesh <- fm_mesh_2d_inla(loc = matrix(runif(16), 8, 2), max.edge = c(0.35, 0.8), offset = c(0.1, 0.3))
globe <- fm_rcdt_2d_inla(globe = 2, crs = fm_crs("sphere"))

mesh_case <- function(m) list(loc = golden_matrix(m$loc), tv = golden_matrix(m$graph$tv))
## The mesh's segments, as indices into its vertices, and their groups.
segm_case <- function(m) list(bnd = golden_matrix(m$segm$bnd$idx), bnd_grp = golden_vec(m$segm$bnd$grp),
                              int = golden_matrix(m$segm$int$idx), int_grp = golden_vec(m$segm$int$grp))
sub_case <- function(s) c(mesh_case(s), list(bary_index = golden_vec(s$bary$index),
                                             bary_where = golden_matrix(s$bary$where)))

two_loc <- rbind(mesh$loc, cbind(mesh$loc[, 1:2] + 10, 0))
two <- fm_rcdt_2d_inla(loc = two_loc, tv = rbind(mesh$graph$tv, mesh$graph$tv + mesh$n))
comp <- fm_components(two)

square <- sf::st_sfc(sf::st_polygon(list(rbind(c(0.1, 0.1), c(0.7, 0.2), c(0.6, 0.8), c(0.1, 0.7), c(0.1, 0.1)))))
ring <- rbind(c(-30, 10), c(60, 10), c(60, 70), c(-30, 70), c(-30, 10))
lonlat <- sf::st_sfc(sf::st_polygon(list(ring)), crs = sf::st_crs("EPSG:4326"))
hex_poly <- sf::st_sfc(sf::st_polygon(list(rbind(c(0, 0), c(3, 0), c(3, 2), c(1, 2.5), c(0, 2), c(0, 0)))))

sizes_case <- function(s) list(face = golden_vec(s$face), face_edge = golden_matrix(s$face_edge),
                               vertex = golden_vec(s$vertex))

write_golden("fm_mesh_utils",
             inputs = list(loc = golden_matrix(mesh$loc), tv = golden_matrix(mesh$graph$tv),
                           globe_loc = golden_matrix(globe$loc), globe_tv = golden_matrix(globe$graph$tv),
                           square = golden_matrix(sf::st_coordinates(square)[, 1:2]), ring = golden_matrix(ring),
                           hex = golden_matrix(sf::st_coordinates(hex_poly)[, 1:2])),
             output = list(
                 subdivide = sub_case(fm_subdivide(mesh, 2)),
                 subdivide_segm = segm_case(fm_subdivide(mesh, 2)),
                 subset_segm = segm_case(fm_subset(mesh, c(1, 3, 5:10))),
                 subdivide_s2 = sub_case(fm_subdivide(globe, 1)),
                 subset = mesh_case(fm_subset(mesh, c(1, 3, 5:10))),
                 two = mesh_case(two),
                 components = list(vertex = golden_vec(comp$vertex), triangle = golden_vec(comp$triangle),
                                   info = golden_df(comp$info)),
                 bbox = lapply(fm_bbox(mesh), golden_vec),
                 bbox_s2 = lapply(fm_bbox(globe), golden_vec),
                 centroids = golden_matrix(sf::st_coordinates(fm_centroids(mesh))),
                 centroids_s2 = golden_matrix(sf::st_coordinates(fm_centroids(globe))),
                 contains = lapply(fm_contains(square, mesh, type = "centroid"), golden_vec),
                 contains_vertex = lapply(fm_contains(square, mesh, type = "vertex"), golden_vec),
                 contains_s2 = lapply(fm_contains(lonlat, globe, type = "centroid"), golden_vec),
                 sizes = sizes_case(fm_sizes(mesh)),
                 sizes_cpp = sizes_case(fm_sizes(mesh, method = "Rcpp")),
                 sizes_s2 = sizes_case(fm_sizes(globe)),
                 hexagon = golden_matrix(sf::st_coordinates(fm_hexagon_lattice(hex_poly, edge_len = 0.3))),
                 hexagon_bbox = golden_matrix(sf::st_coordinates(fm_hexagon_lattice(hex_poly, edge_len = 0.25,
                                                                                    align = "bbox"))),
                 hex_centroid = golden_vec(sf::st_coordinates(sf::st_centroid(hex_poly))),
                 hexagon_centroid = golden_matrix(sf::st_coordinates(fm_hexagon_lattice(hex_poly, edge_len = 0.2,
                                                                                        align = "centroid")))),
             description = "fmesher's mesh utilities: subdivide, subset, components, bbox, centroids, contains, sizes, hexagon lattices")
