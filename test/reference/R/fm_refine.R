## fmesher's fm_refine, for refine_mesh: a mesh's vertices triangulated again
## within its boundary and interior segments (fm_segm(mesh, boundary = TRUE)
## and FALSE), in its CRS, and refined: fm_rcdt_2d_inla(loc = mesh$loc,
## boundary, interior, crs, refine). Each case stores the mesh (vertices,
## triangles, and its segments' indices and groups, mesh$segm), with the
## arguments of fm_mesh_2d_inla that built it, and the refined mesh. The last
## case refines a mesh made from vertices and triangles only
## (fm_rcdt_2d_inla(loc, tv, delaunay = FALSE)), whose boundary segments
## fmesher derives from the triangles.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261201)

golden_segm_idx <- function(s) list(idx = golden_matrix(s$idx), grp = golden_vec(s$grp))
golden_mesh <- function(m) list(loc = golden_matrix(m$loc[, 1:2]), tv = golden_matrix(m$graph$tv), n = m$n,
                                bnd = golden_segm_idx(m$segm$bnd), int = golden_segm_idx(m$segm$int))
golden_segm <- function(s) list(loc = golden_matrix(s$loc[, 1:2, drop = FALSE]), idx = golden_matrix(s$idx),
                                grp = golden_vec(s$grp), is_bnd = all(fm_is_bnd(s)))

cases <- list()
refine_case <- function(.name, mesh, refine = NULL, build = NULL) {
    r <- if (is.null(refine)) fm_refine(mesh) else fm_refine(mesh, refine = refine)
    message(.name, ": ", mesh$n, " vertices, refined ", r$n, " vertices, ", nrow(r$graph$tv), " triangles")
    cases[[length(cases) + 1L]] <<- list(name = .name,
                                         inputs = drop_null(list(mesh = golden_mesh(mesh), build = build, refine = refine)),
                                         output = golden_mesh(r))
}

pts <- matrix(runif(60), ncol = 2)
square <- fm_segm(loc = matrix(c(0, 0, 1, 0, 1, 1, 0, 1), ncol = 2, byrow = TRUE), is.bnd = TRUE)
line <- fm_segm(loc = rbind(c(0.2, 0.3), c(0.5, 0.6), c(0.8, 0.4)), is.bnd = FALSE)

## Points, with fmesher's default boundaries in two layers.
mesh <- fm_mesh_2d_inla(loc = pts, max.edge = c(0.3, 0.6))
refine_case("points", mesh, list(max.edge = 0.1), build = list(loc = golden_matrix(pts), max_edge = c(0.3, 0.6)))
refine_case("points_default", mesh, build = list(loc = golden_matrix(pts), max_edge = c(0.3, 0.6)))
## A boundary and an interior line, and a minimum angle.
mesh <- fm_mesh_2d_inla(loc = pts, boundary = square, interior = line, max.edge = 0.3)
refine_case("boundary_interior", mesh, list(max.edge = 0.08, min.angle = 25),
            build = list(loc = golden_matrix(pts), boundary = golden_segm(square), interior = golden_segm(line),
                         max_edge = 0.3))
## Vertices and triangles only.
mesh0 <- fm_rcdt_2d_inla(loc = mesh$loc, tv = mesh$graph$tv, delaunay = FALSE)
refine_case("triangles_only", mesh0, list(max.edge = 0.1))

write_golden("fm_refine", inputs = list(cases = length(cases)), output = cases,
             description = "fm_refine of fm_mesh_2d_inla meshes and of a mesh from vertices and triangles")
