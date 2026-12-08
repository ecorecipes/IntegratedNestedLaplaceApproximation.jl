## The SPDE models' meshes, built once with fmesher as the vignettes build
## them, and written to benchmark/data/ for both engines: as R objects
## (mesh_<name>.rds) and as vertices and triangles (mesh_<name>_loc.csv,
## mesh_<name>_tv.csv, with 17 significant digits), which the Julia side
## imports with TriangleMesh(loc, tv). So both fit on the same mesh.
##
##   Rscript benchmark/meshes.R
suppressPackageStartupMessages({
    library(INLA)
    library(fmesher)
})

here <- local({
    file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
    if (length(file)) dirname(normalizePath(file[1])) else getwd()
})
vignettes <- file.path(here, "..", "vignettes")
data_dir <- file.path(here, "data")
dir.create(data_dir, showWarnings = FALSE)

write_mesh <- function(mesh, name) {
    saveRDS(mesh, file.path(data_dir, paste0("mesh_", name, ".rds")))
    digits <- function(x) sprintf("%.17g", x)
    loc <- data.frame(x = digits(mesh$loc[, 1]), y = digits(mesh$loc[, 2]))
    write.csv(loc, file.path(data_dir, paste0("mesh_", name, "_loc.csv")), row.names = FALSE, quote = FALSE)
    tv <- mesh$graph$tv
    write.csv(data.frame(v1 = tv[, 1], v2 = tv[, 2], v3 = tv[, 3]),
              file.path(data_dir, paste0("mesh_", name, "_tv.csv")), row.names = FALSE)
    cat(sprintf("%-10s %5d vertices %5d triangles\n", name, mesh$n, nrow(tv)))
}

## SPDEtoy (vignette 52)
domain <- cbind(c(0, 1, 1, 0.7, 0), c(0, 0, 0.7, 1, 1))
write_mesh(fm_mesh_2d_inla(loc.domain = domain, max.edge = c(0.092, 0.2)), "spdetoy")

## Paraná rainfall (vignette 55)
rain <- read.csv(file.path(vignettes, "55_geostat_rainfall", "parana_rain.csv"))
coords <- as.matrix(rain[, c("longitude", "latitude")])
hull <- fm_nonconvex_hull(coords, convex = 0.3, concave = 0.3)
write_mesh(fm_mesh_2d_inla(coords, boundary = hull, max.edge = c(0.3, 1), offset = c(1e-5, 1.5), cutoff = 0.1),
           "parana")

## The space-time field at Paraná's gauges (vignette 57)
stations <- read.csv(file.path(vignettes, "57_spacetime_spde", "parana_stations.csv"))
coords <- as.matrix(stations[, c("longitude", "latitude")])
hull <- fm_nonconvex_hull(coords, convex = -0.03, concave = -0.05, resolution = 100)
write_mesh(fm_mesh_2d_inla(boundary = hull, max.edge = c(0.7, 0.7), cutoff = 0.35, offset = c(-0.05, -0.05)),
           "spacetime")

## The log-Gaussian Cox process on (0, 3)² (vignette 72)
square <- cbind(c(0, 3, 3, 0, 0), c(0, 0, 3, 3, 0))
write_mesh(fm_mesh_2d_inla(loc.domain = square, offset = c(0.3, 1), max.edge = c(0.3, 0.7), cutoff = 0.05), "lgcp")
