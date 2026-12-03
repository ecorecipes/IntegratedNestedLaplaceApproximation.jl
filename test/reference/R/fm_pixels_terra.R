## fmesher's fm_pixels(format = "terra"): the SpatRaster of the pixels kept,
## for a mesh mask and a polygon mask on fmexample's mesh: its extent, its
## numbers of rows and columns, its layer's name and values (rows from the
## top, each from the left; NA for pixels left out).
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages({
    library(fmesher)
    library(sf)
    library(terra)
})

mesh <- fmexample$mesh
boundary <- sf::st_sfc(sf::st_polygon(list(rbind(c(-2, -3), c(3, -2), c(2, 3), c(-3, 1), c(-2, -3)))))
raster_case <- function(r) {
    e <- as.vector(terra::ext(r))
    list(extent = golden_vec(e), nrow = terra::nrow(r), ncol = terra::ncol(r), names = names(r),
         values = golden_vec(as.numeric(terra::values(r)[, 1])))
}
write_golden("fm_pixels_terra",
             inputs = list(loc = golden_matrix(mesh$loc), tv = golden_matrix(mesh$graph$tv),
                           boundary = golden_matrix(sf::st_coordinates(boundary)[, 1:2])),
             output = list(mesh = raster_case(fm_pixels(mesh, dims = c(40, 30), format = "terra")),
                           boundary = raster_case(fm_pixels(mesh, dims = c(25, 35), mask = boundary, format = "terra"))),
             description = "fm_pixels(format = \"terra\"): the rasters of the pixels kept")
