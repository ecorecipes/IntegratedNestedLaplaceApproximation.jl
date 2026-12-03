## Data for the 17_spde_book vignette, exported from R-INLA's datasets (MIT
## licence; see README.md for their sources), and a simulated space-time
## dataset. Run from this directory:
##   INLA_REFERENCE_SETUP=/path/to/setup.R Rscript data.R
## The Julia vignette and its R companion both read these files. Numbers are
## written with write.csv's 15 significant digits: R parses such decimals
## exactly (correctly rounded), as Julia does, but not always 17-digit ones,
## so both sides read the same doubles.
if (nzchar(Sys.getenv("INLA_REFERENCE_SETUP"))) source(Sys.getenv("INLA_REFERENCE_SETUP"))
suppressPackageStartupMessages({
    library(INLA)
    library(sf)
})
data(PRprec, PRborder, Leuk, package = "INLA")

out <- function(df, file) {
    write.csv(df, file, row.names = FALSE, quote = FALSE)
    cat("wrote", file, "\n")
}

## Paraná: the mean daily precipitation (mm) in January 2011 at 616 weather
## stations (six recorded nothing that month: NA), with the distance (km,
## along great circles) to the coast, the segment PRborder[1034:1078, ] of
## the state's border, as in Krainski et al. (2019, section 2.6).
precipitation <- rowMeans(PRprec[, 3 + 1:31], na.rm = TRUE)
precipitation[is.nan(precipitation)] <- NA
coast <- PRborder[1034:1078, ]
ocean_distance <- apply(sp::spDists(as.matrix(PRprec[, 1:2]), coast, longlat = TRUE), 1, min)
out(data.frame(longitude = PRprec$Longitude, latitude = PRprec$Latitude, altitude = PRprec$Altitude,
               precipitation = precipitation, ocean_distance = ocean_distance), "parana.csv")
out(data.frame(longitude = PRborder[, 1], latitude = PRborder[, 2]), "parana_border.csv")

## Leukaemia survival in north-west England: survival time (days), censoring
## indicator (1: death), residence (coordinates scaled to the unit square),
## age, sex, white blood cell count, Townsend deprivation index, and district.
out(Leuk[, c("time", "cens", "xcoord", "ycoord", "age", "sex", "wbc", "tpi", "district")], "leuk.csv")
## The outline of the 24 districts, for maps: their union, simplified to
## within 0.002 (the boundaries have 23,273 vertices), one row per vertex,
## with the polygon and the ring of the polygon (1: outer) it belongs to.
outline <- st_simplify(st_union(st_as_sf(nwEngland)), dTolerance = 0.002)
xy <- st_coordinates(outline)
out(data.frame(polygon = xy[, "L2"], ring = xy[, "L1"], x = xy[, "X"], y = xy[, "Y"]), "nwengland.csv")

## A space-time field simulated at the Paraná stations, as in Krainski et al.
## (2019, section 7.1): at each of k = 12 times a Matérn field (nu = 1,
## variance 1, kappa = 1, so range sqrt(8)), evolving in time as an AR(1)
## process with correlation 0.7; the response adds the effect -1, 0 or 1 of
## a random covariate w with levels A, B, C, and Gaussian noise with sd 0.1.
## The field is simulated exactly (with the Matérn covariance) at the
## distinct station locations. Half the rows, at random, are observed; the
## others are held out for validation. The response is rounded to 4 decimals.
set.seed(1)
k <- 12
rho <- 0.7
coords <- as.matrix(PRprec[, c("Longitude", "Latitude")])
n <- nrow(coords)
key <- paste(coords[, 1], coords[, 2])
site <- match(key, unique(key))
d <- as.matrix(dist(coords[!duplicated(key), ]))
C <- ifelse(d > 0, d * besselK(d, 1), 1)
innovations <- t(chol(C)) %*% matrix(rnorm(nrow(C) * k), nrow(C), k)
field <- innovations
for (j in 2:k) field[, j] <- rho * field[, j - 1] + sqrt(1 - rho^2) * innovations[, j]
w <- factor(sample(LETTERS[1:3], n * k, replace = TRUE))
y <- c(-1, 0, 1)[unclass(w)] + as.vector(field[site, ]) + rnorm(n * k, 0, 0.1)
observed <- seq_len(n * k) %in% sample(n * k, n * k / 2)
out(data.frame(station = rep(seq_len(n), k), time = rep(seq_len(k), each = n), w = w,
               y = sprintf("%.4f", y), observed = observed), "spacetime.csv")
