## Export the datasets that the vignettes take from R packages to CSV, into
## the directories of the vignettes that use them, so that the Julia and R
## vignettes read identical inputs. Run from this directory, for every
## vignette or for the ones named:
##   Rscript export_data.R
##   Rscript export_data.R 44_disease_mapping
## Provenance and licences are listed in README.md.
if (nzchar(Sys.getenv("INLA_REFERENCE_SETUP"))) source(Sys.getenv("INLA_REFERENCE_SETUP"))
suppressPackageStartupMessages(library(INLA))

out <- function(df, dir, file, quote = TRUE) {
    dir.create(dir, showWarnings = FALSE)
    path <- file.path(dir, file)
    write.csv(df, path, row.names = FALSE, quote = quote)
    cat("wrote", path, "\n")
}

## The edges (i < j) of an R-INLA graph file.
graph_edges <- function(file) {
    g <- inla.read.graph(file)
    edges <- do.call(rbind, lapply(seq_len(g$n), function(i) {
        j <- g$nbs[[i]]
        j <- j[j > i]
        if (length(j)) cbind(i = i, j = j)
    }))
    as.data.frame(edges)
}

## The boundaries of the districts of R-INLA's Germany data, from the map
## that R-INLA ships with it (demodata/Bym.map, in the districts' order):
## one row per vertex, the rings of a district numbered in order.
germany_map <- function() {
    map <- new.env()
    sys.source(system.file("demodata/Bym.map", package = "INLA"), envir = map)
    do.call(rbind, lapply(seq_along(map$germany), function(k) {
        m <- map$germany[[k]]
        ring <- cumsum(is.na(m[, 2])) + 1
        keep <- !is.na(m[, 2])
        data.frame(region = k, ring = ring[keep], x = m[keep, 2], y = m[keep, 3])
    }))
}

## R-INLA's Epil with the centred covariates of its example, computed here so
## that both languages read the same values.
epil <- function() {
    data(Epil, package = "INLA")
    center <- function(x) x - mean(x)
    Epil$CTrt <- center(Epil$Trt)
    Epil$ClBase4 <- center(log(Epil$Base / 4))
    Epil$CV4 <- center(Epil$V4)
    Epil$ClAge <- center(log(Epil$Age))
    Epil$CBT <- center(Epil$Trt * Epil$ClBase4)
    Epil
}

## spData's North Carolina SIDS data (CC0): births, SIDS deaths and non-white
## births by county, 1974-78, with the proportion of non-white births and the
## expected deaths (births times the overall rate).
nc_sids <- function() {
    data(nc.sids, package = "spData")
    sids <- data.frame(county = rownames(nc.sids), id = nc.sids$CNTY.ID, births = nc.sids$BIR74,
                       deaths = nc.sids$SID74, nonwhite = nc.sids$NWBIR74)
    sids$nonwhite_prop <- sids$nonwhite / sids$births
    sids$expected <- sids$births * sum(sids$deaths) / sum(sids$births)
    sids
}

## The Metro Interstate Traffic Volume data (Hogue 2019; UCI, CC BY 4.0):
## hourly westbound traffic on I-94 between Minneapolis and St Paul, with the
## weather and holidays. Ninety days of hours from 3 October 2012, one row per
## hour: the first record of an hour that has several (one per weather
## condition), and the hours without a record kept, with no volume and the
## weather of the last hour recorded. The volume is in thousands of vehicles,
## the temperature in degrees Celsius, and a holiday covers its whole day.
metro_traffic <- function(dir) {
    zip <- file.path(dir, "metro_traffic.zip")
    download.file("https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip", zip,
                  mode = "wb", quiet = TRUE)
    con <- unz(zip, "Metro_Interstate_Traffic_Volume.csv.gz", "rb")
    raw <- readBin(con, "raw", 1e7)
    close(con)
    unlink(zip)
    d <- read.csv(text = rawToChar(memDecompress(raw, "gzip")), stringsAsFactors = FALSE)
    d$time <- as.POSIXct(d$date_time, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
    d <- d[!duplicated(d$time), ]
    hours <- seq(as.POSIXct("2012-10-03", tz = "UTC"), by = "hour", length.out = 90 * 24)
    rows <- match(hours, d$time)
    recorded <- !is.na(rows)
    last <- rows[cummax(seq_along(hours) * recorded)]
    holidays <- format(d$time[d$holiday != "None"], "%Y-%m-%d")
    data.frame(time = seq_along(hours), date = format(hours, "%Y-%m-%d"), hour = as.integer(format(hours, "%H")),
               weekday = as.integer(format(hours, "%u")),
               holiday = as.integer(format(hours, "%Y-%m-%d") %in% holidays),
               temp = round(d$temp[last] - 273.15, 2), clouds = d$clouds_all[last], weather = d$weather_main[last],
               volume = ifelse(recorded, d$traffic_volume[rows] / 1000, NA))
}

exports <- list(
    "01_inla_basics" = function() {
        data(Surg, package = "INLA")
        out(Surg, "01_inla_basics", "surg.csv")
    },
    ## spData's North Carolina SIDS data (CC0) for both periods, 1974-78 and
    ## 1979-84, one row per county and period, with the proportion of
    ## non-white births and the expected deaths (births times the rate of
    ## both periods together).
    "03_glm" = function() {
        data(nc.sids, package = "spData")
        sids <- data.frame(county = rep(rownames(nc.sids), 2), id = rep(nc.sids$CNTY.ID, 2),
                           period = rep(c("1974-78", "1979-84"), each = nrow(nc.sids)),
                           births = c(nc.sids$BIR74, nc.sids$BIR79), deaths = c(nc.sids$SID74, nc.sids$SID79),
                           nonwhite = c(nc.sids$NWBIR74, nc.sids$NWBIR79))
        sids$nonwhite_prop <- sids$nonwhite / sids$births
        sids$expected <- sids$births * sum(sids$deaths) / sum(sids$births)
        out(sids, "03_glm", "sids.csv")
    },
    "04_posterior_marginals" = function() {
        out(epil(), "04_posterior_marginals", "epil.csv")
    },
    "05_predictor_matrix" = function() {
        data(Tokyo, package = "INLA")
        out(Tokyo, "05_predictor_matrix", "tokyo.csv")
    },
    ## R-INLA's Munich rents (the names' dots as underscores, so that both
    ## languages use the same names) and the neighbours of its districts.
    "07_scaling_igmrf" = function() {
        data(Munich, package = "INLA")
        names(Munich) <- gsub(".", "_", names(Munich), fixed = TRUE)
        out(Munich, "07_scaling_igmrf", "munich.csv")
        out(graph_edges(system.file("demodata/munich.graph", package = "INLA")), "07_scaling_igmrf",
            "munich_graph.csv")
    },
    ## R-INLA's Salm, with the covariate log(dose + 10) of the BUGS example
    ## computed here, so that both languages read the same values.
    "08_prior_sensitivity" = function() {
        data(Salm, package = "INLA")
        Salm$ldose <- log(Salm$dose + 10)
        out(Salm, "08_prior_sensitivity", "salm.csv")
    },
    "80_integration_strategies" = function() {
        out(epil(), "80_integration_strategies", "epil.csv")
    },
    "09_model_criteria" = function() {
        out(epil(), "09_model_criteria", "epil.csv")
        out(nc_sids(), "09_model_criteria", "sids.csv")
    },
    ## Not a package's data: the temporal example of Adin et al. (2024,
    ## Section 3.1), simulated with the seed and calls of the paper's code, so
    ## that the series is the one analysed there.
    "10_cross_validation" = function() {
        set.seed(123)
        n <- 2000
        rho <- 0.9
        radiation <- as.numeric(arima.sim(model = list(ar = rho), n = n, sd = sqrt(1 - rho^2)))
        temperature <- 30 + radiation + rnorm(n, sd = 0.05)
        out(data.frame(time = seq_len(n), radiation = radiation, radiation_sq = sign(radiation) * radiation^2,
                       temperature = temperature), "10_cross_validation", "temperature.csv")
    },
    "12_glmm_binomial" = function() {
        data(Seeds, package = "INLA")
        out(Seeds, "12_glmm_binomial", "seeds.csv")
    },
    ## boot's nitrofen (licence "Unlimited") in long form: one row per flea
    ## (id) and brood.
    "15_glmm_counts_binary" = function() {
        data(nitrofen, package = "boot")
        out(data.frame(id = rep(seq_len(nrow(nitrofen)), each = 3), conc = rep(nitrofen$conc, each = 3),
                       brood = rep(1:3, nrow(nitrofen)),
                       live = as.vector(t(as.matrix(nitrofen[, c("brood1", "brood2", "brood3")])))),
            "15_glmm_counts_binary", "nitrofen.csv")
    },
    ## R-INLA's BivMetaAnalysis as one row per study: its rows come in pairs,
    ## the diseased patients (true positives of N) and then the others (true
    ## negatives of N), which give the study's 2 x 2 table.
    "17_meta_analysis" = function() {
        data(BivMetaAnalysis, package = "INLA")
        b <- BivMetaAnalysis
        diseased <- b[seq(1, nrow(b), by = 2), ]
        healthy <- b[seq(2, nrow(b), by = 2), ]
        stopifnot(all(diseased$lag.tp + diseased$ct.tp + diseased$mr.tp == 1),
                  all(healthy$lag.tn + healthy$ct.tn + healthy$mr.tn == 1),
                  all(diseased$lag.tp == healthy$lag.tn), all(diseased$ct.tp == healthy$ct.tn))
        test <- ifelse(diseased$lag.tp == 1, "LAG", ifelse(diseased$ct.tp == 1, "CT", "MR"))
        out(data.frame(study = seq_len(nrow(diseased)), test = test, tp = diseased$Y, fn = diseased$N - diseased$Y,
                       tn = healthy$Y, fp = healthy$N - healthy$Y), "17_meta_analysis", "bivmeta.csv")
    },
    ## R-INLA's fisher steps (demodata/data_fisher2.rds), with the distance
    ## to the centre standardised here (as scale() does), so that both
    ## languages read the same values.
    "18_conditional_logit" = function() {
        fisher <- as.data.frame(readRDS(system.file("demodata/data_fisher2.rds", package = "INLA")))
        fisher$landuse <- as.integer(as.character(fisher$landuse))
        fisher$dist <- as.numeric(scale(fisher$dist_cent))
        out(fisher[c("id", "sex", "stratum", "y", "landuse", "dist_cent", "dist")], "18_conditional_logit",
                       "fisher.csv")
    },
    ## R-INLA's Salm again (as for 08), with log(dose + 10).
    "19_overdispersion" = function() {
        data(Salm, package = "INLA")
        Salm$ldose <- log(Salm$dose + 10)
        out(Salm, "19_overdispersion", "salm.csv")
    },
    "23_quantile_regression" = function() {
        data(Scotland, package = "INLA")
        out(Scotland, "23_quantile_regression", "scotland.csv")
        out(graph_edges(system.file("demodata/scotland.graph", package = "INLA")), "23_quantile_regression",
            "scotland_graph.csv")
    },
    "30_seasonal_time_series" = function() {
        data(Tokyo, Drivers, package = "INLA")
        out(Tokyo, "30_seasonal_time_series", "tokyo.csv")
        out(Drivers, "30_seasonal_time_series", "drivers.csv")
    },
    "32_dynamic_regression" = function() {
        out(metro_traffic("32_dynamic_regression"), "32_dynamic_regression", "traffic.csv")
    },
    "44_disease_mapping" = function() {
        data(Germany, package = "INLA")
        out(Germany, "44_disease_mapping", "germany.csv")
        out(graph_edges(system.file("demodata/germany.graph", package = "INLA")), "44_disease_mapping",
            "germany_graph.csv")
        out(germany_map(), "44_disease_mapping", "germany_map.csv", quote = FALSE)
    },
    "52_spde_intro" = function() {
        data(SPDEtoy, package = "INLA")
        out(SPDEtoy, "52_spde_intro", "spdetoy.csv")
    },
    "53_meshes" = function() {
        data(SPDEtoy, PRprec, PRborder, package = "INLA")
        out(SPDEtoy, "53_meshes", "spdetoy.csv")
        out(data.frame(longitude = PRprec$Longitude, latitude = PRprec$Latitude, altitude = PRprec$Altitude),
            "53_meshes", "parana_stations.csv")
        out(data.frame(longitude = PRborder[, 1], latitude = PRborder[, 2]), "53_meshes", "parana_border.csv")
    },
    "55_geostat_rainfall" = function() {
        data(PRprec, PRborder, package = "INLA")
        suppressPackageStartupMessages(library(sf))
        ## The coast: the segment PRborder[1034:1078, ] of the border, as in
        ## Krainski et al. (2019, section 2.8); distances along great circles.
        coast <- st_sfc(st_linestring(PRborder[1034:1078, ]), crs = 4326)
        ocean_distance <- function(longitude, latitude) {
            points <- st_as_sf(data.frame(longitude, latitude), coords = 1:2, crs = 4326)
            as.numeric(st_distance(points, coast)) / 1000
        }
        january <- rowMeans(PRprec[, 3 + 1:31], na.rm = TRUE)
        january[is.nan(january)] <- NA
        out(data.frame(longitude = PRprec$Longitude, latitude = PRprec$Latitude, altitude = PRprec$Altitude,
                       january = january, ocean_distance = ocean_distance(PRprec$Longitude, PRprec$Latitude),
                       jan3 = PRprec$d0103), "55_geostat_rainfall", "parana_rain.csv")
        out(data.frame(longitude = PRborder[, 1], latitude = PRborder[, 2],
                       coast = seq_len(nrow(PRborder)) %in% 1034:1078), "55_geostat_rainfall", "parana_border.csv")
        ## The centres of 0.1-degree pixels covered by the state (planar).
        grid <- expand.grid(longitude = seq(-54.65, -48.05, by = 0.1), latitude = seq(-26.75, -22.55, by = 0.1))
        state <- st_sfc(st_polygon(list(PRborder)))
        inside <- lengths(st_covered_by(st_as_sf(grid, coords = 1:2), state)) > 0
        grid <- grid[inside, ]
        out(data.frame(grid, ocean_distance = ocean_distance(grid$longitude, grid$latitude)),
            "55_geostat_rainfall", "parana_grid.csv")
    },
    "57_spacetime_spde" = function() {
        data(PRprec, PRborder, package = "INLA")
        out(data.frame(longitude = PRprec$Longitude, latitude = PRprec$Latitude), "57_spacetime_spde",
            "parana_stations.csv")
        out(data.frame(longitude = PRborder[, 1], latitude = PRborder[, 2]), "57_spacetime_spde", "parana_border.csv")
        ## A space-time field simulated at the Paraná stations, as in Krainski et
        ## al. (2019, section 7.1): at each of k = 12 times a Matérn field (nu = 1,
        ## variance 1, kappa = 1, so range sqrt(8)), evolving in time as an AR(1)
        ## process with correlation 0.7; the response adds the effect -1, 0 or 1
        ## of a random covariate w with levels A, B, C, and Gaussian noise with sd
        ## 0.1. The field is simulated exactly (with the Matérn covariance) at the
        ## distinct station locations. Half the rows, at random, are observed;
        ## the others are held out for validation. The response is rounded to 4
        ## decimals.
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
                       y = sprintf("%.4f", y), observed = observed), "57_spacetime_spde", "spacetime.csv",
            quote = FALSE)
    },
    "49_multivariate_areal" = function() {
        suppressPackageStartupMessages({library(sf); library(spdep)})
        nc <- st_read(system.file("shapes/sids.gpkg", package = "spData"), quiet = TRUE)
        columns <- c("NAME", "FIPS", "BIR74", "SID74", "NWBIR74", "BIR79", "SID79", "NWBIR79")
        out(st_drop_geometry(nc)[, columns], "49_multivariate_areal", "sids.csv")
        ## Counties are neighbours if their polygons share a boundary point
        ## (spdep's queen contiguity); the graph is stored as its edges i < j.
        nb <- poly2nb(nc)
        edges <- do.call(rbind, lapply(seq_along(nb), function(i) {
            j <- nb[[i]]
            j <- j[j > i]
            if (length(j)) cbind(i = i, j = j)
        }))
        out(as.data.frame(edges), "49_multivariate_areal", "sids_graph.csv")
        ## The counties' boundaries, one row per vertex.
        xy <- st_coordinates(st_cast(st_geometry(nc), "MULTIPOLYGON"))
        out(data.frame(county = xy[, "L3"], part = xy[, "L2"], ring = xy[, "L1"], x = xy[, "X"], y = xy[, "Y"]),
            "49_multivariate_areal", "nc_map.csv")
    },
    ## Leukaemia survival in north-west England (survival time in days,
    ## censoring indicator, residence scaled to the unit square, age, sex,
    ## white blood cell count, Townsend deprivation index, district) and the
    ## outline of its 24 districts: their union, simplified to within 0.002,
    ## one row per vertex, with its polygon and ring (1: outer). As old 17's.
    "41_spatial_survival" = function() {
        data(Leuk, package = "INLA")
        out(Leuk[, c("time", "cens", "xcoord", "ycoord", "age", "sex", "wbc", "tpi", "district")],
            "41_spatial_survival", "leuk.csv", quote = FALSE)
        outline <- sf::st_simplify(sf::st_union(sf::st_as_sf(nwEngland)), dTolerance = 0.002)
        xy <- sf::st_coordinates(outline)
        out(data.frame(polygon = xy[, "L2"], ring = xy[, "L1"], x = xy[, "X"], y = xy[, "Y"]),
            "41_spatial_survival", "nwengland.csv", quote = FALSE)
    },
    ## The 100 counties of North Carolina, from spData's sids.gpkg (CC0), in
    ## kilometres in the state's plane coordinates (NAD83 / North Carolina,
    ## EPSG:32119), rounded to metres: one row per vertex, with the county's
    ## number and name, its polygon and its ring (1: outer).
    "62_change_of_support" = function() {
        nc <- sf::st_read(system.file("shapes/sids.gpkg", package = "spData"), quiet = TRUE)
        xy <- sf::st_coordinates(sf::st_transform(nc, 32119))
        out(data.frame(county = xy[, "L3"], name = nc$NAME[xy[, "L3"]], polygon = xy[, "L2"], ring = xy[, "L1"],
                       x = round(xy[, "X"] / 1000, 3), y = round(xy[, "Y"] / 1000, 3)),
            "62_change_of_support", "counties.csv")
    },
    "38_frailty_recurrent" = function() {
        data(Kidney, package = "INLA")
        out(Kidney, "38_frailty_recurrent", "kidney.csv")
    },
    ## spData's North Carolina SIDS data (CC0) for the proper CAR model of
    ## Gomez-Rubio (2020, ch. 11): births and SIDS deaths by county, 1974-78,
    ## and the expected deaths (births times the overall rate); the counties'
    ## neighbours (queen contiguity) as edges i < j, with the weight 1 / lambda
    ## of the adjacency matrix scaled by its largest eigenvalue lambda, written
    ## to 17 significant digits so that both languages read the same double.
    "78_bma_inla_mcmc" = function() {
        suppressPackageStartupMessages({library(sf); library(spdep)})
        nc <- st_read(system.file("shapes/sids.gpkg", package = "spData"), quiet = TRUE)
        sids <- data.frame(county = nc$NAME, births = nc$BIR74, deaths = nc$SID74)
        sids$expected <- sids$births * sum(sids$deaths) / sum(sids$births)
        out(sids, "78_bma_inla_mcmc", "sids.csv")
        nb <- poly2nb(nc)
        lambda <- max(eigen(nb2mat(nb, style = "B"), symmetric = TRUE, only.values = TRUE)$values)
        edges <- do.call(rbind, lapply(seq_along(nb), function(i) {
            j <- nb[[i]]
            j <- j[j > i]
            if (length(j)) data.frame(i = i, j = j)
        }))
        edges$weight <- sprintf("%.17g", 1 / lambda)
        out(edges, "78_bma_inla_mcmc", "sids_graph.csv", quote = FALSE)
    },
    "28_additive_models" = function() {
        data(Munich, package = "INLA")
        names(Munich) <- gsub(".", "_", names(Munich), fixed = TRUE)
        out(Munich, "28_additive_models", "munich.csv")
        file.copy(system.file("demodata/munich.graph", package = "INLA"), file.path("28_additive_models", "munich.graph"),
                  overwrite = TRUE)
        cat("wrote", file.path("28_additive_models", "munich.graph"), "\n")
    },
    ## UCI's Bike Sharing data (CC BY 4.0): daily rentals of Capital Bikeshare
    ## in Washington, DC, 2011-12, with the weather and the calendar
    ## (Fanaee-T and Gama, 2014). Its day.csv is checked in unchanged.
    "33_count_time_series" = function() {
        zip <- file.path("33_count_time_series", "bike_sharing.zip")
        download.file("https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip", zip, mode = "wb",
                      quiet = TRUE)
        unzip(zip, files = "day.csv", exdir = "33_count_time_series")
        unlink(zip)
        cat("wrote", file.path("33_count_time_series", "day.csv"), "\n")
    },
    ## spData's corrected Boston housing data (CC0) on 506 census tracts
    ## (Harrison and Rubinfeld, 1978; Gilley and Pace, 1996), the tracts'
    ## neighbours (queen contiguity, as edges i < j) and their boundaries, one
    ## row per vertex; and spData's Mercer-Hall wheat yields (CC0) on a lattice
    ## of 20 rows and 25 columns of plots, with each plot's row, column and
    ## node in R-INLA's ordering of a lattice (by columns).
    "45_areal_models" = function() {
        suppressPackageStartupMessages({
            library(sf)
            library(spdep)
        })
        boston <- st_read(system.file("shapes/boston_tracts.gpkg", package = "spData"), quiet = TRUE)
        columns <- c("TOWN", "CMEDV", "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE", "DIS", "RAD", "TAX",
                     "PTRATIO", "B", "LSTAT")
        tracts <- data.frame(tract = seq_len(nrow(boston)), st_drop_geometry(boston)[, columns])
        tracts$CHAS <- as.integer(as.character(tracts$CHAS))
        out(tracts, "45_areal_models", "boston.csv")
        nb <- poly2nb(boston)
        edges <- do.call(rbind, lapply(seq_along(nb), function(i) {
            j <- nb[[i]]
            j <- j[j > i]
            if (length(j)) cbind(i = i, j = j)
        }))
        out(as.data.frame(edges), "45_areal_models", "boston_graph.csv")
        xy <- st_coordinates(st_geometry(boston))
        out(data.frame(tract = xy[, "L2"], ring = xy[, "L1"], x = xy[, "X"], y = xy[, "Y"]), "45_areal_models",
            "boston_map.csv")
        wheat <- st_drop_geometry(st_read(system.file("shapes/wheat.gpkg", package = "spData"), quiet = TRUE))
        row <- match(wheat$lat, sort(unique(wheat$lat)))
        column <- match(wheat$lon, sort(unique(wheat$lon)))
        out(data.frame(row = row, column = column, node = INLA::inla.lattice2node(row, column, 20, 25),
                       yield = wheat$yield), "45_areal_models", "wheat.csv")
    },
    ## spData's Columbus, Ohio, data (CC0; Anselin, 1988): residential
    ## burglaries and vehicle thefts per thousand households (CRIME),
    ## household income and housing value (INC, HOVAL, in $1,000) in 49
    ## neighbourhoods in 1980, and the neighbourhoods' centroids (X, Y); the
    ## neighbours' averages of INC and HOVAL under the row-standardised weights
    ## of the original contiguities (col.gal.nb), written once here so that
    ## both languages read the same values; the contiguities, as edges i < j;
    ## and the boundaries, one row per vertex.
    "79_spatial_econometrics" = function() {
        suppressPackageStartupMessages({
            library(sf)
            library(spdep)
        })
        e <- new.env()
        data(columbus, package = "spData", envir = e)
        d <- e$columbus
        nb <- e$col.gal.nb
        W <- nb2mat(nb, style = "W")
        out(data.frame(id = seq_len(nrow(d)), CRIME = d$CRIME, INC = d$INC, HOVAL = d$HOVAL, X = d$X, Y = d$Y,
                       lag_INC = drop(W %*% d$INC), lag_HOVAL = drop(W %*% d$HOVAL)),
            "79_spatial_econometrics", "columbus.csv")
        edges <- do.call(rbind, lapply(seq_along(nb), function(i) {
            j <- nb[[i]]
            j <- j[j > i]
            if (length(j)) cbind(i = i, j = j)
        }))
        out(as.data.frame(edges), "79_spatial_econometrics", "columbus_graph.csv")
        g <- st_read(system.file("shapes/columbus.gpkg", package = "spData"), quiet = TRUE)
        stopifnot(isTRUE(all.equal(g$CRIME, d$CRIME)))
        xy <- st_coordinates(st_geometry(g))
        feature <- xy[, ncol(xy)]
        out(data.frame(id = feature, ring = xy[, "L1"], x = xy[, "X"], y = xy[, "Y"]), "79_spatial_econometrics",
            "columbus_map.csv")
    },
    ## The graph of R-INLA's Germany data, and a triangulation that fmesher
    ## builds from the locations of R-INLA's SPDEtoy data: its vertices and
    ## its triangles (rows of vertex numbers).
    "82_gmrf_toolbox" = function() {
        data(SPDEtoy, package = "INLA")
        out(graph_edges(system.file("demodata/germany.graph", package = "INLA")), "82_gmrf_toolbox",
            "germany_graph.csv")
        mesh <- fmesher::fm_mesh_2d(loc = cbind(SPDEtoy$s1, SPDEtoy$s2), max.edge = c(0.08, 0.2),
                                    offset = c(0.1, 0.3), cutoff = 0.02)
        out(data.frame(x = mesh$loc[, 1], y = mesh$loc[, 2]), "82_gmrf_toolbox", "mesh_vertices.csv")
        out(data.frame(v1 = mesh$graph$tv[, 1], v2 = mesh$graph$tv[, 2], v3 = mesh$graph$tv[, 3]),
            "82_gmrf_toolbox", "mesh_triangles.csv")
    },
    ## spData's North Carolina SIDS data (CC0), 1974-78, with the counties'
    ## neighbours (spdep's queen contiguity, as the edges i < j) and their
    ## boundaries (one row per vertex), as for 49_multivariate_areal.
    "76_user_latent_models" = function() {
        suppressPackageStartupMessages({library(sf); library(spdep)})
        nc <- st_read(system.file("shapes/sids.gpkg", package = "spData"), quiet = TRUE)
        out(st_drop_geometry(nc)[, c("NAME", "FIPS", "BIR74", "SID74", "NWBIR74")], "76_user_latent_models",
            "sids.csv")
        nb <- poly2nb(nc)
        edges <- do.call(rbind, lapply(seq_along(nb), function(i) {
            j <- nb[[i]]
            j <- j[j > i]
            if (length(j)) cbind(i = i, j = j)
        }))
        out(as.data.frame(edges), "76_user_latent_models", "sids_graph.csv")
        xy <- st_coordinates(st_cast(st_geometry(nc), "MULTIPOLYGON"))
        out(data.frame(county = xy[, "L3"], part = xy[, "L2"], ring = xy[, "L1"], x = xy[, "X"], y = xy[, "Y"]),
            "76_user_latent_models", "nc_map.csv")
    },
    ## The serotine bat data of Dambly et al. (2023) from Dryad (CC0;
    ## doi:10.5061/dryad.zgmsbcch5): the presence-absence sites of the NBMP
    ## Field Survey, the presence-only records of the NBN Atlas and the
    ## outline of Great Britain, in kilometres in the data's transverse
    ## Mercator projection (the British National Grid, in km). The file is
    ## checked against the SHA-256 digest that Dryad publishes for it, and
    ## the coordinates are rounded to 6 decimals.
    "73_data_integration" = function() {
        suppressPackageStartupMessages(library(sp))
        dir <- "73_data_integration"
        dir.create(dir, showWarnings = FALSE)
        zip <- file.path(dir, "dryad.zip")
        download.file("https://datadryad.org/api/v2/versions/228428/download", zip, mode = "wb", quiet = TRUE)
        unzip(zip, files = "data_serotine1.RData", exdir = dir)
        file <- file.path(dir, "data_serotine1.RData")
        digest <- unname(tools::sha256sum(file))
        if (digest != "d3b506f4bddbe2724f8bb73334dc3409784466fc8a9388f42fa22479f16566ae") {
            stop("data_serotine1.RData does not match Dryad's digest")
        }
        serotine <- new.env()
        load(file, envir = serotine)
        unlink(c(zip, file))
        pa <- as.data.frame(serotine$obs$PA)
        out(data.frame(x = round(pa$X, 6), y = round(pa$Y, 6), npres = pa$NPres, ntrials = pa$Ntrials),
            "73_data_integration", "presence_absence.csv")
        po <- as.data.frame(serotine$obs$PO)
        out(data.frame(x = round(po$X, 6), y = round(po$Y, 6)), "73_data_integration", "presence_only.csv")
        ring <- serotine$outline@polygons[[1]]@Polygons[[1]]@coords
        out(data.frame(x = round(ring[, 1], 6), y = round(ring[, 2], 6)), "73_data_integration", "outline.csv")
    },
    "81_compact_mode_vb" = function() {
        data(Seeds, package = "INLA")
        out(Seeds, "81_compact_mode_vb", "seeds.csv")
        out(epil(), "81_compact_mode_vb", "epil.csv")
    }
)
## inlabru's datasets (GPL >= 2) for 06 and 07 are not redistributed: their
## R vignettes write them to CSV when they are rendered.

which <- commandArgs(trailingOnly = TRUE)
if (length(which) == 0) which <- names(exports)
unknown <- setdiff(which, names(exports))
if (length(unknown)) stop("no exports for ", paste(unknown, collapse = ", "))
for (name in which) exports[[name]]()
