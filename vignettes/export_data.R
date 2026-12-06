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
