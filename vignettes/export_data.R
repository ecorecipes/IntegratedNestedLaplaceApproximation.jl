## Export the datasets that the vignettes take from R packages to CSV, into
## the directories of the vignettes that use them, so that the Julia and R
## vignettes read identical inputs. Run from this directory, for every
## vignette or for the ones named:
##   Rscript export_data.R
##   Rscript export_data.R 03_disease_mapping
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

exports <- list(
    "01_glmm" = function() {
        data(Seeds, package = "INLA")
        out(Seeds, "01_glmm", "seeds.csv")
    },
    "03_disease_mapping" = function() {
        data(Germany, package = "INLA")
        out(Germany, "03_disease_mapping", "germany.csv")
        out(graph_edges(system.file("demodata/germany.graph", package = "INLA")), "03_disease_mapping",
            "germany_graph.csv")
        out(germany_map(), "03_disease_mapping", "germany_map.csv", quote = FALSE)
    },
    "04_survival" = function() {
        data(Kidney, package = "INLA")
        out(Kidney, "04_survival", "kidney.csv")
    },
    "08_criteria_sampling" = function() {
        ## Epil with the centred covariates of R-INLA's example, computed here
        ## so that both sides read the same values.
        data(Epil, package = "INLA")
        center <- function(x) x - mean(x)
        Epil$CTrt <- center(Epil$Trt)
        Epil$ClBase4 <- center(log(Epil$Base / 4))
        Epil$CV4 <- center(Epil$V4)
        Epil$ClAge <- center(log(Epil$Age))
        Epil$CBT <- center(Epil$Trt * Epil$ClBase4)
        out(Epil, "08_criteria_sampling", "epil.csv")
    },
    "30_seasonal_time_series" = function() {
        data(Tokyo, Drivers, package = "INLA")
        out(Tokyo, "30_seasonal_time_series", "tokyo.csv")
        out(Drivers, "30_seasonal_time_series", "drivers.csv")
    },
    "52_spde_intro" = function() {
        data(SPDEtoy, package = "INLA")
        out(SPDEtoy, "52_spde_intro", "spdetoy.csv")
    }
)
## inlabru's datasets (GPL >= 2) for 06 and 07 are not redistributed: their
## R vignettes write them to CSV when they are rendered.

which <- commandArgs(trailingOnly = TRUE)
if (length(which) == 0) which <- names(exports)
unknown <- setdiff(which, names(exports))
if (length(unknown)) stop("no exports for ", paste(unknown, collapse = ", "))
for (name in which) exports[[name]]()
