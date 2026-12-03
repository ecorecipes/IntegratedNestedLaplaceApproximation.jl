## Export the classic R-INLA datasets used by the vignettes to CSV, into the
## directories of the vignettes that use them, so that the Julia vignettes
## and their R companions read identical inputs. Run from this directory:
##   INLA_REFERENCE_SETUP=/path/to/setup.R Rscript export_data.R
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

data(Seeds, Tokyo, Drivers, Germany, Kidney, SPDEtoy, Epil, package = "INLA")
out(Seeds, "01_glmm", "seeds.csv")
out(Tokyo, "02_time_series", "tokyo.csv")
out(Drivers, "02_time_series", "drivers.csv")
out(Germany, "03_disease_mapping", "germany.csv")
out(graph_edges(system.file("demodata/germany.graph", package = "INLA")), "03_disease_mapping", "germany_graph.csv")
out(Kidney, "04_survival", "kidney.csv")
out(SPDEtoy, "05_spde", "spdetoy.csv")
## Epil with the centred covariates of R-INLA's example, computed here so
## that both sides read the same values.
center <- function(x) x - mean(x)
Epil$CTrt <- center(Epil$Trt)
Epil$ClBase4 <- center(log(Epil$Base / 4))
Epil$CV4 <- center(Epil$V4)
Epil$ClAge <- center(log(Epil$Age))
Epil$CBT <- center(Epil$Trt * Epil$ClBase4)
out(Epil, "08_criteria_sampling", "epil.csv")

## inlabru's datasets (GPL >= 2) for 06 and 07 are not redistributed: their
## R companions write them to CSV when they are rendered.
