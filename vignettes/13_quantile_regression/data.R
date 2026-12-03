## Export R-INLA's Scottish lip cancer data and its neighbourhood graph to
## CSV, for the vignette and its R companion. Run from this directory:
##   INLA_REFERENCE_SETUP=/path/to/setup.R Rscript data.R
## Provenance and licence: README.md.
if (nzchar(Sys.getenv("INLA_REFERENCE_SETUP"))) source(Sys.getenv("INLA_REFERENCE_SETUP"))
suppressPackageStartupMessages(library(INLA))

data(Scotland, package = "INLA")
write.csv(Scotland, "scotland.csv", row.names = FALSE)

## The graph as its edges i < j.
g <- inla.read.graph(system.file("demodata/scotland.graph", package = "INLA"))
edges <- do.call(rbind, lapply(seq_len(g$n), function(i) {
    j <- g$nbs[[i]]
    j <- j[j > i]
    if (length(j)) cbind(i = i, j = j)
}))
write.csv(edges, "scotland_graph.csv", row.names = FALSE)
