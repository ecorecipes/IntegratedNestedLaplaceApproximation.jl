## Export the North Carolina SIDS data of spData (CC0) and the neighbourhood
## graph of its counties to CSV, for the vignette and its R companion. Run
## from this directory:
##   Rscript data.R
## Provenance and licence: README.md.
suppressPackageStartupMessages({
    library(sf)
    library(spdep)
})

nc <- st_read(system.file("shapes/sids.gpkg", package = "spData"), quiet = TRUE)
columns <- c("NAME", "FIPS", "BIR74", "SID74", "NWBIR74", "BIR79", "SID79", "NWBIR79")
write.csv(st_drop_geometry(nc)[, columns], "sids.csv", row.names = FALSE)

## Counties are neighbours if their polygons share a boundary point (spdep's
## default queen contiguity); the graph is stored as its edges i < j.
nb <- poly2nb(nc)
edges <- do.call(rbind, lapply(seq_along(nb), function(i) {
    j <- nb[[i]]
    j <- j[j > i]
    if (length(j)) cbind(i = i, j = j)
}))
write.csv(edges, "sids_graph.csv", row.names = FALSE)
