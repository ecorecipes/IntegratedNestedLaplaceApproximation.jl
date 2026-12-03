## R-INLA's graph files (inla.read.graph, inla.write.graph, inla.geobugs2inla):
## the bytes inla.write.graph writes in its ASCII and binary modes and
## inla.geobugs2inla writes, and the graphs inla.read.graph reads from them,
## from a matrix, and from ASCII files written by hand (0-based, with
## comments, nodes out of order). A graph of 8 nodes: two components and an
## isolated node. The files go to a directory of the working directory,
## removed at the end.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(Matrix))

dir <- "graph_files_work"
dir.create(dir, showWarnings = FALSE)
path <- function(name) file.path(dir, name)
text <- function(file) readChar(file, file.info(file)$size, useBytes = TRUE)
ints <- function(file) readBin(file, integer(), n = file.info(file)$size %/% 4L)
read <- function(g) list(nbs = lapply(g$nbs, as.integer), cc = as.integer(g$cc$id))

i <- c(1, 1, 2, 3, 5, 6)
j <- c(2, 3, 4, 4, 6, 7)
G <- sparseMatrix(i = c(i, j), j = c(j, i), x = 1, dims = c(8, 8))
INLA::inla.write.graph(G, path("ascii.graph"), mode = "ascii")
INLA::inla.write.graph(G, path("binary.graph"))

writeLines(c("# a 0-based graph", "4", "0 2 1 2   # node 0", "1 1 0", "", "2\t1 0", "3 0"), path("zero.graph"))
writeLines(c("5", "3 1 2", "2 2 1 3", "5 0 1 1 2", "4 0"), path("unordered.graph"))

adj <- c(2, 3, 1, 1, 5, 4)
num <- c(2, 1, 1, 1, 1)
INLA::inla.geobugs2inla(adj, num, path("geobugs.graph"))

write_golden("graph_files",
             inputs = list(i = i, j = j, n = 8, adj = adj, num = num,
                           zero = text(path("zero.graph")), unordered = text(path("unordered.graph"))),
             output = list(ascii = text(path("ascii.graph")), binary = ints(path("binary.graph")),
                           geobugs = text(path("geobugs.graph")),
                           read_matrix = read(INLA::inla.read.graph(G)),
                           read_ascii = read(INLA::inla.read.graph(path("ascii.graph"))),
                           read_binary = read(INLA::inla.read.graph(path("binary.graph"))),
                           read_zero = read(INLA::inla.read.graph(path("zero.graph"))),
                           read_unordered = read(INLA::inla.read.graph(path("unordered.graph"))),
                           read_geobugs = read(INLA::inla.read.graph(path("geobugs.graph")))),
             description = "R-INLA's graph files: inla.write.graph, inla.read.graph, inla.geobugs2inla")
unlink(dir, recursive = TRUE)
