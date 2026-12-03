## The scale.model constant of a Besag effect on a real graph, as R-INLA's C
## program uses it (inla_besag_scale): R-INLA's Scotland graph (56 districts,
## one connected component), read back from the prior precision matrix of a
## stored configuration, Qprior = exp(theta) c R.
##   latent_besag_scale_scotland: the graph's edges and c.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(Matrix))

g <- inla.read.graph(system.file("demodata/scotland.graph", package = "INLA"))
edges <- do.call(rbind, lapply(seq_len(g$n), function(i) {
    j <- g$nbs[[i]]
    j <- j[j > i]
    if (length(j)) cbind(i = i, j = j) else NULL
}))
set.seed(20261126)
d <- data.frame(y = rpois(g$n, 10), id = seq_len(g$n))
r <- golden_inla(y ~ 1 + f(id, model = "besag", graph = g, scale.model = TRUE), data = d, family = "poisson",
                 rerun = FALSE)
k <- r$misc$configs$config[[1]]
Qprior <- k$Qprior                      # upper triangle
i <- edges[1, "i"]
j <- edges[1, "j"]
scale <- -Qprior[min(i, j), max(i, j)] / exp(k$theta[1])
write_golden("latent_besag_scale_scotland",
             inputs = list(n = g$n, edges = list(i = edges[, "i"], j = edges[, "j"])),
             output = list(scale = scale, theta = unname(k$theta)),
             description = "scale.model constant of a besag effect on R-INLA's Scotland graph, from Qprior")
