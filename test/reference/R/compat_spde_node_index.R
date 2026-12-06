## An SPDE term indexed by node, without a stack: R-INLA's f(i, model = spde)
## with the data at the mesh's nodes (i = 1, ..., n). Gaussian observations of
## a smooth surface at every node of a mesh of the SPDEtoy domain (vignette
## 05's, coarser), with an intercept and a PC-prior Matérn field.
##
## Usage (from the package root):
##   Rscript test/reference/R/compat_spde_node_index.R
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(fmesher))
set.seed(20261206)

domain <- cbind(c(0, 1, 1, 0.7, 0), c(0, 0, 0.7, 1, 1))
mesh <- fm_mesh_2d_inla(loc.domain = domain, max.edge = c(0.15, 0.3))
spde <- inla.spde2.pcmatern(mesh, alpha = 2, prior.range = c(0.3, 0.5), prior.sigma = c(1, 0.01))
s <- mesh$loc[, 1:2]
y <- round(1 + sin(3 * s[, 1]) * cos(2 * s[, 2]) + rnorm(mesh$n, sd = 0.3), 4)
r <- golden_inla(y ~ 1 + f(i, model = spde), data = data.frame(y = y, i = seq_len(mesh$n)),
                 control.compute = list(dic = TRUE))
out <- golden_extract(r)
out[c("marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar", "joint_hyper",
      "configs")] <- NULL
write_golden("compat_spde_node_index",
             inputs = list(y = y, mesh_loc = golden_matrix(s), mesh_tv = golden_matrix(mesh$graph$tv)),
             output = out,
             description = "Gaussian data at every node of a mesh, y ~ 1 + f(i, model = spde) without a stack")
