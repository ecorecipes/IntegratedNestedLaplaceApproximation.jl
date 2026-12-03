## rw2diid (M14): BYM2's construction with a scaled rw2d on a 6 x 5 lattice,
## with R's PC-prior table for phi stored for the Julia tests.
source(file.path("test", "reference", "R", "golden_io.R"))
set.seed(20261205)

nr <- 6
nc <- 5
cells <- expand.grid(row = 1:nr, col = 1:nc)
cells$f <- 1.2 * sin(cells$row) * cos(cells$col / 1.3) + rnorm(nr * nc, sd = 0.3)
cells$node <- cells$row + (cells$col - 1) * nr
obs <- cells[rep(seq_len(nrow(cells)), 2), ]
obs <- obs[-sample(nrow(obs), 10), ]
lat <- data.frame(node = obs$node, y = rpois(nrow(obs), exp(1.5 + obs$f)))
tab <- INLA:::inla.pc.rw2diid.phi(size = c(nr, nc), u = 0.5, alpha = 0.5, return.as.table = TRUE)
xy <- as.numeric(strsplit(sub("^table:", "", tab), "[ \t]+")[[1]])
xy <- xy[!is.na(xy)]
nxy <- length(xy) %/% 2L
r <- golden_inla(y ~ 1 + f(node, model = "rw2diid", nrow = nr, ncol = nc), data = lat, family = "poisson")
write_golden("latent_rw2diid",
             inputs = list(data = as.list(lat), nrow = nr, ncol = nc,
                           phi_prior_table = list(x = xy[1:nxy], y = xy[nxy + 1:nxy])),
             output = golden_extract(r), description = "Poisson, rw2diid on a 6 x 5 lattice (default PC priors)")
