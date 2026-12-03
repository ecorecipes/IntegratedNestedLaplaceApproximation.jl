## R-INLA's marginal utilities (inla.smarginal, inla.dmarginal, inla.pmarginal,
## inla.qmarginal, inla.emarginal, inla.hpdmarginal, inla.mmarginal,
## inla.zmarginal, inla.tmarginal) on marginal tables of the poisson_iid_rw1
## golden: pure R post-processing, no new INLA run.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(INLA))

g <- jsonlite::fromJSON(file.path("test", "reference", "golden", "poisson_iid_rw1.json"))$output
tables <- list(
    intercept = g$marginals_fixed[["(Intercept)"]],
    x = g$marginals_fixed[["x"]],
    t5 = g$marginals_random$t[["index.5"]],
    precision = g$marginals_hyperpar[["Precision for t"]],
    log_precision = g$internal_marginals_hyperpar[["Log precision for t"]]
)
probabilities <- c(0, 1e-6, 0.001, 0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975, 0.999, 1)

utilities <- function(table) {
    m <- cbind(x = as.numeric(table$x), y = as.numeric(table$y))
    r <- range(m[, 1])
    points <- c(r[1] - 1, r[1], seq(r[1], r[2], length.out = 23)[2:22] + 1e-3, r[2], r[2] + 1)
    s <- inla.smarginal(m)
    positive <- r[1] > 0
    f_t <- if (positive) function(x) 1 / sqrt(x) else function(x) exp(x)
    tm <- inla.tmarginal(f_t, m)
    z <- inla.zmarginal(m, silent = TRUE)
    h <- inla.hpdmarginal(c(0.5, 0.95), m)
    list(
        x = m[, 1], y = m[, 2],
        smooth_x = s$x, smooth_y = s$y,
        points = points,
        density = sapply(points, function(p) inla.dmarginal(p, m)),
        log_density = sapply(points, function(p) inla.dmarginal(p, m, log = TRUE)),
        cdf = sapply(points, function(p) inla.pmarginal(p, m)),
        probabilities = probabilities,
        quantile = sapply(probabilities, function(p) inla.qmarginal(p, m)),
        e_x = inla.emarginal(function(x) x, m),
        e_x2 = inla.emarginal(function(x) x^2, m),
        e_f = inla.emarginal(f_t, m),
        hpd_low = h[, "low"], hpd_high = h[, "high"],
        mode = inla.mmarginal(m),
        z_mean = z$mean, z_sd = z$sd,
        z_quantiles = c(z$quant0.025, z$quant0.25, z$quant0.5, z$quant0.75, z$quant0.975),
        transform = if (positive) "1/sqrt(x)" else "exp(x)",
        transformed_x = tm[, "x"], transformed_y = tm[, "y"]
    )
}

write_golden("marginal_utilities",
             inputs = list(source = "poisson_iid_rw1", names = names(tables)),
             output = lapply(tables, utilities),
             description = "R-INLA's marginal utilities on marginal tables of the poisson_iid_rw1 golden")
