## R's pnorm and dnorm (R 4.6.2's own nmath) on random arguments, for rmath_cmp.jl.
##   Rscript rmath_r.R <dir>
set.seed(1); x <- c(rnorm(5000, sd = 2), runif(5000, -8, 8)); hex <- function(v) sprintf("%a", v)
p <- 1 / (1 + exp(-x))
jsonlite::write_json(list(x = hex(x), pnorm_log_upper = hex(pnorm(x, lower.tail = FALSE, log.p = TRUE)),
    pnorm_log_lower = hex(pnorm(x, log.p = TRUE)), dnorm_log = hex(dnorm(x, log = TRUE)), pnorm = hex(pnorm(x)),
    p = hex(p), qnorm = hex(qnorm(p))), file.path(commandArgs(TRUE)[1], "rmath_r.json"))
