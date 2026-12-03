## R's `^` (R_pow: x^2 = x*x; x^3, x^4 by products for |x| <= 11; otherwise pow) on
## random arguments, for pow_cmp.jl.   Rscript pow_r.R <dir>
set.seed(2); x <- c(runif(20000, 1e-3, 3), exp(rnorm(20000, sd = 3))); hex <- function(v) sprintf("%a", v)
jsonlite::write_json(list(x = hex(x), m2 = hex(x^-2), h = hex(x^0.5), p4 = hex(x^4), m1 = hex(x^-1), p3 = hex(x^3)), file.path(commandArgs(TRUE)[1], "pow_r.json"))
