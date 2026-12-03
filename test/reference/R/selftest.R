## Round-trip self-test: decimal (17 significant digits) and exact hex forms of
## awkward doubles, so the Julia loader can be checked bit for bit.
source(file.path("test", "reference", "R", "golden_io.R"))
set.seed(1)
x <- c(pi, 1/3, 0.1 + 0.2, exp(1) * 1e-300, 5e-324, .Machine$double.xmax,
       -1.2345678901234567e10, runif(200), rnorm(200) * 10^runif(200, -300, 300))
write_golden("selftest",
             inputs = list(),
             output = list(decimal = x, hex = sprintf("%a", x),
                           special = c(NA, NaN, Inf, -Inf, 0, -0)),
             description = "Exact round-trip of doubles from R to Julia")
