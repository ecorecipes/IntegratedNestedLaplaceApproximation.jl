## Simulate the temporal example of Adin et al. (2024, Section 3.1): an AR(1)
## "radiation" series and a "temperature" that follows it with a little
## noise, written to temperature.csv for the vignette and its R companion.
## Run from this directory:
##   Rscript data.R
## The seed and calls are those of the paper's code, so the series is the
## one analysed there. Doubles are written with 15 significant digits, which
## R and Julia parse to the same values.
set.seed(123)
n <- 2000
rho <- 0.9
radiation <- arima.sim(model = list(ar = rho), n = n, sd = sqrt(1 - rho^2))
temperature <- 30 + radiation + rnorm(n, sd = 0.05)
write.csv(data.frame(time = seq_len(n), radiation = as.numeric(radiation),
                     radiation_sq = as.numeric(sign(radiation) * abs(radiation)^2),
                     temperature = as.numeric(temperature)),
          "temperature.csv", row.names = FALSE)
