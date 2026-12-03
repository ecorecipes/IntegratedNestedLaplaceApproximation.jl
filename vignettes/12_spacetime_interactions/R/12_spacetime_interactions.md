# Space-time interactions with R-INLA: breast cancer mortality in Spain
Simon Frost

- [The models](#the-models)
- [Comparing the interactions](#comparing-the-interactions)

This is the R companion of the [Julia
vignette](../12_spacetime_interactions.qmd), which fits the same models
with IntegratedNestedLaplaceApproximation.jl and compares the results.

The models are those of Urdangarin, Goicoa and Ugarte (2022),
*Space-time interactions in Bayesian disease mapping with recent tools:
making things easier for practitioners*, Statistical Methods in Medical
Research 31(6), 1085–1103
([doi:10.1177/09622802221079351](https://doi.org/10.1177/09622802221079351)),
whose R-INLA code is preserved at commit
[`665a1f9`](https://github.com/spatialstatisticsupna/Comparing-R-INLA-and-NIMBLE/tree/665a1f9882434f14e6a95c2f1b599f97415ffb02)
of the paper’s repository. The data are the observed (`Counts`) and
expected (`Expected`) numbers of female breast cancer deaths in the 50
provinces of Spain in each year from 1990 to 2010, with the structure
matrix `Rs` of the provinces’ neighbourhood graph. The repository gives
no licence for them, so they are downloaded here and not distributed
with the vignette; the companion writes them to CSV files (not checked
in) for the Julia vignette.

``` r
source("../../common.R")
library(Matrix)
rdata <- "../BreastCancer_data.Rdata"
if (!file.exists(rdata)) {
    download.file(paste0("https://raw.githubusercontent.com/spatialstatisticsupna/Comparing-R-INLA-and-NIMBLE/",
                         "665a1f9882434f14e6a95c2f1b599f97415ffb02/R/BreastCancer_data.Rdata"),
                  rdata, mode = "wb", quiet = TRUE)
}
load(rdata)
n_area <- length(unique(Data$Area))
n_year <- length(unique(Data$Year))
c(areas = n_area, years = n_year, deaths = sum(Data$Counts))
```

     areas  years deaths 
        50     21 121905 

``` r
## The data for the Julia vignette: the expected counts with 17 significant
## digits, and the graph as its edges i < j.
write.csv(data.frame(area = Data$Area, year = Data$Year, observed = Data$Counts,
                     expected = sprintf("%.17g", Data$Expected)),
          "../breast_cancer.csv", row.names = FALSE, quote = FALSE)
edges <- which(Rs < 0 & upper.tri(Rs), arr.ind = TRUE)
write.csv(data.frame(i = edges[, 1], j = edges[, 2])[order(edges[, 1], edges[, 2]), ],
          "../spain_graph.csv", row.names = FALSE)
```

The rows are ordered by year and, within a year, by province, so the
space-time index `ID.area.year` runs over provinces fastest.

``` r
d <- data.frame(O = Data$Counts, E = Data$Expected, ID.area = Data$Area, ID.year = Data$Year,
                ID.area.year = seq_len(n_area * n_year))
Rs <- as(Rs, "Matrix")
Dm <- diff(diag(n_year), differences = 1)
Rt <- as(t(Dm) %*% Dm, "Matrix")
```

## The models

The log relative risk of province $i$ in year $t$ is

$$\log \theta_{it} = \alpha + \xi_i + \gamma_t + \delta_{it}, \qquad O_{it} \sim \text{Poisson}(E_{it}\theta_{it}),$$

with an intrinsic CAR (Besag, unscaled) spatial effect $\xi$ with
structure matrix $R_s$, a first-order random walk $\gamma$ over the
years with structure matrix $R_t$, and a space-time interaction $\delta$
of one of the four types of Knorr-Held (2000), each Gaussian with
precision $\tau_\delta R_\delta$, for $S = 50$ provinces and $T = 21$
years:

| Type | $R_\delta$ | Rank deficiency | Constraints on $\delta$ |
|----|----|----|----|
| I | $I_T \otimes I_S$ | 0 | $\sum_{i,t} \delta_{it} = 0$ |
| II | $R_t \otimes I_S$ | $S$ | $\sum_t \delta_{it} = 0$ for each province $i$ |
| III | $I_T \otimes R_s$ | $T$ | $\sum_i \delta_{it} = 0$ for each year $t$ |
| IV | $R_t \otimes R_s$ | $S + T - 1$ | both |

Types II–IV are R-INLA `generic0` effects with the Kronecker product as
`Cmatrix`, its rank deficiency as `rankdef`, `constr = TRUE` and the
other sum-to-zero constraints in `extraconstr` (the first of each set is
dropped, as it follows from the rest of the set and `constr = TRUE`).
$\xi$ and $\gamma$ sum to zero too. As in the paper’s hyperprior set H1,
every precision has an improper uniform prior on its standard deviation
$\sigma = \tau^{-1/2}$, which on R-INLA’s internal scale $\log\tau$ is
the density $\exp(-\log\tau / 2)$ (an `expression:` prior). The paper
fits the models with `strategy = "laplace"`; R-INLA’s default compact
mode ignores that option, so it is left out.

``` r
sdunif <- "expression:
  logdens = -log_precision / 2;
  return(logdens)"
hyper <- list(prec = list(prior = sdunif))
by_area <- kronecker(matrix(1, 1, n_year), diag(n_area))   # one row per province
by_year <- kronecker(diag(n_year), matrix(1, 1, n_area))   # one row per year
interactions <- list(
    II = list(R = kronecker(Rt, Diagonal(n_area)), rankdef = n_area, A = by_area[-1, ]),
    III = list(R = kronecker(Diagonal(n_year), Rs), rankdef = n_year, A = by_year[-1, ]),
    IV = list(R = kronecker(Rt, Rs), rankdef = n_area + n_year - 1, A = rbind(by_area[-1, ], by_year[-1, ])))
sapply(interactions, function(st) c(rankdef = st$rankdef, extra_constraints = nrow(st$A)))
```

                      II III IV
    rankdef           50  21 70
    extra_constraints 49  20 69

The linear combinations $\alpha + \gamma_t$ give the temporal trend of
the log risk, as in the paper:

``` r
lc <- inla.make.lincombs("(Intercept)" = matrix(1, n_year, 1), ID.year = diag(n_year))
fit_type <- function(type) {
    st <- interactions[[type]]
    form <- if (type == "I") {
        O ~ 1 + f(ID.area, model = "besag", graph = Rs, scale.model = FALSE, constr = TRUE, hyper = hyper) +
            f(ID.year, model = "rw1", constr = TRUE, hyper = hyper) +
            f(ID.area.year, model = "iid", constr = TRUE, hyper = hyper)
    } else {
        O ~ 1 + f(ID.area, model = "besag", graph = Rs, scale.model = FALSE, constr = TRUE, hyper = hyper) +
            f(ID.year, model = "rw1", constr = TRUE, hyper = hyper) +
            f(ID.area.year, model = "generic0", Cmatrix = st$R, rankdef = st$rankdef, constr = TRUE,
              extraconstr = list(A = st$A, e = rep(0, nrow(st$A))), hyper = hyper)
    }
    inla(form, family = "poisson", data = d, E = E, lincomb = lc,
         control.predictor = list(compute = TRUE),
         control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE), control.inla = list(cmin = 0))
}
fits <- lapply(c(I = "I", II = "II", III = "III", IV = "IV"), fit_type)
fits$IV$summary.fixed
```

                       mean          sd  0.025quant    0.5quant  0.975quant
    (Intercept) -0.03483351 0.003990364 -0.04266549 -0.03483086 -0.02701654
                       mode          kld
    (Intercept) -0.03483083 1.914517e-10

``` r
fits$IV$summary.hyperpar
```

                                     mean         sd 0.025quant   0.5quant
    Precision for ID.area        25.84239   6.012617   15.87999   25.21533
    Precision for ID.year      1902.70470 818.478396  755.25079 1753.98856
    Precision for ID.area.year  684.44775 163.978622  421.80151  664.38699
                               0.975quant       mode
    Precision for ID.area         39.4148   24.06051
    Precision for ID.year       3913.0658 1485.63506
    Precision for ID.area.year  1063.5715  624.71558

## Comparing the interactions

DIC, WAIC and the logarithmic score of the CPO values,
$-\frac1n \sum \log \text{CPO}_{it}$, all prefer the type IV
interaction, then type II. (The marginal likelihoods are not comparable,
as the priors are improper.) The interaction’s standard deviation
$\tau_\delta^{-1/2}$ (posterior median) is on the scale of its structure
matrix, so it differs between types:

``` r
t(sapply(fits, function(f) c(DIC = f$dic$dic, WAIC = f$waic$waic, LS = -mean(log(f$cpo$cpo)),
                             "sd interaction" = 1 / sqrt(f$summary.hyperpar["Precision for ID.area.year", "0.5quant"]))))
```

             DIC     WAIC       LS sd interaction
    I   7817.680 7822.240 3.743810     0.04524562
    II  7712.570 7714.348 3.679613     0.02648379
    III 7790.892 7799.581 3.727795     0.06454857
    IV  7704.438 7706.405 3.674726     0.03879622

``` r
years <- sort(unique(Data$Year))
trend <- sapply(fits, function(f) exp(f$summary.lincomb.derived$`0.5quant`))
iv <- exp(fits$IV$summary.lincomb.derived[, c("0.025quant", "0.975quant")])
matplot(years, trend, type = "l", lty = 1:4, col = 1, ylim = range(iv), xlab = "year", ylab = "relative risk")
lines(years, iv[, 1], lty = 3, col = "grey")
lines(years, iv[, 2], lty = 3, col = "grey")
legend("topright", paste("type", names(fits)), lty = 1:4, bty = "n")
```

<div id="fig-trend">

![](12_spacetime_interactions_files/figure-commonmark/fig-trend-1.png)

Figure 1: Temporal trend of the relative risk, exp(alpha + gamma_t), for
the four types of interaction: posterior medians (the lines overlap) and
the 95% interval for type IV.

</div>

The linear predictor is $\log\theta_{it}$ (`E` enters the likelihood,
not the predictor), so the relative risks of each province over time are
the exponentials of its quantiles:

``` r
lp <- fits$IV$summary.linear.predictor
op <- par(mfrow = c(2, 2), mar = c(4, 4, 2, 1))
for (i in c(8, 28, 41, 46)) {
    q <- exp(lp[d$ID.area == i, c("0.025quant", "0.5quant", "0.975quant")])
    matplot(years, q, type = "l", lty = c(3, 1, 3), col = 1, xlab = "year", ylab = "relative risk",
            main = Carto_ESP$Name[i])
}
par(op)
```

<div id="fig-provinces">

![](12_spacetime_interactions_files/figure-commonmark/fig-provinces-1.png)

Figure 2: Relative risk in four provinces under the type IV interaction:
posterior median and 95% interval.

</div>
