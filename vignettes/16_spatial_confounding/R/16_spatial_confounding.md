# Spatial confounding and restricted regression with R-INLA: dowry deaths in Uttar Pradesh
Simon Frost

- [Spatio-temporal model and
  confounding](#spatio-temporal-model-and-confounding)
- [Restricted regression by orthogonality
  constraints](#restricted-regression-by-orthogonality-constraints)
- [The fixed effects](#the-fixed-effects)
- [Run-to-run variation](#run-to-run-variation)

This is the R companion of the [Julia
vignette](../16_spatial_confounding.qmd), which fits the same models
with IntegratedNestedLaplaceApproximation.jl and compares the results.

The models are those of Adin, Goicoa, Hodges, Schnell and Ugarte (2023),
*Alleviating confounding in spatio-temporal areal models with an
application on crimes against women in India*, Statistical Modelling
23(1), 9–30
([doi:10.1177/1471082X211015452](https://doi.org/10.1177/1471082X211015452)),
whose code and data are in the
[Confounding_article](https://github.com/spatialstatisticsupna/Confounding_article)
repository. The data are the numbers of dowry deaths in the 70 districts
of Uttar Pradesh in each year from 2001 to 2014, the female population
aged 15–49 (interpolated between censuses) and six covariates: the sex
ratio (`x1`), population density (`x2`), female literacy rate (`x3`),
per capita income (`x4`), and the rates of murders (`x5`) and burglaries
(`x6`). They are downloaded from the repository at render time (its
licence, GPL-3, does not suit this MIT-licensed repository), and the
companion writes the prepared data to CSV files, not checked in, for the
Julia vignette.

``` r
source("../../common.R")
library(Matrix)
repository <- paste0("https://raw.githubusercontent.com/spatialstatisticsupna/Confounding_article/",
                     "250161d30ac63909f8c4a34438b3c74f0d8250c1/data/")
for (file in c("DowryDeaths_UttarPradesh.txt", "Uttar_Pradesh_nb.graph")) {
    if (!file.exists(file.path("..", file))) {
        download.file(paste0(repository, file), file.path("..", file), mode = "wb", quiet = TRUE)
    }
}
data <- read.table("../DowryDeaths_UttarPradesh.txt", header = TRUE)
data <- data[order(data$year, data$dist), ]
n_area <- length(unique(data$dist))
n_year <- length(unique(data$year))
g <- inla.read.graph("../Uttar_Pradesh_nb.graph")
c(districts = n_area, years = n_year, deaths = sum(data$obs))
```

    districts     years    deaths 
           70        14     28600 

As in the paper, the expected counts use the overall rate, the
covariates are standardised, and the rows are ordered by year and then
district (alphabetically, the order of the nodes of the graph):

``` r
d <- data.frame(O = data$obs, E = data$pop_linear * (sum(data$obs) / sum(data$pop_linear)),
                X1 = as.numeric(scale(data$x1)), X2 = as.numeric(scale(data$x2)),
                X3 = as.numeric(scale(data$x3)), X4 = as.numeric(scale(data$x4)),
                X5 = as.numeric(scale(data$x5)), X6 = as.numeric(scale(data$x6)),
                ID.area = rep(1:n_area, n_year), ID.year = rep(1:n_year, each = n_area),
                ID.area.year = seq_len(n_area * n_year))
X <- as.matrix(d[, paste0("X", 1:6)])
## The data and graph for the Julia vignette, with 17 significant digits.
exact <- function(df) {
    df[] <- lapply(df, function(v) if (is.double(v)) sprintf("%.17g", v) else v)
    df
}
write.csv(exact(cbind(district = data$dist, d)), "../dowry_deaths.csv", row.names = FALSE, quote = FALSE)
edges <- do.call(rbind, lapply(seq_len(g$n), function(i) {
    j <- g$nbs[[i]]
    j <- j[j > i]
    if (length(j)) cbind(i = i, j = j)
}))
write.csv(edges, "../uttar_pradesh_graph.csv", row.names = FALSE)
```

## Spatio-temporal model and confounding

The log relative risk of district $i$ in year $t$ is

$$\log \theta_{it} = \beta_0 + x_{it}^\top \beta + \xi_i + \gamma_t + \delta_{it}, \qquad
O_{it} \sim \text{Poisson}(E_{it}\theta_{it}),$$

with an intrinsic CAR spatial effect $\xi$ (structure matrix $Q_s$), a
first-order random walk $\gamma$ ($Q_t$) and a type IV interaction
$\delta$ ($Q_t \otimes Q_s$, rank deficiency $S + T - 1$, sum-to-zero
over districts in each year and over years in each district). All
precisions have improper uniform priors on the standard deviations, as
R-INLA `expression:` priors. Model ST1 has the covariates only, and ST2
adds the random effects:

``` r
Qs <- -inla.graph2matrix(g)
diag(Qs) <- g$nnbs
Dm <- diff(diag(n_year), differences = 1)
Qt <- t(Dm) %*% Dm
R <- kronecker(Qt, Qs)
sdunif <- "expression:
  logdens = -log_precision / 2;
  return(logdens)"
hyper <- list(prec = list(prior = sdunif))
compute <- list(dic = TRUE, waic = TRUE)
fit_st1 <- inla(O ~ X1 + X2 + X3 + X4 + X5 + X6, family = "poisson", data = d, E = E,
                control.predictor = list(compute = TRUE), control.compute = compute,
                control.inla = list(cmin = 0))
Bst <- rbind(kronecker(matrix(1, 1, n_year), diag(n_area))[-1, ], kronecker(diag(n_year), matrix(1, 1, n_area))[-1, ])
fit_st2 <- inla(O ~ X1 + X2 + X3 + X4 + X5 + X6 +
                    f(ID.area, model = "besag", graph = Qs, constr = TRUE, rankdef = 1, hyper = hyper) +
                    f(ID.year, model = "rw1", constr = TRUE, rankdef = 1, hyper = hyper) +
                    f(ID.area.year, model = "generic0", Cmatrix = R, rankdef = n_area + n_year - 1, constr = TRUE,
                      extraconstr = list(A = Bst, e = rep(0, nrow(Bst))), hyper = hyper),
                family = "poisson", data = d, E = E,
                control.predictor = list(compute = TRUE), control.compute = compute,
                control.inla = list(cmin = 0))
fit_st2$summary.hyperpar
```

                                    mean        sd 0.025quant  0.5quant 0.975quant
    Precision for ID.area       5.023287  1.001702   3.322959  4.931854   7.250093
    Precision for ID.year      72.733331 33.839700  26.278103 66.302199 156.398604
    Precision for ID.area.year 48.522785  8.696543  33.808643 47.710286  67.937114
                                    mode
    Precision for ID.area       4.761946
    Precision for ID.year      54.660840
    Precision for ID.area.year 46.047496

The covariates vary smoothly in space and time, as the random effects
do, so the two compete to explain the same variation: adding the random
effects changes the fixed effects (spatial confounding).

## Restricted regression by orthogonality constraints

Model ST4 of the paper constrains the random effects to be orthogonal to
the covariates and the intercept, in the inner product weighted by
$W = \operatorname{diag}(E_{it}\hat\theta_{it})$, the fitted counts of
ST2 at their posterior modes. With $X$ the covariates ($X_1$ with a
column of ones) and $\mathbf 1$ vectors of ones, the constraints are
$X_1^\top W (\mathbf 1_T \otimes I_S)\,\xi = 0$ (7 constraints),
$X_1^\top W (I_T \otimes \mathbf 1_S)\,\gamma = 0$ (7), and for
$\delta$, $X^\top W \delta = 0$ together with its weighted sums over
years for each district and over districts for each year (89, after
dropping one redundant row). The random effects are then `generic0`
effects with these `extraconstr` and the paper’s rank deficiencies, and
the fixed effects keep the meaning they have without random effects.

``` r
w <- fit_st2$summary.fitted.values$mode * d$E
XI <- cbind(1, X)
over_years <- kronecker(matrix(1, n_year, 1), diag(n_area))   # each district's sum over years
over_areas <- kronecker(diag(n_year), matrix(1, n_area, 1))   # each year's sum over districts
Bs <- t(XI) %*% (w * over_years)
Bt <- t(XI) %*% (w * over_areas)
Bst4 <- rbind(t(X) %*% diag(w), t(over_years) %*% diag(w), t(over_areas) %*% diag(w))
Bst4 <- Bst4[-nrow(Bst4), ]
c(area = nrow(Bs), year = nrow(Bt), interaction = nrow(Bst4))
```

           area        year interaction 
              7           7          89 

``` r
fit_st4 <- inla(O ~ X1 + X2 + X3 + X4 + X5 + X6 +
                    f(ID.area, model = "generic0", Cmatrix = Qs, rankdef = 7, constr = FALSE,
                      extraconstr = list(A = Bs, e = rep(0, nrow(Bs))), hyper = hyper) +
                    f(ID.year, model = "generic0", Cmatrix = Qt, rankdef = 7, constr = FALSE,
                      extraconstr = list(A = Bt, e = rep(0, nrow(Bt))), hyper = hyper) +
                    f(ID.area.year, model = "generic0", Cmatrix = R, rankdef = n_area + n_year - 1 + 7, constr = FALSE,
                      extraconstr = list(A = Bst4, e = rep(0, nrow(Bst4))), hyper = hyper),
                family = "poisson", data = d, E = E,
                control.predictor = list(compute = TRUE), control.compute = compute,
                control.inla = list(cmin = 0))
fit_st4$summary.hyperpar
```

                                    mean         sd 0.025quant  0.5quant 0.975quant
    Precision for ID.area       4.431105  0.8613586   2.954888  4.357119   6.332337
    Precision for ID.year      98.279806 69.8965754  20.769812 80.386080 280.999070
    Precision for ID.area.year 46.331113  8.1978439  32.428961 45.575576  64.603054
                                   mode
    Precision for ID.area       4.22400
    Precision for ID.year      51.85508
    Precision for ID.area.year 44.02910

The paper’s models ST3a and ST3b reach the same restricted regression by
projecting the random effects’ design matrices onto the orthogonal
complement of the covariates, which needs dense $980 \times 1000$
predictor matrices; ST4 gives similar fixed effects with sparse
constraints.

## The fixed effects

In ST2 most coefficients move towards zero (those of the murder and
burglary rates hardly change), one changes sign (literacy), and all are
much more uncertain than in ST1. The restricted model’s posterior means
are close to those of ST1, and so are its posterior standard deviations:
the constraints undo the confounding, but the coefficients’ uncertainty
is then that of the model that ignores the spatio-temporal dependence.
ST2 has the smallest DIC and WAIC:

``` r
fixed <- function(f) f$summary.fixed[, c("mean", "sd")]
round(do.call(cbind, setNames(lapply(list(fit_st1, fit_st2, fit_st4), fixed), c("ST1", "ST2", "ST4"))), 4)
```

                ST1.mean ST1.sd ST2.mean ST2.sd ST4.mean ST4.sd
    (Intercept)  -0.0072 0.0061  -0.0613 0.0070   0.0216 0.0061
    X1           -0.2366 0.0085  -0.0919 0.0472  -0.2285 0.0081
    X2           -0.0918 0.0065  -0.0068 0.0318  -0.0947 0.0063
    X3            0.0992 0.0076  -0.0482 0.0502   0.0973 0.0077
    X4           -0.0662 0.0084  -0.0196 0.0296  -0.0681 0.0079
    X5            0.0832 0.0076   0.0845 0.0203   0.0879 0.0079
    X6            0.0419 0.0062   0.0536 0.0161   0.0430 0.0063

``` r
t(sapply(list(ST1 = fit_st1, ST2 = fit_st2, ST4 = fit_st4),
         function(f) c(DIC = f$dic$dic, WAIC = f$waic$waic)))
```

             DIC     WAIC
    ST1 8480.201 8504.797
    ST2 6201.264 6221.047
    ST4 6725.474 6908.414

``` r
labels <- c("sex ratio", "density", "literacy", "income", "murder", "burglary")
estimates <- lapply(list(fit_st1, fit_st2, fit_st4), function(f) f$summary.fixed[-1, ])
y <- rep(6:1, 3) + rep(c(0.2, 0, -0.2), each = 6)
op <- par(mar = c(4, 6, 1, 1))
plot(unlist(lapply(estimates, `[[`, "mean")), y, pch = rep(c(1, 19, 2), each = 6),
     xlim = range(sapply(estimates, function(e) range(e$`0.025quant`, e$`0.975quant`))),
     yaxt = "n", xlab = "coefficient", ylab = "")
segments(unlist(lapply(estimates, `[[`, "0.025quant")), y, unlist(lapply(estimates, `[[`, "0.975quant")), y)
axis(2, at = 6:1, labels = labels, las = 1, cex.axis = 0.7)
abline(v = 0, col = "grey")
legend("topright", c("ST1", "ST2", "ST4"), pch = c(1, 19, 2), bty = "n")
par(op)
```

<div id="fig-fixed">

![](16_spatial_confounding_files/figure-commonmark/fig-fixed-1.png)

Figure 1: Posterior means and 95% intervals of the covariates’
coefficients without random effects (ST1), with them (ST2) and with the
orthogonality constraints (ST4).

</div>

## Run-to-run variation

By default R-INLA is not exactly reproducible from run to run, even
under the settings of `common.R`: at start-up it tunes some of its
numerical kernels (BLAS-1 and sort cut-offs) by timing them, which can
change the last bits of its results, and its optimiser of the
hyperparameters can amplify those differences. In earlier, timed renders
of this companion the reruns of ST2 were identical, but the modes of ST4
took two values, 7.5e-3 apart in a log precision. This render runs
R-INLA with the constant clock of `test/reference/deterministic`, which
`common.R` uses once it is built (see `test/reference/README.md`): the
tuning then takes the same branch in every run. Refitting ST2 and ST4
four more times, the largest spread of the modes of the log precisions
and of the posterior means of the fixed effects, in units of their
posterior standard deviations, is zero:

``` r
rerun <- function(f) do.call("inla", f$.args)
models <- list(ST2 = fit_st2, ST4 = fit_st4)
reruns <- lapply(models, function(f) {
    runs <- c(list(f), lapply(1:4, function(i) rerun(f)))
    list(theta = t(sapply(runs, function(x) x$mode$theta)),
         fixed = t(sapply(runs, function(x) x$summary.fixed$mean)))
})
t(sapply(names(models), function(k) {
    spread <- function(m) apply(m, 2, function(v) diff(range(v)))
    c("log precisions" = max(spread(reruns[[k]]$theta)),
      "fixed effects (sd)" = max(spread(reruns[[k]]$fixed) / models[[k]]$summary.fixed$sd))
}))
```

        log precisions fixed effects (sd)
    ST2              0                  0
    ST4              0                  0
