# Spatio-temporal disease mapping
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model of Bernardinelli](#the-model-of-bernardinelli)
- [An additive model](#an-additive-model)
- [Space-time interactions](#space-time-interactions)
  - [The four types](#the-four-types)
  - [Type IV by hand](#type-iv-by-hand)
  - [The relative risks](#the-relative-risks)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Disease mapping over time estimates the relative risk $\theta_{it}$ of a
disease in each area $i$ and period $t$ from the observed counts
$Y_{it}$ and the counts $E_{it}$ expected from the population at risk:

$$Y_{it} \sim \text{Poisson}(E_{it}\, \theta_{it}).$$

The models differ in how $\log \theta_{it}$ combines space and time. The
model of Bernardinelli et al. (1995) gives each area a linear trend,

$$\log \theta_{it} = \beta_0 + u_i + (\beta + \delta_i)\, t,$$

with $u$ a spatial effect and $\delta_i$ the area’s departure from the
overall trend $\beta$. An additive model has a spatial effect and a
temporal one, $\log \theta_{it} = \beta_0 + u_i + \gamma_t + \phi_t$,
with $\gamma$ a random walk and $\phi$ unstructured. Knorr-Held (2000)
adds a space-time **interaction** $\delta_{it}$ with a Gaussian prior of
precision $\tau_\delta R_\delta$, where $R_\delta$ is one of four
structures built from the structure matrices of the random walk, $R_t$,
and of the intrinsic conditional autoregression (ICAR) of the areas,
$R_s$ (Besag et al. 1991):

| Type | $R_\delta$ | The interaction | Constraints |
|:---|:---|:---|:---|
| I | $I_T \otimes I_S$ | unstructured | none |
| II | $R_t \otimes I_S$ | a random walk in each area, independent across areas | zero mean over time in each area |
| III | $I_T \otimes R_s$ | an ICAR in each period, independent across periods | zero mean over the areas in each period |
| IV | $R_t \otimes R_s$ | both | both |

The interactions of types II–IV are intrinsic: their structures have
null spaces that overlap those of the main effects, and the constraints
remove them, so that the model is identifiable (Goicoa et al. 2018).

The vignette follows Moraga (2019, ch. 7) for the data and the model of
Bernardinelli et al. (1995), Blangiardo et al. (2013) for the additive
model, and Schrödle and Held (2011), Ugarte et al. (2014) and Urdangarin
et al. (2022) for the interactions. The data are the lung cancer cases
in the counties of Ohio from 1968 to 1988 (Waller et al. 1997), as
distributed with SpatialEpiApp (Moraga 2017). The models are fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
R-INLA (Rue et al. 2026), in R (R Core Team 2026), with figures drawn by
ggplot2 (Wickham 2016) and sf (Pebesma 2018). The [Julia
vignette](../46_spacetime_disease_mapping.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl (Frost 2026).

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(ggplot2)
library(sf)
```

    Linking to GEOS 3.14.1, GDAL 3.8.5, PROJ 9.5.1; sf_use_s2() is TRUE

``` r
library(spdep)
```

    Loading required package: spData
    To access larger datasets in this package, install the spDataLarge
    package with: `install.packages('spDataLarge',
    repos='https://nowosad.github.io/drat/', type='source')`

R-INLA runs on one thread, with the TAUCS sparse solver and without its
internal online optimisations. These settings make its results
reproducible: by default it runs in parallel and tunes some of its
routines by timing them, so that the last digits of its results vary
from run to run, apart from a tuning step at start-up that R-INLA always
times. TAUCS also avoids the expired evaluation licence of R-INLA’s
default solver.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

The data are the numbers of lung cancer cases and of people in each of
the 88 counties of Ohio, by sex and race, in each year from 1968 to 1988
(Waller et al. 1997). They come from SpatialEpiApp (Moraga 2017), under
the GPL, so they are downloaded here, from the package’s sources, when
the vignette is rendered, with the map of the counties, and not
redistributed. For the Julia vignette the county boundaries are written,
simplified, as one row per vertex, and the pairs of neighbouring
counties, which share a border, as the edges of a graph:

``` r
source_url <- paste0("https://raw.githubusercontent.com/cran/SpatialEpiApp/",
                     "c27345ea774404a89bec846f66a478fe1337c51f/inst/SpatialEpiApp/data/Ohio/")
shapefile <- paste0("fe_2007_39_county/fe_2007_39_county.", c("shp", "shx", "dbf", "prj"))
for (file in c("dataohiocomplete.csv", shapefile)) {
    if (!file.exists(file.path("..", file))) {
        dir.create(dirname(file.path("..", file)), showWarnings = FALSE)
        download.file(paste0(source_url, file), file.path("..", file), mode = "wb", quiet = TRUE)
    }
}
ohio <- read.csv("../dataohiocomplete.csv")
map <- st_read("../fe_2007_39_county/fe_2007_39_county.shp", quiet = TRUE)
map <- map[order(map$NAME), ]
outline <- st_cast(st_simplify(st_geometry(map), dTolerance = 500), "MULTIPOLYGON")
rings <- st_coordinates(outline)
write.csv(data.frame(county = rings[, "L3"], part = rings[, "L2"], ring = rings[, "L1"], x = rings[, "X"],
                     y = rings[, "Y"]), "../ohio_map.csv", row.names = FALSE)
neighbours <- poly2nb(map)
edges <- do.call(rbind, lapply(seq_along(neighbours), function(i) {
    j <- neighbours[[i]]
    j <- j[j > i]
    if (length(j)) data.frame(i = i, j = j)
}))
write.csv(edges, "../ohio_graph.csv", row.names = FALSE)
head(ohio)
```

      county gender race year y     n  NAME
    1      1      1    1 1968 6  8912 Adams
    2      1      1    1 1969 5  9139 Adams
    3      1      1    1 1970 8  9455 Adams
    4      1      1    1 1971 5  9876 Adams
    5      1      1    1 1972 8 10281 Adams
    6      1      1    1 1973 5 10876 Adams

``` r
c(counties = length(unique(ohio$NAME)), years = length(unique(ohio$year)), cases = sum(ohio$y),
  neighbour_pairs = nrow(edges))
```

           counties           years           cases neighbour_pairs 
                 88              21          103235             231 

The observed count of a county in a year is the sum over the four strata
of sex and race. The expected count comes from **indirect
standardisation**: the rate of each stratum over all counties and years,
applied to the county’s population in that stratum and year (Moraga
2019, sec. 7.2). The ratio of the two is the **standardised incidence
ratio** (SIR):

``` r
ohio <- ohio[order(ohio$county, ohio$year, ohio$gender, ohio$race), ]
ohio$stratum <- paste(ohio$gender, ohio$race)
rate <- tapply(ohio$y, ohio$stratum, sum) / tapply(ohio$n, ohio$stratum, sum)
ohio$expected <- ohio$n * rate[ohio$stratum]
d <- aggregate(cbind(Y = y, E = expected) ~ county + year, data = ohio, FUN = sum)
d <- d[order(d$year, d$county), ]
d$name <- sort(unique(ohio$NAME))[d$county]
d$SIR <- d$Y / d$E
d$time <- d$year - 1967
summary(d[, c("Y", "E", "SIR")])
```

           Y                E                SIR        
     Min.   :  0.00   Min.   :  4.349   Min.   :0.0000  
     1st Qu.: 12.00   1st Qu.: 14.211   1st Qu.:0.6636  
     Median : 21.00   Median : 23.847   Median :0.8946  
     Mean   : 55.86   Mean   : 55.863   Mean   :0.9250  
     3rd Qu.: 42.00   3rd Qu.: 46.190   3rd Qu.:1.1537  
     Max.   :993.00   Max.   :798.425   Max.   :2.7824  

``` r
years <- c(1968, 1975, 1982, 1988)
county_map <- function(values, title) {
    shown <- d$year %in% years
    m <- st_sf(year = d$year[shown], value = values[shown], geometry = st_geometry(map)[d$county[shown]])
    ggplot(m) +
        geom_sf(aes(fill = value), colour = "white", linewidth = 0.1) +
        scale_fill_viridis_c(name = title) +
        facet_wrap(~year, nrow = 1) +
        theme_void()
}
county_map(d$SIR, "SIR")
```

<div id="fig-sir">

![](46_spacetime_disease_mapping_files/figure-commonmark/fig-sir-1.png)

Figure 1: Standardised incidence ratios of lung cancer in the counties
of Ohio in four years.

</div>

The SIRs vary much from county to county and year to year, more than the
risks themselves: most counties have few cases, and their ratios are
noisy.

## The model of Bernardinelli

The area-specific linear trends of Bernardinelli et al. (1995) have,
here, a BYM2 spatial effect $u$ (Riebler et al. 2016) with penalised
complexity (PC) priors (Simpson et al. 2017), $P(\sigma_u > 1) =
0.01$ and $P(\phi < 0.5) = 2/3$, and an i.i.d. differential trend
$\delta_i$ with a PC prior $P(\sigma_\delta > 1) = 0.01$; time $t$ runs
from 1 to 21 (Moraga 2019, sec. 7.3). A second copy of the county’s
index carries $\delta_i$, with `time` as its weight:

``` r
g <- inla.read.graph(sparseMatrix(i = c(edges$i, edges$j), j = c(edges$j, edges$i), x = 1, dims = c(88, 88)))
pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
bym2_hyper <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)),
                   phi = list(prior = "pc", param = c(0.5, 2 / 3)))
d$county2 <- d$county
formula_bern <- Y ~ 1 + time + f(county, model = "bym2", graph = g, hyper = bym2_hyper) +
    f(county2, time, model = "iid", hyper = pc)
fit_bern <- inla(formula_bern, family = "poisson", data = d, E = E,
                 control.predictor = list(compute = TRUE), control.compute = list(dic = TRUE, waic = TRUE))
summary(fit_bern)
```

    Time used:
        Pre = 1.52, Running = 0.897, Post = 0.0504, Total = 2.47 
    Fixed effects:
                  mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    (Intercept) -0.528 0.021     -0.570   -0.528     -0.487 -0.528   0
    time         0.037 0.001      0.035    0.037      0.039  0.037   0

    Random effects:
      Name    Model
        county BYM2 model
       county2 IID model

    Model hyperparameters:
                              mean       sd 0.025quant 0.5quant 0.975quant     mode
    Precision for county  2.54e+01 4.52e+00   1.76e+01 2.50e+01   3.53e+01    24.36
    Phi for county        2.95e-01 1.46e-01   7.60e-02 2.73e-01   6.30e-01     0.21
    Precision for county2 5.98e+04 2.70e+04   2.47e+04 5.42e+04   1.28e+05 44634.29

    Deviance Information Criterion (DIC) ...............: 11664.65
    Deviance Information Criterion (DIC, saturated) ....: 2353.71
    Effective number of parameters .....................: 109.16

    Watanabe-Akaike information criterion (WAIC) ...: 11694.31
    Effective number of parameters .................: 130.31

    Marginal log-Likelihood:  -5897.27 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

The overall trend $\beta$ is the change in log risk per year:

``` r
exp(fit_bern$summary.fixed["time", c("mean", "0.025quant", "0.975quant")])
```

             mean 0.025quant 0.975quant
    time 1.037613   1.035833   1.039371

Over Ohio, the risk of lung cancer rose by about 3.8% a year, with a 95%
credible interval from 3.6% to 3.9%: over the 21 years it about doubled.
The counties’ trends differ little from this: the differential trends
$\delta_i$ have a precision of about 60 000, a standard deviation of
about 0.004 (Moraga 2019, sec. 7.4).

``` r
trend <- exp(fit_bern$summary.fixed["time", "mean"] + fit_bern$summary.random$county2$mean)
ggplot(st_sf(value = trend, geometry = st_geometry(map))) +
    geom_sf(aes(fill = value), colour = "white", linewidth = 0.1) +
    scale_fill_viridis_c(name = "per year") +
    theme_void()
```

<div id="fig-trends">

![](46_spacetime_disease_mapping_files/figure-commonmark/fig-trends-1.png)

Figure 2: Posterior mean of the change in relative risk per year in each
county, $\exp(\beta + \delta_i)$.

</div>

``` r
range(trend)
```

    [1] 1.031084 1.043120

The counties’ rates of increase range from 3.1% to 4.3% a year, higher
in the north-east of the state and lower in its south-western corner.

## An additive model

The additive model has the BYM2 effect of the counties, a first-order
random walk $\gamma_t$ over the years, scaled, and an i.i.d. effect
$\phi_t$ of the years, each with a PC prior $P(\sigma > 1) = 0.01$
(Blangiardo et al. 2013):

``` r
d$time2 <- d$time
formula_add <- Y ~ 1 + f(county, model = "bym2", graph = g, hyper = bym2_hyper) +
    f(time, model = "rw1", scale.model = TRUE, hyper = pc) + f(time2, model = "iid", hyper = pc)
fit_add <- inla(formula_add, family = "poisson", data = d, E = E,
                control.predictor = list(compute = TRUE), control.compute = list(dic = TRUE, waic = TRUE))
fit_add$summary.hyperpar
```

                                 mean           sd   0.025quant     0.5quant
    Precision for county 2.591504e+01 4.412070e+00 1.823395e+01 2.557504e+01
    Phi for county       2.825412e-01 1.411633e-01 7.259868e-02 2.605398e-01
    Precision for time   1.445858e+02 5.215946e+01 6.636289e+01 1.366009e+02
    Precision for time2  6.642556e+04 3.161229e+05 1.096084e+03 1.407564e+04
                           0.975quant         mode
    Precision for county 3.555116e+01   24.9536725
    Phi for county       6.084002e-01    0.2002935
    Precision for time   2.688279e+02  121.8972740
    Precision for time2  4.482677e+05 2433.0324949

``` r
temporal <- fit_add$summary.random$time
temporal$year <- temporal$ID + 1967
ggplot(temporal, aes(year)) +
    geom_ribbon(aes(ymin = exp(`0.025quant`), ymax = exp(`0.975quant`)), alpha = 0.25) +
    geom_line(aes(y = exp(mean))) +
    labs(y = "relative risk") +
    theme_minimal()
```

<div id="fig-time">

![](46_spacetime_disease_mapping_files/figure-commonmark/fig-time-1.svg)

Figure 3: The structured temporal effect of the additive model,
$\exp(\gamma_t)$: posterior mean and 95% credible interval.

</div>

The structured temporal effect rises steadily and about doubles the risk
over the period, as the linear trend of the model of Bernardinelli
assumed. The unstructured effect of the years is negligible: the
posterior median of its precision is about 14 000, a standard deviation
of less than 0.01.

## Space-time interactions

### The four types

`inla.knmodels` fits a model with each of the interactions of Knorr-Held
(2000). It adds an `f()` term of the space-time index to the formula, an
i.i.d. effect for type I and a `generic0` effect with the structure
matrix $R_\delta$ for types II–IV, the structures of the random walk and
the ICAR scaled, and the constraints of the table in the Overview as
`extraconstr` (Ugarte et al. 2014). The rows must be ordered by year and
then by county, and the space-time index is the row:

``` r
d$spacetime <- seq_len(nrow(d))
fits_kn <- inla.knmodels(formula_add, progress = FALSE, family = "poisson", data = d, E = E,
                         control.st = list(time = time, space = county, spacetime = spacetime, graph = g,
                                           type = c(1, 2, 3, 4)),
                         control.predictor = list(compute = TRUE), control.compute = list(dic = TRUE, waic = TRUE))
names(fits_kn)
```

    [1] "1" "2" "3" "4"

The criteria prefer the interactions to the additive model, and among
them:

``` r
criteria <- function(f) c(DIC = f$dic$dic, WAIC = f$waic$waic, p_eff = f$dic$p.eff)
rbind(additive = criteria(fit_add), t(sapply(fits_kn, criteria)))
```

                  DIC     WAIC     p_eff
    additive 11626.80 11650.23  99.86216
    1        11596.18 11613.74 210.88317
    2        11566.47 11586.75 173.06091
    3        11593.67 11618.09 175.18835
    4        11558.08 11577.23 165.47125

All four interactions improve on the additive model, by between 31 and
69 in DIC. Type IV, a random walk in each county smoothed across
neighbouring counties, is the best by both DIC and WAIC, then type II:
the space-time variation is mostly in temporal trends that differ
between counties, and are similar in neighbouring ones.

### Type IV by hand

The interaction of type IV is a `generic0` effect whose structure is the
Kronecker product of the random walk’s and the ICAR’s, each scaled
(Sørbye and Rue 2014). `inla.knmodels` constrains it with `extraconstr`:
each row of $M_2$ averages the interaction over the years of a county,
and each row of $M_3$ over the counties of a year. One of these $S + T$
constraints follows from the others, as both sets sum to the overall
mean, so it is left out (Goicoa et al. 2018; Urdangarin et al. 2022):

``` r
n_area <- 88
n_time <- 21
W <- inla.graph2matrix(g)
R_s <- inla.scale.model(Diagonal(n_area, colSums(W)) - W, constr = list(A = matrix(1, 1, n_area), e = 0))
R_t <- inla.scale.model(crossprod(diff(Diagonal(n_time))), constr = list(A = matrix(1, 1, n_time), e = 0))
M2 <- kronecker(matrix(1 / n_time, 1, n_time), diag(n_area))
M3 <- kronecker(diag(n_time), matrix(1 / n_area, 1, n_area))
A_constr <- rbind(M2, M3)[-1, ]
formula_iv <- update(formula_add, . ~ . + f(spacetime, model = "generic0", Cmatrix = kronecker(R_t, R_s),
                                             constr = FALSE,
                                             extraconstr = list(A = A_constr, e = rep(0, nrow(A_constr)))))
fit_iv <- inla(formula_iv, family = "poisson", data = d, E = E,
               control.predictor = list(compute = TRUE), control.compute = list(dic = TRUE, waic = TRUE))
c(constraints = nrow(A_constr))
```

    constraints 
            108 

``` r
rbind(knmodels = criteria(fits_kn[["4"]]), "by hand" = criteria(fit_iv))
```

                  DIC     WAIC    p_eff
    knmodels 11558.08 11577.23 165.4713
    by hand  11558.08 11577.23 165.4713

The fit by hand is that of `knmodels`, with its 108 constraints.

### The relative risks

The relative risks of type IV, $\exp(\eta_{it})$, in the four years:

``` r
county_map(fits_kn[["4"]]$summary.fitted.values$mean, "risk")
```

<div id="fig-risk">

![](46_spacetime_disease_mapping_files/figure-commonmark/fig-risk-1.png)

Figure 4: Posterior mean of the relative risk of lung cancer in the
counties of Ohio in four years, with the interaction of type IV.

</div>

The relative risk rose everywhere, from below 0.75 in most counties in
1968 to above 1 in most in 1988, when it was highest along the state’s
eastern border and in the south, along the Ohio river.

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of its bugs, listed with their fixes in [upstream
bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows a forked build that carries those
fixes. This section refits the models with the forked build, in a
separate R process, and names the fix behind each difference. The helper
`rinla_builds.R` finds the forked build through the environment
variables `INLA_FORK_LIB` and `INLA_FORK_CALL` (see the vignettes’
README), and writes the summaries of both builds’ fits for the Julia
vignette’s comparison.

``` r
source("../../rinla_builds.R")
results <- list(bernardinelli = fit_bern, additive = fit_add, type1 = fits_kn[["1"]], type2 = fits_kn[["2"]],
                type3 = fits_kn[["3"]], type4 = fits_kn[["4"]])
write_rinla_results(results, "official")
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(d, edges) {
    g <- inla.read.graph(Matrix::sparseMatrix(i = c(edges$i, edges$j), j = c(edges$j, edges$i), x = 1,
                                              dims = c(88, 88)))
    pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
    bym2_hyper <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)),
                       phi = list(prior = "pc", param = c(0.5, 2 / 3)))
    fit <- function(formula) {
        inla(formula, family = "poisson", data = d, E = E, control.predictor = list(compute = TRUE),
             control.compute = list(dic = TRUE, waic = TRUE))
    }
    formula_add <- Y ~ 1 + f(county, model = "bym2", graph = g, hyper = bym2_hyper) +
        f(time, model = "rw1", scale.model = TRUE, hyper = pc) + f(time2, model = "iid", hyper = pc)
    fits_kn <- inla.knmodels(formula_add, progress = FALSE, family = "poisson", data = d, E = E,
                             control.st = list(time = time, space = county, spacetime = spacetime, graph = g,
                                               type = c(1, 2, 3, 4)),
                             control.predictor = list(compute = TRUE),
                             control.compute = list(dic = TRUE, waic = TRUE))
    fits <- list(bernardinelli = fit(Y ~ 1 + time + f(county, model = "bym2", graph = g, hyper = bym2_hyper) +
                                         f(county2, time, model = "iid", hyper = pc)),
                 additive = fit(formula_add), type1 = fits_kn[["1"]], type2 = fits_kn[["2"]],
                 type3 = fits_kn[["3"]], type4 = fits_kn[["4"]])
    list(fits = fits, build = rinla_build())
}, d = d, edges = edges)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-8a9f5a1"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood,
with and without the constant $(S - 1) \log(2\pi)/2$ that the next
paragraph explains, the largest differences in the posterior means and
standard deviations of the fixed effects, of the hyperparameters and of
the fitted values, in units of the forked build’s posterior standard
deviations, and the differences in the DIC and the WAIC:

``` r
largest <- function(a, b) {
    keep <- b$sd > 0
    max(abs(as.matrix(a[keep, c("mean", "sd")]) - as.matrix(b[keep, c("mean", "sd")])) / b$sd[keep])
}
constant <- (n_area - 1) * log(2 * pi) / 2
differences <- sapply(names(results), function(k) {
    a <- results[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "the same, without the constant" = unname(a$mlik[1, 1] - constant - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar),
      "fitted values (sd)" = largest(a$summary.fitted.values, b$summary.fitted.values),
      "DIC" = a$dic$dic - b$dic$dic, "WAIC" = a$waic$waic - b$waic$waic)
})
knitr::kable(ifelse(differences == 0, "0", ifelse(abs(differences) >= 1, sprintf("%.1f", differences),
                                                  sprintf("%.1e", differences))), align = "r")
```

|  | bernardinelli | additive | type1 | type2 | type3 | type4 |
|:---|---:|---:|---:|---:|---:|---:|
| log marginal likelihood | 79.9 | 79.9 | 79.9 | 79.9 | 79.9 | 79.9 |
| the same, without the constant | 3.9e-07 | 2.8e-05 | -9.2e-04 | -1.5e-04 | -7.4e-04 | 3.6e-05 |
| fixed effects (sd) | 3.2e-03 | 6.0e-06 | 5.5e-05 | 1.1e-04 | 1.3e-04 | 1.7e-04 |
| hyperparameters (sd) | 4.1e-06 | 2.4e-04 | 2.0e-03 | 4.4e-04 | 4.7e-03 | 2.0e-03 |
| fitted values (sd) | 6.6e-03 | 1.4e-05 | 4.1e-04 | 3.5e-04 | 6.1e-04 | 4.6e-04 |
| DIC | 4.1e-03 | -7.7e-06 | -1.2e-02 | 2.0e-05 | -6.8e-03 | -2.5e-03 |
| WAIC | 8.7e-03 | 9.4e-06 | -1.3e-02 | -3.5e-04 | -1.1e-02 | -2.3e-03 |

Fits with the official program plus a single fix show which fixes
explain the differences:

- The official build’s log marginal likelihoods are higher by
  $(S - 1) \log(2\pi)/2$, about 80 for these 88 counties: its
  normalising constant of the BYM2 model leaves out that term of the
  scaled structured effect ([R-INLA bug
  036](https://github.com/ecorecipes/r-inla/tree/fix/036-bym2-rw2diid-normalising-constant)).
  The constant does not change the posterior, but R-INLA’s optimiser and
  its numerical derivatives work with values that include it, rounded
  differently. That moves the summaries of the hyperparameters, most
  where their posterior is flat: by up to $4.7 \times 10^{-3}$ posterior
  standard deviations, in the precision of the unstructured effect of
  the years of type III. With the BYM2 effect replaced by a Besag and an
  i.i.d. effect, the fix of bug 123 alone explains type III’s
  differences, and the constant is the only one of the BYM2 model’s bugs
  that the forked build fixes.
- The coefficient of time of the model of Bernardinelli differs by
  $3.2 \times 10^{-3}$ posterior standard deviations and its fitted
  values by $6.6 \times 10^{-3}$: R-INLA’s variational Bayes correction
  of the means (van Niekerk and Rue 2024) adds `FLT_EPSILON`, about
  $1.2 \times 10^{-7}$, to its matrix in the units of the nodes’
  variances, and the posterior variance of the coefficient, about
  $7.5 \times 10^{-7}$, is small enough for that to damp the correction
  ([R-INLA bug
  122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)).
- The fix of the skewness correction of the hyperparameters’ standard
  deviations ([R-INLA bug
  123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
  changes the rest in their last digits.

The DIC and the WAIC differ by up to about 0.01.

## Summary

In this vignette we:

1.  Computed expected counts by indirect standardisation and the
    standardised incidence ratios of lung cancer in Ohio.
2.  Fitted the model of Bernardinelli, with a linear trend in each
    county.
3.  Fitted an additive model of space and time.
4.  Fitted the four space-time interactions of Knorr-Held with
    `inla.knmodels`, and compared them.
5.  Built the interaction of type IV by hand, as a `generic0` effect
    with a Kronecker structure and constraints.
6.  Mapped the relative risks over time.
7.  Refitted the models with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bernardinelli1995bayesian" class="csl-entry">

Bernardinelli, L., D. Clayton, C. Pascutto, C. Montomoli, M. Ghislandi,
and M. Songini. 1995. “Bayesian Analysis of Space—Time Variation in
Disease Risk.” *Statistics in Medicine* 14 (21–22): 2433–43.
<https://doi.org/10.1002/sim.4780142112>.

</div>

<div id="ref-besag1991bayesian" class="csl-entry">

Besag, Julian, Jeremy York, and Annie Mollié. 1991. “Bayesian Image
Restoration, with Two Applications in Spatial Statistics.” *Annals of
the Institute of Statistical Mathematics* 43 (1): 1–20.
<https://doi.org/10.1007/BF00116466>.

</div>

<div id="ref-blangiardo2013spatial" class="csl-entry">

Blangiardo, Marta, Michela Cameletti, Gianluca Baio, and Håvard Rue.
2013. “Spatial and Spatio-Temporal Models with R-INLA.” *Spatial and
Spatio-Temporal Epidemiology* 4: 33–49.
<https://doi.org/10.1016/j.sste.2012.12.001>.

</div>

<div id="ref-frost2026integratednestedlaplaceapproximation"
class="csl-entry">

Frost, Simon. 2026.
*<span class="nocase">IntegratedNestedLaplaceApproximation.jl</span>:
Integrated Nested Laplace Approximation in Julia: R-INLA and
<span class="nocase">inlabru</span>*.
<https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl>.

</div>

<div id="ref-goicoa2018spatio" class="csl-entry">

Goicoa, T., A. Adin, M. D. Ugarte, and J. S. Hodges. 2018. “In
Spatio-Temporal Disease Mapping Models, Identifiability Constraints
Affect PQL and INLA Results.” *Stochastic Environmental Research and
Risk Assessment* 32 (3): 749–70.
<https://doi.org/10.1007/s00477-017-1405-0>.

</div>

<div id="ref-knorrheld2000bayesian" class="csl-entry">

Knorr-Held, Leonhard. 2000. “Bayesian Modelling of Inseparable
Space-Time Variation in Disease Risk.” *Statistics in Medicine* 19
(17–18): 2555–67.
[https://doi.org/10.1002/1097-0258(20000915/30)19:17/18\<2555::aid-sim587\>3.0.co;2-%23](https://doi.org/10.1002/1097-0258(20000915/30)19:17/18<2555::aid-sim587>3.0.co;2-%23).

</div>

<div id="ref-moraga2017spatialepiapp" class="csl-entry">

Moraga, Paula. 2017. “SpatialEpiApp : A Shiny Web Application for the
Analysis of Spatial and Spatio-Temporal Disease Data.” *Spatial and
Spatio-Temporal Epidemiology* 23: 47–57.
<https://doi.org/10.1016/j.sste.2017.08.001>.

</div>

<div id="ref-moraga2019geospatial" class="csl-entry">

Moraga, Paula. 2019. *Geospatial Health Data: Modeling and Visualization
with R-INLA and Shiny*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429341823>.

</div>

<div id="ref-vanniekerk2024low" class="csl-entry">

Niekerk, Janet van, and Håvard Rue. 2024. “Low-Rank Variational Bayes
Correction to the Laplace Method.” *Journal of Machine Learning
Research* 25 (62): 1–25. <https://jmlr.org/papers/v25/21-1405.html>.

</div>

<div id="ref-pebesma2018simple" class="csl-entry">

Pebesma, Edzer. 2018. “Simple Features for R: Standardized Support for
Spatial Vector Data.” *The R Journal* 10 (1): 439–46.
<https://doi.org/10.32614/RJ-2018-009>.

</div>

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

</div>

<div id="ref-riebler2016intuitive" class="csl-entry">

Riebler, Andrea, Sigrunn H Sørbye, Daniel Simpson, and Håvard Rue. 2016.
“An Intuitive Bayesian Spatial Model for Disease Mapping That Accounts
for Scaling.” *Statistical Methods in Medical Research* 25 (4): 1145–65.
<https://doi.org/10.1177/0962280216660421>.

</div>

<div id="ref-rue2026inla" class="csl-entry">

Rue, Håvard, Finn Lindgren, Esmail Abdul Fattah, Elias Teixeira
Krainski, and Sara Martino. 2026. *INLA: Full Bayesian Analysis of
Latent Gaussian Models Using Integrated Nested Laplace Approximations*.
<https://www.r-inla.org>.

</div>

<div id="ref-rue2009approximate" class="csl-entry">

Rue, Håvard, Sara Martino, and Nicolas Chopin. 2009. “Approximate
Bayesian Inference for Latent Gaussian Models by Using Integrated Nested
Laplace Approximations.” *Journal of the Royal Statistical Society
Series B: Statistical Methodology* 71 (2): 319–92.
<https://doi.org/10.1111/j.1467-9868.2008.00700.x>.

</div>

<div id="ref-schrodle2011spatio" class="csl-entry">

Schrödle, Birgit, and Leonhard Held. 2011. “Spatio-Temporal Disease
Mapping Using INLA.” *Environmetrics* 22 (6): 725–34.
<https://doi.org/10.1002/env.1065>.

</div>

<div id="ref-simpson2017penalising" class="csl-entry">

Simpson, Daniel, Håvard Rue, Andrea Riebler, Thiago G. Martins, and
Sigrunn H. Sørbye. 2017. “Penalising Model Component Complexity: A
Principled, Practical Approach to Constructing Priors.” *Statistical
Science* 32 (1): 1–28. <https://doi.org/10.1214/16-STS576>.

</div>

<div id="ref-sorbye2014scaling" class="csl-entry">

Sørbye, Sigrunn Holbek, and Håvard Rue. 2014. “Scaling Intrinsic
Gaussian Markov Random Field Priors in Spatial Modelling.” *Spatial
Statistics* 8: 39–51. <https://doi.org/10.1016/j.spasta.2013.06.004>.

</div>

<div id="ref-ugarte2014fitting" class="csl-entry">

Ugarte, María Dolores, Aritz Adin, Tomas Goicoa, and Ana Fernandez
Militino. 2014. “On Fitting Spatio-Temporal Disease Mapping Models Using
Approximate Bayesian Inference.” *Statistical Methods in Medical
Research* 23 (6): 507–30. <https://doi.org/10.1177/0962280214527528>.

</div>

<div id="ref-urdangarin2022space" class="csl-entry">

Urdangarin, Arantxa, Tomás Goicoa, and María Dolores Ugarte. 2022.
“Space-Time Interactions in Bayesian Disease Mapping with Recent Tools:
Making Things Easier for Practitioners.” *Statistical Methods in Medical
Research* 31 (6): 1085–103. <https://doi.org/10.1177/09622802221079351>.

</div>

<div id="ref-waller1997hierarchical" class="csl-entry">

Waller, Lance A., Bradley P. Carlin, Hong Xia, and Alan E. Gelfand.
1997. “Hierarchical Spatio-Temporal Mapping of Disease Rates.” *Journal
of the American Statistical Association* 92 (438): 607–17.
<https://doi.org/10.1080/01621459.1997.10474012>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
