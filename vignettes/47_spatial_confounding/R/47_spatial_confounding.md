# Spatial confounding and restricted regression
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
  - [Spatial models](#spatial-models)
  - [Restricted regression](#restricted-regression)
  - [Spatio-temporal models](#spatio-temporal-models)
- [Fitting the model](#fitting-the-model)
  - [Spatial models of 2014](#spatial-models-of-2014)
  - [Restricted regression by
    constraints](#restricted-regression-by-constraints)
  - [A reduced-rank alternative](#a-reduced-rank-alternative)
  - [Spatio-temporal models](#spatio-temporal-models-1)
  - [Restricted regression as linear
    combinations](#restricted-regression-as-linear-combinations)
  - [Restricted regression by constraints in space and
    time](#restricted-regression-by-constraints-in-space-and-time)
- [Results](#results)
  - [The fixed effects](#the-fixed-effects)
  - [The spatial pattern](#the-spatial-pattern)
  - [Model comparison](#model-comparison)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Covariates in disease mapping often vary smoothly in space, as spatially
structured random effects do. When a model has both, they compete to
explain the same variation, and adding the random effect can move the
covariates’ coefficients, even change their signs, and inflate their
uncertainty: this is **spatial confounding** (Reich et al. 2006; Hodges
and Reich 2010). **Restricted spatial regression** (RSR) restricts the
random effect to the space orthogonal to the covariates, so that the
coefficients keep the values they have in the model without it (Reich et
al. 2006). It can be fitted with orthogonality constraints on the random
effect, with a reduced-rank random effect built from patterns orthogonal
to the covariates (Hughes and Haran 2013), or, as its coefficients are
linear combinations of the unrestricted model’s linear predictor, from
the unrestricted fit (Adin et al. 2023). Its intervals for the
coefficients, though, are those of the model without the random effect,
which are too narrow when the residual variation is spatially correlated
(Khan and Calder 2022).

The vignette follows Adin et al. (2023), who extend restricted
regression to the space-time interactions of Knorr-Held (2000), with the
data of their analysis: the dowry deaths in the 70 districts of Uttar
Pradesh, India, from 2001 to 2014, with six covariates. It first fits
spatial models to the last year, then the spatio-temporal models of the
paper. The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al. 2026), in R
(R Core Team 2026), with figures drawn by ggplot2 (Wickham 2016) and sf
(Pebesma 2018). The [Julia vignette](../47_spatial_confounding.qmd) fits
the same models with IntegratedNestedLaplaceApproximation.jl (Frost
2026).

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(Matrix)
library(ggplot2)
library(sf)
```

    Linking to GEOS 3.14.1, GDAL 3.8.5, PROJ 9.5.1; sf_use_s2() is TRUE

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

For each district and year the data have the number of dowry deaths, the
female population aged 15 to 49, and six covariates: the sex ratio
(women per 1000 men), the population density, the female literacy rate,
the per capita income, and the rates of murders and of burglaries (Adin
et al. 2023). They come from the repository of the paper, under the GPL,
so they are downloaded here, with the map of the districts and their
neighbourhood graph, when the vignette is rendered, and not
redistributed. For the Julia vignette the district boundaries are
written, simplified, as one row per vertex, and the pairs of
neighbouring districts as the edges of a graph:

``` r
source_url <- paste0("https://raw.githubusercontent.com/spatialstatisticsupna/Confounding_article/",
                     "250161d30ac63909f8c4a34438b3c74f0d8250c1/data/")
shapefile <- paste0("carto_up/carto_up.", c("shp", "shx", "dbf"))
for (file in c("DowryDeaths_UttarPradesh.txt", "Uttar_Pradesh_nb.graph", shapefile)) {
    if (!file.exists(file.path("..", file))) {
        dir.create(dirname(file.path("..", file)), showWarnings = FALSE)
        download.file(paste0(source_url, file), file.path("..", file), mode = "wb", quiet = TRUE)
    }
}
dowry <- read.table("../DowryDeaths_UttarPradesh.txt", header = TRUE)
g <- inla.read.graph("../Uttar_Pradesh_nb.graph")
map <- st_read("../carto_up/carto_up.shp", quiet = TRUE)
outline <- st_cast(st_simplify(st_geometry(map), dTolerance = 0.01), "MULTIPOLYGON")
rings <- st_coordinates(outline)
write.csv(data.frame(district = rings[, "L3"], part = rings[, "L2"], ring = rings[, "L1"], x = rings[, "X"],
                     y = rings[, "Y"]), "../uttar_pradesh_map.csv", row.names = FALSE)
map <- st_set_crs(map, 4326)   # longitudes and latitudes, which the shapefile does not declare
edges <- do.call(rbind, lapply(seq_len(g$n), function(i) {
    j <- g$nbs[[i]]
    j <- j[j > i]
    if (length(j)) data.frame(i = i, j = j)
}))
write.csv(edges, "../uttar_pradesh_graph.csv", row.names = FALSE)
head(dowry)
```

      dist year         state obs pop_linear  x1  x2     x3      x4       x5
    1 Agra 2001 Uttar Pradesh  63     786257 846 896 48.350 118.896 4.226010
    2 Agra 2002 Uttar Pradesh  50     815278 848 916 49.633 132.096 4.278011
    3 Agra 2003 Uttar Pradesh  55     844298 850 935 50.916 146.748 3.344268
    4 Agra 2004 Uttar Pradesh  70     873319 853 955 52.199 189.072 3.252267
    5 Agra 2005 Uttar Pradesh  38     902338 855 975 53.482 181.140 2.933052
    6 Agra 2006 Uttar Pradesh  63     931359 857 994 54.765 201.240 3.075195
             x6
    1 11.932265
    2  7.364677
    3  5.387987
    4  5.099554
    5  4.310311
    6  6.250397

``` r
c(districts = g$n, years = length(unique(dowry$year)), deaths = sum(dowry$obs), neighbour_pairs = nrow(edges))
```

          districts           years          deaths neighbour_pairs 
                 70              14           28600             172 

The districts are numbered alphabetically, as in the graph and the map.
As in the paper, the expected number of deaths applies the overall rate
to each district’s population, and the covariates are standardised:

``` r
dowry <- dowry[order(dowry$year, dowry$dist), ]
S <- g$n
T <- length(unique(dowry$year))
covariates <- paste0("X", 1:6)
d <- data.frame(O = dowry$obs, E = dowry$pop_linear * (sum(dowry$obs) / sum(dowry$pop_linear)),
                ID.area = rep(1:S, T), ID.year = rep(1:T, each = S), ID.area.year = seq_len(S * T))
d[covariates] <- scale(dowry[, paste0("x", 1:6)])
d$SMR <- d$O / d$E
summary(d$SMR)
```

       Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
    0.08895 0.64509 0.93890 1.04229 1.35765 3.11920 

## The model

### Spatial models

The spatial models use the last year, 2014. The number of deaths $O_i$
in district $i$ is Poisson with mean $E_i \theta_i$, and the log
relative risk is

$$\log \theta_i = \beta_0 + x_i^\top \beta + \xi_i,$$

with $\xi$ an intrinsic conditional autoregression (ICAR, Besag et al.
1991), of precision $\tau_\xi (D - W)$, where $W$ is the adjacency
matrix of the districts and $D$ the diagonal matrix of their numbers of
neighbours. As in the paper, the standard deviation $\tau_\xi^{-1/2}$
has an improper uniform prior. Model S1 has the covariates only, and S2
adds $\xi$.

### Restricted regression

The restricted regression constrains $\xi$ to be orthogonal to the
intercept and the covariates, the columns of $X$:
$X^\top \Omega\, \xi = 0$, in the inner product weighted by the counts
expected under S2, $\Omega = \operatorname{diag}(E_i \hat\theta_i)$,
with $\hat\theta_i$ the posterior modes of S2’s relative risks, the
weights of the Poisson likelihood’s information (Adin et al. 2023). This
is S3. Hughes and Haran (2013) build the spatial effect instead from the
patterns orthogonal to the covariates that are most spatially
autocorrelated, the leading eigenvectors of the Moran operator
$P^\perp W P^\perp$, with $P^\perp = I - X (X^\top X)^{-1} X^\top$. With
$M$ the first $q$ of them, $\xi = M z$, and $z$ has the precision
$\tau_\xi M^\top (D - W) M$ that the ICAR implies. This reduced-rank
model is S4.

### Spatio-temporal models

The spatio-temporal models of Adin et al. (2023) have the log relative
risk

$$\log \theta_{it} = \beta_0 + x_{it}^\top \beta + \xi_i + \gamma_t + \delta_{it},$$

with $\xi$ an ICAR, $\gamma$ a first-order random walk of structure
matrix $R_t$, and $\delta$ a type IV interaction of Knorr-Held (2000),
of structure matrix $R_t \otimes R_s$, with $R_s = D - W$. Its rank
deficiency is $S + T - 1$, for $S$ districts and $T$ years, and it sums
to zero over the districts in each year and over the years in each
district (Goicoa et al. 2018). All standard deviations have uniform
priors. ST1 has the covariates only, and ST2 adds the random effects.

The restricted model’s coefficients are those of the weighted
least-squares fit of the covariates to the linear predictor $\eta$ of
the unrestricted model, with ST2’s weights $\Omega$:

$$\beta^* = (X^\top \Omega X)^{-1} X^\top \Omega\, \eta,$$

a linear combination of $\eta$ (Adin et al. 2023). ST3 computes them
from ST2’s fit, and ST4 fits the restricted model with orthogonality
constraints on the three random effects.

## Fitting the model

### Spatial models of 2014

The uniform prior on the standard deviation is written for R-INLA as an
`expression:` prior on the log precision:

``` r
d14 <- d[d$ID.year == T, ]
Qs <- -inla.graph2matrix(g)
diag(Qs) <- g$nnbs
sdunif <- "expression:
  logdens = -log_precision / 2;
  return(logdens)"
hyper <- list(prec = list(prior = sdunif))
fit <- function(formula, data, ...) {
    inla(formula, family = "poisson", data = data, E = E, control.predictor = list(compute = TRUE),
         control.compute = list(dic = TRUE, waic = TRUE), ...)
}
formula_s1 <- O ~ X1 + X2 + X3 + X4 + X5 + X6
formula_s2 <- update(formula_s1, . ~ . + f(ID.area, model = "besag", graph = Qs, hyper = hyper))
fit_s1 <- fit(formula_s1, d14)
fit_s2 <- fit(formula_s2, d14)
fit_s2$summary.hyperpar
```

                              mean       sd 0.025quant 0.5quant 0.975quant     mode
    Precision for ID.area 5.094051 1.617882   2.711829 4.835319   8.961691 4.380608

### Restricted regression by constraints

The seven constraints of S3 replace the ICAR’s sum-to-zero constraint,
so $\xi$ is a `generic0` effect with the ICAR’s structure matrix and a
rank deficiency of 7:

``` r
X14 <- cbind(1, as.matrix(d14[covariates]))
omega14 <- fit_s2$summary.fitted.values$mode * d14$E
constraints_s3 <- list(A = t(X14 * omega14), e = rep(0, 7))
formula_s3 <- update(formula_s1, . ~ . + f(ID.area, model = "generic0", Cmatrix = Qs, rankdef = 7, constr = FALSE,
                                           extraconstr = constraints_s3, hyper = hyper))
fit_s3 <- fit(formula_s3, d14)
```

### A reduced-rank alternative

For S4 the `z` model of R-INLA takes the matrix $M$ of the first
$q = 10$ of the 70 eigenvectors, and the structure matrix
$M^\top (D - W) M$ of $z$. The eigenvalues fall off quickly:

``` r
adjacency <- inla.graph2matrix(g)
diag(adjacency) <- 0
P <- diag(S) - X14 %*% solve(crossprod(X14), t(X14))
moran <- eigen(P %*% as.matrix(adjacency) %*% P, symmetric = TRUE)
q <- 10
M <- moran$vectors[, 1:q]
round(moran$values[1:(q + 1)], 3)
```

     [1] 4.470 4.279 3.862 3.567 3.041 2.577 2.460 2.343 2.270 2.071 1.871

``` r
structure_s4 <- as.matrix(crossprod(M, Qs %*% M))
structure_s4 <- (structure_s4 + t(structure_s4)) / 2   # symmetric to the last bit
formula_s4 <- update(formula_s1, . ~ . + f(ID.area, model = "z", Z = M, Cmatrix = structure_s4, hyper = hyper))
fit_s4 <- fit(formula_s4, d14)
```

### Spatio-temporal models

The interaction’s constraints are its sums over the years in each
district and over the districts in each year, with one of each dropped,
as `constr = TRUE` already makes the total zero:

``` r
Rt <- crossprod(diff(diag(T)))
Rst <- kronecker(Rt, Qs)
over_years <- kronecker(matrix(1, T, 1), diag(S))   # a district's sum over the years
over_areas <- kronecker(diag(T), matrix(1, S, 1))   # a year's sum over the districts
constraints_st2 <- rbind(t(over_years)[-1, ], t(over_areas)[-1, ])
formula_st1 <- formula_s1
formula_st2 <- update(formula_st1, . ~ . +
                          f(ID.area, model = "besag", graph = Qs, hyper = hyper) +
                          f(ID.year, model = "rw1", hyper = hyper) +
                          f(ID.area.year, model = "generic0", Cmatrix = Rst, rankdef = S + T - 1, constr = TRUE,
                            extraconstr = list(A = constraints_st2, e = rep(0, nrow(constraints_st2))),
                            hyper = hyper))
fit_st1 <- fit(formula_st1, d)
fit_st2 <- fit(formula_st2, d)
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

### Restricted regression as linear combinations

ST3 refits ST2 with the seven linear combinations $\beta^*$ of the
predictor, whose posteriors R-INLA computes from the same approximation:

``` r
X <- cbind(1, as.matrix(d[covariates]))
omega <- fit_st2$summary.fitted.values$mode * d$E
H <- solve(crossprod(X, omega * X), t(omega * X))
lincombs <- inla.make.lincombs(Predictor = H)
names(lincombs) <- rownames(fit_st1$summary.fixed)
fit_st3 <- fit(formula_st2, d, lincomb = lincombs)
fit_st3$summary.lincomb.derived[, c("mean", "sd", "0.025quant", "0.975quant")]
```

                       mean          sd  0.025quant  0.975quant
    (Intercept)  0.02951106 0.006133627  0.01748355  0.04153841
    X1          -0.23045135 0.008160405 -0.24645311 -0.21444962
    X2          -0.09024723 0.006085167 -0.10217964 -0.07831482
    X3           0.09455507 0.007653250  0.07954782  0.10956235
    X4          -0.06512878 0.008114324 -0.08104021 -0.04921743
    X5           0.09058161 0.007670022  0.07554147  0.10562178
    X6           0.04240223 0.006308190  0.03003251  0.05477199

### Restricted regression by constraints in space and time

ST4 constrains $\xi$ and $\gamma$ to be orthogonal to the intercept and
the covariates, summed over the years and over the districts:
$X^\top \Omega (\mathbf 1_T \otimes I_S)\, \xi = 0$ and
$X^\top \Omega (I_T \otimes \mathbf 1_S)\, \gamma = 0$, seven
constraints each. It constrains $\delta$ to be orthogonal to the
covariates, with its weighted sums over the years in each district and
over the districts in each year zero: 89 constraints, after one
redundant one is dropped. The effects are `generic0` effects with these
constraints and rank deficiencies (Adin et al. 2023):

``` r
constraints_st4 <- function(omega) {
    interaction <- rbind(t(omega * X[, -1]), t(omega * over_years), t(omega * over_areas))
    list(area = crossprod(X, omega * over_years), year = crossprod(X, omega * over_areas),
         interaction = interaction[-nrow(interaction), ])
}
B <- constraints_st4(omega)
sapply(B, nrow)
```

           area        year interaction 
              7           7          89 

``` r
formula_st4 <- update(formula_st1, . ~ . +
                          f(ID.area, model = "generic0", Cmatrix = Qs, rankdef = 7, constr = FALSE,
                            extraconstr = list(A = B$area, e = rep(0, 7)), hyper = hyper) +
                          f(ID.year, model = "generic0", Cmatrix = Rt, rankdef = 7, constr = FALSE,
                            extraconstr = list(A = B$year, e = rep(0, 7)), hyper = hyper) +
                          f(ID.area.year, model = "generic0", Cmatrix = Rst, rankdef = S + T - 1 + 7, constr = FALSE,
                            extraconstr = list(A = B$interaction, e = rep(0, nrow(B$interaction))),
                            hyper = hyper))
fit_st4 <- fit(formula_st4, d)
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

## Results

### The fixed effects

The posterior means and standard deviations of the coefficients in the
spatial models:

``` r
fixed_table <- function(fits) {
    round(do.call(cbind, lapply(fits, function(f) f$summary.fixed[, c("mean", "sd")])), 3)
}
fits_s <- list(S1 = fit_s1, S2 = fit_s2, S3 = fit_s3, S4 = fit_s4)
fixed_table(fits_s)
```

                S1.mean S1.sd S2.mean S2.sd S3.mean S3.sd S4.mean S4.sd
    (Intercept)   0.160 0.036   0.131 0.071   0.174 0.036   0.132 0.037
    X1           -0.280 0.032  -0.184 0.066  -0.278 0.031  -0.281 0.031
    X2           -0.053 0.018  -0.018 0.036  -0.055 0.018  -0.054 0.018
    X3           -0.025 0.034  -0.041 0.080  -0.017 0.034   0.005 0.034
    X4           -0.042 0.023  -0.046 0.044  -0.045 0.022  -0.051 0.022
    X5            0.106 0.039   0.090 0.087   0.119 0.040   0.098 0.041
    X6            0.067 0.025   0.076 0.053   0.064 0.026   0.075 0.027

In 2014, adding the spatial effect (S2) moves the coefficients of the
sex ratio, from −0.280 to −0.184, and of the population density, from
−0.053 to −0.018, towards zero, and about doubles every standard
deviation. The restricted models S3 and S4 bring the coefficients back
close to S1’s, all within one of S1’s standard deviations, and with S1’s
standard deviations: the spatial effect no longer competes with the
covariates.

and in the spatio-temporal models:

``` r
restricted <- fit_st3$summary.lincomb.derived[, c("mean", "sd")]
cbind(fixed_table(list(ST1 = fit_st1, ST2 = fit_st2)), ST3 = round(restricted, 3),
      fixed_table(list(ST4 = fit_st4)))
```

                ST1.mean ST1.sd ST2.mean ST2.sd ST3.mean ST3.sd ST4.mean ST4.sd
    (Intercept)   -0.007  0.006   -0.061  0.007    0.030  0.006    0.022  0.006
    X1            -0.237  0.008   -0.092  0.047   -0.230  0.008   -0.228  0.008
    X2            -0.092  0.006   -0.007  0.032   -0.090  0.006   -0.095  0.006
    X3             0.099  0.008   -0.048  0.050    0.095  0.008    0.097  0.008
    X4            -0.066  0.008   -0.020  0.030   -0.065  0.008   -0.068  0.008
    X5             0.083  0.008    0.084  0.020    0.091  0.008    0.088  0.008
    X6             0.042  0.006    0.054  0.016    0.042  0.006    0.043  0.006

Over the 14 years the confounding is stronger. In ST2 the coefficients
of the sex ratio, from −0.237 to −0.092, of the density, from −0.092 to
−0.007, and of the income, from −0.066 to −0.020, move towards zero,
that of literacy changes sign, from 0.099 to −0.048, and the standard
deviations grow by factors of between 2.6 and 6.6. The restricted models
ST3 and ST4 agree with each other, and their coefficients of the
covariates with ST1’s, within about one of ST1’s standard deviations.
They also have ST1’s standard deviations, those of a model that ignores
the spatio-temporal dependence, which Khan and Calder (2022) find too
small.

``` r
summaries <- c(lapply(fits_s, function(f) f$summary.fixed),
               list(ST1 = fit_st1$summary.fixed, ST2 = fit_st2$summary.fixed,
                    ST3 = fit_st3$summary.lincomb.derived, ST4 = fit_st4$summary.fixed))
labels <- c("sex ratio", "density", "literacy", "income", "murder", "burglary")
kinds <- c("1: no random effects", "2: random effects", "3: restricted (S3 constraints, ST3 combinations)",
           "4: restricted (S4 reduced rank, ST4 constraints)")
estimates <- do.call(rbind, lapply(names(summaries), function(k) {
    s <- summaries[[k]][-1, ]
    data.frame(model = factor(kinds[as.integer(substring(k, nchar(k)))], kinds),
               covariate = factor(labels, rev(labels)), mean = s$mean, lower = s$`0.025quant`,
               upper = s$`0.975quant`,
               panel = if (startsWith(k, "ST")) "spatio-temporal, 2001-14" else "spatial, 2014")
}))
ggplot(estimates, aes(x = mean, y = covariate, colour = model)) +
    geom_vline(xintercept = 0, colour = "grey") +
    geom_pointrange(aes(xmin = lower, xmax = upper), position = position_dodge(width = 0.7), size = 0.2) +
    facet_wrap(~panel) +
    labs(x = "coefficient", y = NULL, colour = NULL) +
    guides(colour = guide_legend(ncol = 2)) +
    theme_minimal() +
    theme(legend.position = "bottom")
```

<div id="fig-fixed">

![](47_spatial_confounding_files/figure-commonmark/fig-fixed-1.svg)

Figure 1: Posterior means and 95% intervals of the coefficients of the
standardised covariates, in the spatial models of 2014 and in the
spatio-temporal models.

</div>

### The spatial pattern

``` r
standardise <- function(v) (v - mean(v)) / sd(v)
panels <- c("log SMR", "female literacy", "spatial effect of S2")
maps <- st_sf(panel = factor(rep(panels, each = S), panels),
              value = c(standardise(log(d14$SMR)), standardise(dowry$x3[dowry$year == 2014]),
                        standardise(fit_s2$summary.random$ID.area$mean)),
              geometry = rep(st_geometry(map), 3))
ggplot(maps) +
    geom_sf(aes(fill = value), colour = "white", linewidth = 0.1) +
    scale_fill_viridis_c(limits = c(-1, 1) * max(abs(maps$value)), name = "standardised") +
    facet_wrap(~panel) +
    theme_void()
```

<div id="fig-maps">

![](47_spatial_confounding_files/figure-commonmark/fig-maps-1.png)

Figure 2: The log standardised mortality ratios of 2014 (log SMR), the
female literacy rate of 2014 and the posterior mean of the spatial
effect of S2, each standardised to mean 0 and standard deviation 1.

</div>

The risk and the covariates vary smoothly over the state. The log SMRs
are high in the west and south-west and low in the east, and the female
literacy rate is lowest across the north. The spatial effect of S2
follows the log SMRs closely, and so takes over part of the variation
that the covariates explain in S1.

### Model comparison

``` r
t(sapply(c(fits_s, list(ST1 = fit_st1, ST2 = fit_st2, ST4 = fit_st4)),
         function(f) c(DIC = f$dic$dic, WAIC = f$waic$waic)))
```

              DIC      WAIC
    S1   602.2251  619.9689
    S2   485.1957  481.4634
    S3   486.4230  482.5390
    S4   529.7345  552.2421
    ST1 8480.2013 8504.7969
    ST2 6201.2645 6221.0469
    ST4 6725.4742 6908.4140

The random effects improve the fit a great deal: S2’s DIC is 117 below
S1’s, and ST2’s 2279 below ST1’s. S3 fits as well as S2, within 1.3 in
DIC: its constraints only move the part of the spatial effect that the
covariates can explain into the fixed effects. S4, with 10 of the 70
patterns, fits worse, by 44. ST4 fits much worse than ST2, by 524: its
constraints remove directions of the random effects that the covariates
cannot take over, as the covariates change from year to year and the
spatial effect does not. ST3 is ST2’s fit, with its criteria.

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
vignette’s comparison. The weights of the restricted models come from
each build’s own fits, and are written as well, so that the Julia
vignette can impose the same constraints.

``` r
source("../../rinla_builds.R")
results <- list(S1 = fit_s1, S2 = fit_s2, S3 = fit_s3, S4 = fit_s4, ST1 = fit_st1, ST2 = fit_st2, ST3 = fit_st3,
                ST4 = fit_st4)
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
forked <- with_rinla_fork(function(d, d14, Qs, Rt, Rst, M, structure_s4, X14, X, over_years, over_areas, S, T,
                                   constraints_st2, constraints_st4, formulas, lincomb_names) {
    sdunif <- "expression:
      logdens = -log_precision / 2;
      return(logdens)"
    hyper <- list(prec = list(prior = sdunif))
    fit <- function(formula, data, ...) {
        environment(formula) <- parent.frame()
        inla(formula, family = "poisson", data = data, E = E, control.predictor = list(compute = TRUE),
             control.compute = list(dic = TRUE, waic = TRUE), ...)
    }
    fits <- list(S1 = fit(formulas$s1, d14), S2 = fit(formulas$s2, d14))
    omega14 <- fits$S2$summary.fitted.values$mode * d14$E
    constraints_s3 <- list(A = t(X14 * omega14), e = rep(0, 7))
    fits$S3 <- fit(formulas$s3, d14)
    fits$S4 <- fit(formulas$s4, d14)
    fits$ST1 <- fit(formulas$st1, d)
    fits$ST2 <- fit(formulas$st2, d)
    omega <- fits$ST2$summary.fitted.values$mode * d$E
    lincombs <- inla.make.lincombs(Predictor = solve(crossprod(X, omega * X), t(omega * X)))
    names(lincombs) <- lincomb_names
    fits$ST3 <- fit(formulas$st2, d, lincomb = lincombs)
    environment(constraints_st4) <- environment()
    B <- constraints_st4(omega)
    fits$ST4 <- fit(formulas$st4, d)
    list(fits = fits, build = rinla_build(), omega = omega)
}, d = d, d14 = d14, Qs = Qs, Rt = Rt, Rst = Rst, M = M, structure_s4 = structure_s4, X14 = X14, X = X,
   over_years = over_years, over_areas = over_areas, S = S, T = T, constraints_st2 = constraints_st2,
   constraints_st4 = constraints_st4, lincomb_names = names(lincombs),
   formulas = list(s1 = formula_s1, s2 = formula_s2, s3 = formula_s3, s4 = formula_s4, st1 = formula_st1,
                   st2 = formula_st2, st4 = formula_st4))
write_rinla_results(forked$fits, "fixes", info = forked$build)
write.csv(data.frame(official = sprintf("%.17g", omega), fixes = sprintf("%.17g", forked$omega)),
          "../st2_weights.csv", row.names = FALSE, quote = FALSE)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-8a9f5a1"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood,
the largest differences in the posterior means and standard deviations
of the fixed effects (of the linear combinations, for ST3), of the
hyperparameters and of the fitted values, in units of the forked build’s
posterior standard deviations, and the differences in the DIC and the
WAIC:

``` r
largest <- function(a, b) {
    keep <- b$sd > 0
    max(abs(as.matrix(a[keep, c("mean", "sd")]) - as.matrix(b[keep, c("mean", "sd")])) / b$sd[keep])
}
differences <- sapply(names(results), function(k) {
    a <- results[[k]]
    b <- forked$fits[[k]]
    fixed <- if (k == "ST3") "summary.lincomb.derived" else "summary.fixed"
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a[[fixed]], b[[fixed]]),
      "hyperparameters (sd)" = if (is.null(b$summary.hyperpar)) 0 else largest(a$summary.hyperpar, b$summary.hyperpar),
      "fitted values (sd)" = largest(a$summary.fitted.values, b$summary.fitted.values),
      "DIC" = a$dic$dic - b$dic$dic, "WAIC" = a$waic$waic - b$waic$waic)
})
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|  | S1 | S2 | S3 | S4 | ST1 | ST2 | ST3 | ST4 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| log marginal likelihood | 0 | 2.9e-07 | 1.3e-05 | 8.4e-08 | 0 | -1.2e-07 | -1.2e-07 | 1.5e-03 |
| fixed effects (sd) | 1.9e-07 | 2.6e-07 | 2.5e-05 | 2.2e-07 | 7.6e-07 | 5.3e-07 | 6.4e-05 | 1.4e-04 |
| hyperparameters (sd) | 0 | 1.8e-08 | 4.4e-07 | 1.1e-08 | 0 | 6.5e-07 | 6.5e-07 | 7.1e-03 |
| fitted values (sd) | 2.4e-07 | 5.5e-07 | 3.4e-06 | 2.8e-07 | 2.1e-06 | 1.3e-06 | 1.3e-06 | 6.9e-04 |
| DIC | -4.5e-08 | -4.8e-07 | -1.6e-05 | -1.9e-07 | 1.0e-07 | 1.9e-06 | 1.9e-06 | -7.5e-03 |
| WAIC | 7.5e-08 | -4.9e-07 | -2.2e-05 | 2.7e-07 | 3.5e-07 | 4.1e-06 | 4.1e-06 | -2.0e-02 |

The unrestricted models’ fits differ by at most $7.6 \times 10^{-7}$
posterior standard deviations. Two fixes explain them, as fits with the
official program plus each fix show. R-INLA’s variational Bayes
correction of the means (van Niekerk and Rue 2024) adds `FLT_EPSILON` to
its matrix in the units of the nodes’ variances, which damps the
correction of the fixed effects ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)),
and the skewness correction of the hyperparameters’ standard deviations
starts one of its two evaluations from the latent field that the other
left ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)),
which moves the hyperparameters and the log marginal likelihoods.

The restricted models differ more, through their weights, the posterior
modes of the fitted values of S2 and ST2. The official build takes the
mode of a transformed marginal as the vertex of a parabola through three
of its quadrature points, and the forked build maximises the transformed
density instead
([hrue/r-inla#130](https://github.com/hrue/r-inla/issues/130), item 15):
the weights differ by up to $3 \times 10^{-5}$ relative. Given the
forked build’s weights, the official build’s fits of S3 and ST3 differ
from the forked build’s by at most $1.4 \times 10^{-6}$ posterior
standard deviations, and its fit of ST4 by $3.4 \times 10^{-4}$, which
the fix of bug 123 brings down to $4.4 \times 10^{-6}$. With 103
constraints on weakly identified effects, ST4 amplifies small changes:
the weights move its hyperparameters by up to $7.1 \times 10^{-3}$
posterior standard deviations, its DIC by $7.5 \times 10^{-3}$ and its
WAIC by $2.0 \times 10^{-2}$. All are far smaller than the posterior
uncertainty.

## Summary

In this vignette we:

1.  Prepared the dowry deaths in the districts of Uttar Pradesh, with
    expected counts and standardised covariates.
2.  Saw a spatial effect confound the covariates’ coefficients in a
    spatial model of one year.
3.  Removed the confounding by restricted regression, with orthogonality
    constraints and with a reduced-rank effect built from patterns
    orthogonal to the covariates.
4.  Fitted the spatio-temporal models of Adin et al. (2023), and the
    restricted regression both as linear combinations of the predictor
    and with constraints.
5.  Compared the models’ coefficients and criteria.
6.  Refitted the models with the forked build of R-INLA, and named the
    fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-adin2023alleviating" class="csl-entry">

Adin, Aritz, Tomás Goicoa, James S Hodges, Patrick M Schnell, and María
D Ugarte. 2023. “Alleviating Confounding in Spatio-Temporal Areal Models
with an Application on Crimes Against Women in India.” *Statistical
Modelling* 23 (1): 9–30. <https://doi.org/10.1177/1471082X211015452>.

</div>

<div id="ref-besag1991bayesian" class="csl-entry">

Besag, Julian, Jeremy York, and Annie Mollié. 1991. “Bayesian Image
Restoration, with Two Applications in Spatial Statistics.” *Annals of
the Institute of Statistical Mathematics* 43 (1): 1–20.
<https://doi.org/10.1007/BF00116466>.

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

<div id="ref-hodges2010adding" class="csl-entry">

Hodges, James S., and Brian J. Reich. 2010. “Adding Spatially-Correlated
Errors Can Mess up the Fixed Effect You Love.” *The American
Statistician* 64 (4): 325–34. <https://doi.org/10.1198/tast.2010.10052>.

</div>

<div id="ref-hughes2013dimension" class="csl-entry">

Hughes, John, and Murali Haran. 2013. “Dimension Reduction and
Alleviation of Confounding for Spatial Generalized Linear Mixed Models.”
*Journal of the Royal Statistical Society Series B: Statistical
Methodology* 75 (1): 139–59.
<https://doi.org/10.1111/j.1467-9868.2012.01041.x>.

</div>

<div id="ref-khan2022restricted" class="csl-entry">

Khan, Kori, and Catherine A. Calder. 2022. “Restricted Spatial
Regression Methods: Implications for Inference.” *Journal of the
American Statistical Association* 117 (537): 482–94.
<https://doi.org/10.1080/01621459.2020.1788949>.

</div>

<div id="ref-knorrheld2000bayesian" class="csl-entry">

Knorr-Held, Leonhard. 2000. “Bayesian Modelling of Inseparable
Space-Time Variation in Disease Risk.” *Statistics in Medicine* 19
(17–18): 2555–67.
[https://doi.org/10.1002/1097-0258(20000915/30)19:17/18\<2555::aid-sim587\>3.0.co;2-%23](https://doi.org/10.1002/1097-0258(20000915/30)19:17/18<2555::aid-sim587>3.0.co;2-%23).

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

<div id="ref-reich2006effects" class="csl-entry">

Reich, Brian J., James S. Hodges, and Vesna Zadnik. 2006. “Effects of
Residual Smoothing on the Posterior of the Fixed Effects in
Disease-Mapping Models.” *Biometrics* 62 (4): 1197–206.
<https://doi.org/10.1111/j.1541-0420.2006.00617.x>.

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

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
