# Residuals, cross-validation and scores for point processes with inlabru
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The models](#the-models)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [Residuals](#residuals)
  - [Leave-group-out
    cross-validation](#leave-group-out-cross-validation)
  - [Information criteria](#information-criteria)
  - [Scores of held-out counts](#scores-of-held-out-counts)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

`65_lgcp_covariates` compared log-Gaussian Cox processes for the gorilla
nests by the deviance information criterion. This vignette checks such
models in four other ways:

- **Residuals** (Baddeley et al. 2005): for a region $B$, the number of
  points in it minus the number the model expects there,
  $$R_h(B) = \sum_{x_i \in B} h(x_i) - \int_B h(s)\, \lambda(s)\, ds,$$
  with the weight $h = 1$ (raw residuals), $h = 1/\lambda$ (inverse
  residuals) or $h = 1/\sqrt{\lambda}$ (Pearson residuals). Under the
  model, $R_h(B)$ has mean zero; a posterior sample of $\lambda$ gives a
  sample of the residual (Peddinenikalva and Lindgren 2026).
- **Leave-group-out cross-validation** (Liu et al. 2025; Adin et al.
  2024): the predictive density of the points in a block of the region,
  and of the absence of points elsewhere in it, given the data outside
  the block, for every block of a partition, from a single fit (Borchers
  et al. 2026).
- **Information criteria for point processes**: DIC and WAIC computed as
  the limits of criteria for the counts of ever finer partitions of the
  region, or for the counts of a given partition.
- **Proper scores** (Gneiting and Raftery 2007; Lindgren 2025) of the
  predictions of the counts in blocks left out of a fit.

The models are four of those of `65_lgcp_covariates`, without and with
the vegetation type $v(s)$ and a Matérn field $u(s)$:

| Model              | Log intensity $\log \lambda(s)$          |
|:-------------------|:-----------------------------------------|
| `hpp`              | $\beta_0$, a homogeneous Poisson process |
| `vegetation`       | $\beta_{v(s)}$                           |
| `field`            | $\beta_0 + u(s)$                         |
| `vegetation_field` | $\beta_{v(s)} + u(s)$                    |

The vignette follows three inlabru articles: “Residual analysis of
spatial point process models using Bayesian methods” (Peddinenikalva and
Lindgren 2026), “LGCPs – Model comparison using cross validation”
(Borchers et al. 2026) and “Prediction scores” (Lindgren 2025). The data
are the locations of the gorilla nests in the Kagwene Gorilla Sanctuary,
Cameroon, and a map of its vegetation (Funwi-Gabga and Mateu 2012), from
spatstat.data (Baddeley et al. 2025) through inlabru. The models are
fitted by inlabru (Bachl et al. 2019; Lindgren and Bachl 2026) with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
R-INLA (Rue et al. 2017, 2026), with meshes, integration points and
partitions from fmesher (Lindgren 2026), inlabru and terra (Hijmans et
al. 2026), in R (R Core Team 2026), with maps drawn by ggplot2 (Wickham
2016) and sf (Pebesma 2018). The [Julia
vignette](../70_point_process_checking.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(inlabru)
library(fmesher)
library(ggplot2)
library(sf)
```

    Linking to GEOS 3.14.1, GDAL 3.8.5, PROJ 9.5.1; sf_use_s2() is TRUE

``` r
library(terra)
```

    terra 1.9.11

``` r
library(Matrix)
```

R-INLA runs on one thread, with the TAUCS sparse solver and without its
internal online optimisations, which makes its results reproducible: by
default it runs in parallel and tunes some of its routines by timing
them, so the last digits of its results vary from run to run, apart from
a tuning step at start-up that R-INLA always times (rarely, it changes
the last digits of a fit with many likelihood terms, such as a Cox
process). TAUCS also avoids the expired evaluation licence of R-INLA’s
default solver. inlabru passes these settings on to R-INLA.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

inlabru’s `gorillas_sf` holds the 647 nests, the boundary of the survey
region and a mesh, in kilometres, and `gorillas_sf_gcov()` maps of the
region, of which this vignette uses the vegetation type (see
`65_lgcp_covariates`). The data were collected by the Wildlife
Conservation Society Takamanda-Mone Landscape Project (WCS-TMLP). They
are distributed under the GNU General Public License, so they are not
part of this repository: this vignette writes them to the CSV files that
the Julia vignette reads (render this vignette first), with 17
significant digits, so that both read the same numbers.

``` r
data(gorillas_sf, package = "inlabru")
nests <- gorillas_sf$nests
boundary <- gorillas_sf$boundary
mesh <- gorillas_sf$mesh
vegetation_map <- gorillas_sf_gcov()$vegetation
write_exact <- function(df, file) {
    df[] <- lapply(df, function(v) if (is.double(v)) sprintf("%.17g", v) else v)
    write.csv(df, file, row.names = FALSE, quote = FALSE)
}
xy <- st_coordinates(nests)
write_exact(data.frame(x = xy[, "X"], y = xy[, "Y"]), "../nests.csv")
xy <- st_coordinates(boundary)
write_exact(data.frame(x = xy[, "X"], y = xy[, "Y"]), "../boundary.csv")
write_exact(data.frame(x = mesh$loc[, 1], y = mesh$loc[, 2]), "../mesh_vertices.csv")
write.csv(setNames(as.data.frame(mesh$graph$tv), c("v1", "v2", "v3")), "../mesh_triangles.csv",
          row.names = FALSE)
map_cells <- as.data.frame(vegetation_map, xy = TRUE)
write_exact(transform(map_cells, vegetation = as.character(vegetation)), "../vegetation.csv")
write_exact(as.data.frame(as.list(as.vector(ext(vegetation_map)))), "../vegetation_extent.csv")
c(nests = nrow(nests), mesh_nodes = mesh$n, area = as.numeric(st_area(boundary)))
```

         nests mesh_nodes       area 
     647.00000 1500.00000   19.87366 

## The models

The field $u$ is a Matérn field on the mesh with the PC priors of
`65_lgcp_covariates` (Fuglstad et al. 2019): $P(\sigma > 1) = 0.01$ and
$P(\rho < 0.1) = 0.01$, in kilometres. The vegetation has one effect per
type (`factor_full`), so the models with it have no intercept:

``` r
matern <- inla.spde2.pcmatern(mesh, prior.sigma = c(1, 0.01), prior.range = c(0.1, 0.01))
components <- list(
    hpp = geometry ~ Intercept(1),
    vegetation = geometry ~ vegetation(vegetation_map, model = "factor_full") - 1,
    field = geometry ~ field(geometry, model = matern) + Intercept(1),
    vegetation_field = geometry ~ vegetation(vegetation_map, model = "factor_full") +
        field(geometry, model = matern) - 1)
predictors <- list(hpp = ~ Intercept, vegetation = ~ vegetation, field = ~ field + Intercept,
                   vegetation_field = ~ vegetation + field)
```

`predictors` holds each model’s log intensity, as expressions of its
components, for the predictions below.

## Fitting the models

The cross-validation leaves out one block of the region at a time.
inlabru’s `cv_partition` lays a grid over the region, here of 20 by 20
cells, and cuts its cells to the region’s boundary. Each nest is given
the number of its block, the first that contains it, in the column
`.block`:

``` r
blocks <- cv_partition(boundary, nrows = 20, ncols = 20, chess = FALSE)
nests$.block <- sapply(st_intersects(nests, blocks), `[`, 1)
c(blocks = nrow(blocks), area = sum(as.numeric(st_area(blocks))))
```

       blocks      area 
    194.00000  19.87366 

The blocks are about 0.36 km wide and 0.30 km high, and those on the
boundary are smaller.

With the blocks as the samplers, the integration points are computed
block by block, so that the likelihood splits into one part per block:
its points, and the integral of the intensity over it. `control.gcpo`
then asks R-INLA for the leave-group-out cross-validation, with each
block left out as a whole (`type.cv = "joint"`). The fits also compute
DIC and WAIC:

``` r
fit_model <- function(components) {
    lgcp(components, nests, samplers = blocks, domain = list(geometry = mesh),
         control.gcpo = list(enable = TRUE, type.cv = "joint"),
         options = list(control.compute = list(dic = TRUE, waic = TRUE)))
}
fits <- lapply(components, fit_model)
summary(fits$vegetation_field)
```

    inlabru version: 2.15.0.9007 
    INLA version: 26.11.21 
    Latent components:
    vegetation: main = factor(vegetation_map)
    field: main = spde(geometry)
    Observation models:
      Model tag: <No tag>
        Family: 'cp'
        Data class: 'sf', 'tbl_df', 'tbl', 'data.frame'
        Response class: 'numeric'
        Predictor: geometry ~ vegetation + field
        Additive/Linear/Rowwise: TRUE/TRUE/TRUE
        Used components: effect[vegetation, field], latent[] 
    Time used:
        Pre = 1.03, Running = 23.7, Post = 0.147, Total = 24.9 
    Random effects:
      Name    Model
        vegetation IID model
       field SPDE2 model

    Model hyperparameters:
                    mean    sd 0.025quant 0.5quant 0.975quant mode
    Range for field 3.11 0.619       2.09     3.04       4.52 2.90
    Stdev for field 2.22 0.368       1.60     2.19       3.05 2.12

    Deviance Information Criterion (DIC) ...............: -4827.39
    Deviance Information Criterion (DIC, saturated) ....: 320199.22
    Effective number of parameters .....................: 89.52

    Watanabe-Akaike information criterion (WAIC) ...: -4681.30
    Effective number of parameters .................: 205.33

    Marginal log-Likelihood:  2345.58 
    , GCPO is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### Residuals

The residuals are computed on a coarser partition, a grid of 5 by 5
cells cut to the region, from `cv_partition`. `fm_int` gives each cell’s
integration points, numbered by cell in `.block`, and `st_intersects`
each nest’s cell:

``` r
cells <- cv_partition(boundary, nrows = 5, ncols = 5, chess = FALSE)
ips_cells <- fm_int(mesh, samplers = cells)
nest_cell <- sapply(st_intersects(nests, cells), `[`, 1)
c(cells = nrow(cells), integration_points = nrow(ips_cells))
```

                 cells integration_points 
                    21               1599 

A residual is a sum over the nests of a cell minus a weighted sum over
its integration points. With the nests and the integration points in one
table, two sparse matrices make these sums for every cell at once:
`A_sum` adds up the nests in each cell, and `A_int` the integration
points, with their weights:

``` r
points <- rbind(st_sf(weight = 0, cell = nest_cell, geometry = st_geometry(nests)),
                st_sf(weight = ips_cells$weight, cell = ips_cells$.block,
                      geometry = st_geometry(ips_cells)))
is_nest <- seq_len(nrow(points)) <= nrow(nests)
A_sum <- sparseMatrix(i = points$cell[is_nest], j = which(is_nest), x = 1,
                      dims = c(nrow(cells), nrow(points)))
A_int <- sparseMatrix(i = points$cell[!is_nest], j = which(!is_nest), x = points$weight[!is_nest],
                      dims = c(nrow(cells), nrow(points)))
```

`generate` draws 1000 joint posterior samples of the intensity at all
the points, one column per sample, and the residuals of each cell follow
for each sample (R-INLA’s sampler takes its own seed, `seed`, besides
R’s). An intercept is the same at every point, and `generate` gives it
once per sample, so it is repeated for every point:

``` r
residual_samples <- function(fit, predictor, seed) {
    set.seed(seed)
    eta <- generate(fit, points, predictor, n.samples = 1000, seed = seed)
    if (nrow(eta) == 1) eta <- eta[rep(1, nrow(points)), , drop = FALSE]
    lambda <- exp(eta)
    list(raw = as.matrix(A_sum %*% (lambda^0) - A_int %*% lambda),
         inverse = as.matrix(A_sum %*% (1 / lambda) - A_int %*% (lambda > 0)),
         pearson = as.matrix(A_sum %*% (1 / sqrt(lambda)) - A_int %*% sqrt(lambda)))
}
residuals <- Map(residual_samples, fits, predictors, 20261270L + seq_along(fits))
```

Summed over the cells, they are the residuals of the whole region, whose
posterior means and standard deviations are:

``` r
whole_region <- function(r) {
    totals <- sapply(r, colSums)
    summary <- rbind(mean = colMeans(totals), sd = apply(totals, 2, sd))
    names <- paste(rep(colnames(totals), each = 2), rownames(summary), sep = "_")
    setNames(as.vector(summary), names)
}
round(sapply(residuals, whole_region), 2)
```

                   hpp vegetation  field vegetation_field
    raw_mean     -0.16       1.62 -33.44           -37.71
    raw_sd       26.13      25.42  26.88            27.68
    inverse_mean  0.03       0.42  -6.59            -4.20
    inverse_sd    0.81       1.45   3.26             7.40
    pearson_mean  0.06       0.86  -8.21            -7.56
    pearson_sd    4.59       4.41   3.74             3.85

The whole-region residuals of the homogeneous process and of the model
with the vegetation alone are close to zero: their intercept, or their
six effects, make the expected number of nests in the region match the
number observed. Those of the models with a field are negative, by about
35 to 40 nests for the raw residuals: as in `65_lgcp_covariates`, their
expected number of nests exceeds the 647 observed, because the field is
uncertain where there are few nests, and the posterior mean of an
exponential exceeds the exponential of the posterior mean. A residual of
the whole region says little about where a model fails; those of the
cells do. The posterior means of the cells’ Pearson residuals, and their
range under each model:

``` r
cell_means <- do.call(rbind, lapply(names(residuals), function(k) {
    st_sf(model = k, pearson = rowMeans(residuals[[k]]$pearson), geometry = st_geometry(cells))
}))
cell_means$model <- factor(cell_means$model, levels = names(residuals))
limit <- max(abs(cell_means$pearson))
round(t(sapply(split(cell_means$pearson, cell_means$model), range)), 2)
```

                       [,1]  [,2]
    hpp              -10.83 27.75
    vegetation        -7.18 15.34
    field             -1.38  0.12
    vegetation_field  -1.44  0.53

``` r
ggplot() +
    geom_sf(aes(fill = pearson), data = cell_means, colour = "white") +
    geom_sf(data = nests, size = 0.2, colour = "black") +
    facet_wrap(~ model) +
    scale_fill_viridis_c(name = "Pearson\nresidual", limits = c(-limit, limit)) +
    coord_sf(datum = st_crs(nests)) +
    labs(x = "easting (km)", y = "northing (km)") +
    theme_minimal()
```

<div id="fig-residuals">

![](70_point_process_checking_files/figure-commonmark/fig-residuals-1.png)

Figure 1: Posterior means of the Pearson residuals of the cells of the
grid under the four models, with the nests.

</div>

The homogeneous process and the model with the vegetation alone leave
large positive Pearson residuals in the cells of the two clusters of
nests, and negative ones around them
(<a href="#fig-residuals" class="quarto-xref">Figure 1</a>): they cannot
place the clusters. With a field, every cell’s residual is close to
zero: the field accounts for the clusters.

### Leave-group-out cross-validation

`bru_block_gcpo` gives a fit’s group conditional predictive ordinates
(GCPO) by block: for each block, the predictive density of its points,
and of the absence of points elsewhere in it, given the data outside it,
computed by R-INLA from the single fit (Liu et al. 2025).
`bru_gcpo_table` puts those of several fits side by side, one column per
model, and the sums of their logarithms over the blocks are the models’
scores, the higher the better:

``` r
gcpo <- bru_gcpo_table(fits)
log_gcpo <- log(as.matrix(gcpo[, names(fits)]))
colSums(log_gcpo)
```

                 hpp       vegetation            field vegetation_field 
            1598.882         1964.411         2399.707         2408.953 

The scores rank the models as the DIC did in `65_lgcp_covariates`. The
field matters most: it adds about 435 to the vegetation alone, and about
800 to the homogeneous process. The vegetation adds about 365 to the
homogeneous process, but only about 9 to the field. The differences of
the blocks’ scores between the model with the vegetation and the field
and that with the vegetation alone, and their range:

``` r
blocks$difference <- NA_real_
blocks$difference[gcpo$block] <- log_gcpo[, "vegetation_field"] - log_gcpo[, "vegetation"]
range(blocks$difference, na.rm = TRUE)
```

    [1] -4.503898 31.020865

``` r
ggplot() +
    geom_sf(aes(fill = difference), data = blocks, colour = NA) +
    geom_sf(data = nests, size = 0.2, colour = "white") +
    scale_fill_viridis_c(name = "difference") +
    coord_sf(datum = st_crs(nests)) +
    labs(x = "easting (km)", y = "northing (km)") +
    theme_minimal()
```

<div id="fig-gcpo">

![](70_point_process_checking_files/figure-commonmark/fig-gcpo-1.png)

Figure 2: Difference of the logarithms of the blocks’ GCPOs, the model
with the vegetation and the field minus that with the vegetation alone,
with the nests.

</div>

The field improves the predictions most in the blocks within the
clusters of nests, where the vegetation alone cannot predict as many
nests as there are, and worsens them a little in a few blocks
(<a href="#fig-gcpo" class="quarto-xref">Figure 2</a>).

### Information criteria

R-INLA’s DIC treats each nest and each integration point as an
observation, and `deltaIC` ranks the fits by it:

``` r
with(fits, deltaIC(hpp, vegetation, field, vegetation_field))
```

                 Model       DIC  Delta.DIC
    1 vegetation_field -4827.385    0.00000
    2            field -4798.347   29.03861
    3       vegetation -3945.125  882.25992
    4              hpp -3210.939 1616.44615

It agrees with the cross-validation: the vegetation and the field are
best, 29 below the field alone, which is far ahead of the vegetation
alone and of the homogeneous process. `deltaIC` can rank by R-INLA’s
WAIC too, but warns that it is not well defined for point processes,
whose likelihood is not a product over observations.

inlabru’s `lgcp_IC` computes criteria made for point processes, from
posterior samples of the intensity at the points and at the integration
points of a partition of the region:

- `Limit`: the limits of DIC and WAIC for the counts of ever finer
  partitions of the region;
- `Blockwise`: WAIC for the counts of the given partition, here the grid
  of the residuals;
- `INLA`: R-INLA’s DIC and WAIC, without and with (`adjusted`) the area
  of the region, which R-INLA’s likelihood leaves out.

It needs each nest’s cell, in the column `.block`, and the model’s log
intensity. Here it is applied to the three models whose intensity varies
over the region, with 1000 samples each; `delta_IC` stacks their
criteria and subtracts the smallest of each kind:

``` r
nests_cells <- nests
nests_cells$.block <- nest_cell
lgcp_criteria <- function(fit, ...) {
    lgcp_IC(fit, nests_cells, ..., domain = list(geometry = mesh), samplers = cells,
            n.samples = 1000)
}
set.seed(20261275)
criteria <- rbind(
    cbind(lgcp_criteria(fits$vegetation, vegetation), Model = "vegetation"),
    cbind(lgcp_criteria(fits$field, field + Intercept), Model = "field"),
    cbind(lgcp_criteria(fits$vegetation_field, vegetation + field), Model = "vegetation_field"))
as.data.frame(delta_IC(criteria)[, c("Criterion", "Method", "Model", "IC", "IC.std_err",
                                     "Delta_IC")])
```

           Criterion    Method            Model        IC IC.std_err   Delta_IC
    1            DIC      INLA vegetation_field -4827.385         NA   0.000000
    2            DIC      INLA            field -4798.347         NA  29.038606
    3            DIC      INLA       vegetation -3945.125         NA 882.259923
    4            DIC     Limit            field -4661.713 16.9583359   0.000000
    5            DIC     Limit vegetation_field -4638.290 19.2859633  23.422833
    6            DIC     Limit       vegetation -3982.323  2.9037001 679.389591
    7   DIC_adjusted      INLA vegetation_field -4867.133         NA   0.000000
    8   DIC_adjusted      INLA            field -4838.094         NA  29.038606
    9   DIC_adjusted      INLA       vegetation -3984.873         NA 882.259923
    10          WAIC Blockwise            field -4277.972  0.8730736   0.000000
    11          WAIC Blockwise vegetation_field -4276.861  0.8985830   1.111152
    12          WAIC Blockwise       vegetation -3884.688  4.4181573 393.284717
    13          WAIC      INLA vegetation_field -4681.303         NA   0.000000
    14          WAIC      INLA            field -4676.275         NA   5.027300
    15          WAIC      INLA       vegetation -3941.126         NA 740.177111
    16          WAIC     Limit vegetation_field -4897.406  2.2229697   0.000000
    17          WAIC     Limit            field -4868.525  2.1667713  28.881153
    18          WAIC     Limit       vegetation -3984.165  1.8054043 913.241739
    19 WAIC_adjusted      INLA vegetation_field -4721.050         NA   0.000000
    20 WAIC_adjusted      INLA            field -4716.023         NA   5.027300
    21 WAIC_adjusted      INLA       vegetation -3980.873         NA 740.177111

`lgcp_IC` calls R-INLA’s sampler with `seed = 0`, a new random seed at
each call, and has no `seed` argument to pass it another, so that
`set.seed` cannot fix its draws: its Monte Carlo estimates change from
render to render, by about their standard errors, `IC.std_err`.

The criteria made for point processes do not all agree on the two models
with a field. The limiting WAIC prefers the vegetation and the field, by
many times its Monte Carlo standard errors; the limiting DIC, whose
Monte Carlo standard errors are about 17, does not separate them
clearly; and the blockwise WAIC of the 21 cells prefers the field alone,
slightly, as counts by cell lose the detail that the vegetation adds
within the cells. All of them put the vegetation alone far behind.

### Scores of held-out counts

A score $S(F, y)$ compares a predictive distribution $F$ with the value
$y$ observed, and it is **proper** if the distribution that generated
the data has the best expected score (Gneiting and Raftery 2007). For a
count $y$ with predictive mean $\mu$ and variance $\sigma^2$, three
proper scores, all lower for better predictions (Lindgren 2025):

- the squared error, $(y - \mu)^2$;
- the Dawid–Sebastiani score, $(y - \mu)^2 / \sigma^2 + \log \sigma^2$;
- the log score, $-\log P(Y = y)$.

The predictive distribution of the number of nests in a block is a
mixture of Poisson distributions over the posterior of the expected
number $\Lambda_B = \int_B \lambda(s)\, ds$, with mean $E(\Lambda_B)$
and variance $E(\Lambda_B) + \operatorname{Var}(\Lambda_B)$. To score
predictions of data that a fit has not seen, `cv_partition` colours the
grid of the residuals as a chessboard (its default, `chess = TRUE`); the
models are refitted to the nests of the white cells, and predict the
counts of the black ones. (sf warns that the attributes of a cell are
repeated on each piece of it, as intended; the warning is not shown.)

``` r
chess <- cv_partition(boundary, nrows = 5, ncols = 5)
white <- chess$white
black <- chess$black
in_white <- lengths(st_intersects(nests, white)) > 0
black_cell <- sapply(st_intersects(nests, black), function(i) if (length(i)) i[1] else NA)
black_counts <- tabulate(black_cell, nbins = nrow(black))
c(white = nrow(white), black = nrow(black), nests_white = sum(in_white),
  nests_black = sum(black_counts))
```

          white       black nests_white nests_black 
             10          11         422         225 

``` r
nests_white <- nests[in_white, ]
nests_white$.block <- NULL
fits_white <- lapply(components, function(cmp) {
    lgcp(cmp, nests_white, samplers = white, domain = list(geometry = mesh))
})
```

`generate` samples the expected counts of the black cells, from 1000
samples of the intensity at their integration points:

``` r
ips_black <- fm_int(mesh, samplers = black)
A_black <- sparseMatrix(i = ips_black$.block, j = seq_len(nrow(ips_black)), x = ips_black$weight,
                        dims = c(nrow(black), nrow(ips_black)))
count_scores <- function(fit, predictor, seed) {
    set.seed(seed)
    eta <- generate(fit, ips_black, predictor, n.samples = 1000, seed = seed)
    if (nrow(eta) == 1) eta <- eta[rep(1, nrow(ips_black)), , drop = FALSE]
    Lambda <- as.matrix(A_black %*% exp(eta))
    mu <- rowMeans(Lambda)
    variance <- mu + apply(Lambda, 1, var)
    probability <- rowMeans(dpois(black_counts, Lambda))
    c(SE = mean((black_counts - mu)^2),
      DS = mean((black_counts - mu)^2 / variance + log(variance)),
      log = mean(-log(probability)))
}
round(t(mapply(count_scores, fits_white, predictors, 20261280L + seq_along(fits_white))), 2)
```

                          SE    DS   log
    hpp               982.42 18.36 15.30
    vegetation       1115.55 10.46  8.29
    field              83.73  1.98  1.71
    vegetation_field   48.84  1.97  1.71

The two models with a field predict the held-out counts far better than
the others, by every score. The squared error, which judges only the
predictive means, ranks the vegetation alone even below the homogeneous
process; the Dawid–Sebastiani and log scores, which also judge the
spread of the predictions, rank it third. Between the two models with a
field, the squared error favours the vegetation and the field, while the
Dawid–Sebastiani and log scores hardly separate them.

## Official and forked R-INLA

The fits above use R-INLA, fmesher and inlabru as installed, their
official builds. The Julia package fixes a number of their bugs, listed
with their fixes in [upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows forked builds that carry those
fixes. This section refits the models with the forked builds, in a
separate R process, and names the fix behind each difference. The helper
`rinla_builds.R` finds the forked builds through the environment
variable `INLA_FORK_LIB` (see the vignettes’ README), and writes the
summaries of both builds’ fits for the Julia vignette’s comparison.

``` r
source("../../rinla_builds.R")
write_rinla_results(fits, "official")
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

A terra raster holds a pointer to data outside R, so it is packed with
`wrap` for the separate process and unpacked there with `unwrap`:

``` r
forked <- with_rinla_fork(function(nests, blocks, mesh, vegetation_packed) {
    library(inlabru)
    vegetation_map <- terra::unwrap(vegetation_packed)
    matern <- inla.spde2.pcmatern(mesh, prior.sigma = c(1, 0.01), prior.range = c(0.1, 0.01))
    components <- list(
        hpp = geometry ~ Intercept(1),
        vegetation = geometry ~ vegetation(vegetation_map, model = "factor_full") - 1,
        field = geometry ~ field(geometry, model = matern) + Intercept(1),
        vegetation_field = geometry ~ vegetation(vegetation_map, model = "factor_full") +
            field(geometry, model = matern) - 1)
    fits <- lapply(components, function(cmp) {
        lgcp(cmp, nests, samplers = blocks, domain = list(geometry = mesh),
             control.gcpo = list(enable = TRUE, type.cv = "joint"),
             options = list(control.compute = list(dic = TRUE, waic = TRUE)))
    })
    list(fits = fits, gcpo = bru_gcpo_table(fits), build = rinla_build())
}, nests = nests, blocks = blocks, mesh = mesh, vegetation_packed = wrap(vegetation_map))
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-8a9f5a1"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood,
the DIC, the sum of the logarithms of the GCPOs, and the largest
differences in the posterior means and standard deviations of the
effects and of the hyperparameters, in units of the forked builds’
posterior standard deviations:

``` r
largest <- function(a, b) {
    if (NROW(b) == 0) return(NA)
    max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
}
effects <- function(fit) {
    parts <- c(list(fit$summary.fixed), fit$summary.random[names(fit$summary.random) != "field"])
    do.call(rbind, lapply(parts[sapply(parts, NROW) > 0], function(r) r[, c("mean", "sd")]))
}
differences <- sapply(names(fits), function(k) {
    a <- fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "DIC" = a$dic$dic - b$dic$dic,
      "log GCPO" = sum(log(gcpo[[k]])) - sum(log(forked$gcpo[[k]])),
      "effects (sd)" = largest(effects(a), effects(b)),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(t(ifelse(is.na(differences), "", ifelse(differences == 0, "0",
                                                       sprintf("%.1e", differences)))),
             align = "r")
```

|  | log marginal likelihood | DIC | log GCPO | effects (sd) | hyperparameters (sd) |
|:---|---:|---:|---:|---:|---:|
| hpp | -2.1e-08 | -8.2e-08 | 3.3e-07 | 2.1e-08 |  |
| vegetation | 1.4e-08 | 6.7e-08 | 2.0e-07 | 5.3e-08 |  |
| field | 4.4e-08 | -2.2e-07 | -2.0e-08 | 3.6e-08 | 3.1e-07 |
| vegetation_field | 2.9e-07 | -1.4e-05 | 1.3e-05 | 3.0e-06 | 2.8e-06 |

The builds agree to within $3 \times 10^{-6}$ posterior standard
deviations, and their sums of the logarithms of the GCPOs to within
$2 \times 10^{-5}$. Refits with the official program plus one fix show
that these differences come from a portability bug of R-INLA’s official
macOS build, which with the default `cmin = -Inf` takes the adaptive
step of the likelihood’s finite differences that other builds take only
for `cmin = Inf` ([R-INLA bug
054](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent)).
The fixes of inlabru and fmesher change nothing here.

## Summary

In this vignette we:

1.  Wrote the gorilla nests, the survey region, the mesh and the map of
    the vegetation to files.
2.  Partitioned the region into blocks with `cv_partition`, and fitted
    four log-Gaussian Cox processes with the leave-group-out
    cross-validation of each block.
3.  Computed the posterior distributions of the raw, inverse and Pearson
    residuals of the whole region and of the cells of a grid, and mapped
    them.
4.  Compared the models by the sums of the logarithms of their GCPOs,
    and mapped where the field improves the predictions.
5.  Compared them by R-INLA’s DIC and WAIC, and by the criteria for
    point processes of `lgcp_IC`.
6.  Refitted them to half of a chessboard of cells, and scored their
    predictions of the counts of the other half.
7.  Refitted the models with the forked builds of R-INLA, fmesher and
    inlabru, and named the fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-adin2024automatic" class="csl-entry">

Adin, Aritz, Elias Teixeira Krainski, Amanda Lenzi, Zhedong Liu, Joaquín
Martínez-Minaya, and Håvard Rue. 2024. “Automatic Cross-Validation in
Structured Models: Is It Time to Leave Out Leave-One-Out?” *Spatial
Statistics* 62: 100843. <https://doi.org/10.1016/j.spasta.2024.100843>.

</div>

<div id="ref-bachl2019inlabru" class="csl-entry">

Bachl, Fabian E., Finn Lindgren, David L. Borchers, and Janine B.
Illian. 2019. “<span class="nocase">inlabru</span>: An R Package for
Bayesian Spatial Modelling from Ecological Survey Data.” *Methods in
Ecology and Evolution* 10 (6): 760–66.
<https://doi.org/10.1111/2041-210X.13168>.

</div>

<div id="ref-baddeley2025spatstat" class="csl-entry">

Baddeley, Adrian, Rolf Turner, and Ege Rubak. 2025. *Spatstat.data:
Datasets for ’Spatstat’ Family*.
<https://CRAN.R-project.org/package=spatstat.data>.

</div>

<div id="ref-baddeley2005residual" class="csl-entry">

Baddeley, A., R. Turner, J. Møller, and M. Hazelton. 2005. “Residual
Analysis for Spatial Point Processes (with Discussion).” *Journal of the
Royal Statistical Society Series B: Statistical Methodology* 67 (5):
617–66. <https://doi.org/10.1111/j.1467-9868.2005.00519.x>.

</div>

<div id="ref-borchers2026lgcpsmodel" class="csl-entry">

Borchers, David, Finn Lindgren, and Hans Montcho. 2026. *LGCPs – Model
Comparison Using Cross Validation*. Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/2d_lgcp_covars_gcpo.html>.

</div>

<div id="ref-fuglstad2019constructing" class="csl-entry">

Fuglstad, Geir-Arne, Daniel Simpson, Finn Lindgren, and Håvard Rue.
2019. “Constructing Priors That Penalize the Complexity of Gaussian
Random Fields.” *Journal of the American Statistical Association* 114
(525): 445–52. <https://doi.org/10.1080/01621459.2017.1415907>.

</div>

<div id="ref-funwigabga2012understanding" class="csl-entry">

Funwi-Gabga, N., and J. Mateu. 2012. “Understanding the Nesting Spatial
Behaviour of Gorillas in the Kagwene Sanctuary, Cameroon.” *Stochastic
Environmental Research and Risk Assessment* 26 (6): 793–811.
<https://doi.org/10.1007/s00477-011-0541-1>.

</div>

<div id="ref-gneiting2007strictly" class="csl-entry">

Gneiting, Tilmann, and Adrian E Raftery. 2007. “Strictly Proper Scoring
Rules, Prediction, and Estimation.” *Journal of the American Statistical
Association* 102 (477): 359–78.
<https://doi.org/10.1198/016214506000001437>.

</div>

<div id="ref-hijmans2026terra" class="csl-entry">

Hijmans, Robert J., Andrew Brown, and Márcia Barbosa. 2026. *Terra:
Spatial Data Analysis*. <https://doi.org/10.32614/CRAN.package.terra>.

</div>

<div id="ref-lindgren2025prediction" class="csl-entry">

Lindgren, Finn. 2025. *Prediction Scores*. Inlabru vignette.
<https://inlabru-org.github.io/inlabru/articles/prediction_scores.html>.

</div>

<div id="ref-lindgren2026fmesher" class="csl-entry">

Lindgren, Finn. 2026. *Fmesher: Triangle Meshes and Related Geometry
Tools*. <https://CRAN.R-project.org/package=fmesher>.

</div>

<div id="ref-lindgren2026inlabru" class="csl-entry">

Lindgren, Finn, and Fabian E. Bachl. 2026. *Inlabru: Bayesian Latent
Gaussian Modelling Using INLA and Extensions*.
<https://CRAN.R-project.org/package=inlabru>.

</div>

<div id="ref-liu2025leave" class="csl-entry">

Liu, Zhedong, Janet van Niekerk, and Håvard Rue. 2025. “Leave-Group-Out
Cross-Validation for Latent Gaussian Models.” *SORT – Statistics and
Operations Research Transactions* 49 (1): 121–46.
<https://doi.org/10.57645/20.8080.02.25>.

</div>

<div id="ref-pebesma2018simple" class="csl-entry">

Pebesma, Edzer. 2018. “Simple Features for R: Standardized Support for
Spatial Vector Data.” *The R Journal* 10 (1): 439–46.
<https://doi.org/10.32614/RJ-2018-009>.

</div>

<div id="ref-peddinenikalva2026residual" class="csl-entry">

Peddinenikalva, Niharika Reddy, and Finn Lindgren. 2026. *Residual
Analysis of Spatial Point Process Models Using Bayesian Methods*.
Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/2d_lgcp_residuals.html>.

</div>

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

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

<div id="ref-rue2017bayesian" class="csl-entry">

Rue, Håvard, Andrea Riebler, Sigrunn H. Sørbye, Janine B. Illian, Daniel
P. Simpson, and Finn K. Lindgren. 2017. “Bayesian Computing with INLA: A
Review.” *Annual Review of Statistics and Its Application* 4 (1):
395–421. <https://doi.org/10.1146/annurev-statistics-060116-054045>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
