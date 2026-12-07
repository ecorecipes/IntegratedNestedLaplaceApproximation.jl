# Building and checking meshes with fmesher
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Building a mesh](#building-a-mesh)
- [Non-convex hulls](#non-convex-hulls)
- [Meshes for a region](#meshes-for-a-region)
- [Holes and physical boundaries](#holes-and-physical-boundaries)
- [A mesh in a projected coordinate
  system](#a-mesh-in-a-projected-coordinate-system)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
- [Assessing a mesh](#assessing-a-mesh)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

The SPDE approach represents a Gaussian field with a Matérn covariance
by its values at the nodes of a triangulation of the region, the
**mesh**, and by functions that are linear on each triangle in between
(Lindgren et al. 2011). The mesh is part of the model. Its triangles
must be small enough to represent the field at the scale of its range,
and it must reach well beyond the data, since the SPDE inflates the
field’s variance near the mesh’s boundary. Building a good mesh
therefore comes first in an SPDE analysis (Krainski et al. 2019, sec.
2.6).

fmesher’s `fm_mesh_2d_inla` (Lindgren 2026) builds a constrained refined
Delaunay triangulation with two layers: an inner domain around the data,
with small triangles, and an outer extension with larger ones. Its main
arguments are:

| Argument | Meaning |
|:---|:---|
| `max.edge` | the largest edge length, in the inner domain and in the extension |
| `cutoff` | the distance below which points are merged into one vertex |
| `offset` | the widths of the inner domain around the points and of the extension; negative values are fractions of the points’ extent |
| `boundary` | the boundaries of the inner domain and of the extension: segments or polygons |
| `loc.domain` | points whose convex hull, widened by the first offset, is the inner domain |

Bakka (2017) suggests edges of at most a fifth of the range in the inner
domain, an extension at least as wide as the range, and a cutoff of
about a fifth of the largest edge. Since the range is only known after
the fit, a mesh is built for a guess and checked afterwards.

The vignette follows the sections on triangulations and mesh assessment
of Krainski et al. (2019, secs. 2.6–2.7), fmesher’s “Basic fmesher use”
(Lindgren 2024) and Bakka (2017). Righetto et al. (2020) and Dambly et
al. (2023) show how the choice of mesh can change the posterior. The
data are R-INLA’s simulated `SPDEtoy` data and the rain gauges of
Paraná, Brazil, from Brazil’s National Water Agency (Krainski et al.
2019). The meshes are built with fmesher and the models fitted with
integrated nested Laplace approximations (INLA, Rue et al. 2009) in
R-INLA (Rue et al. 2026), in R (R Core Team 2026), with figures drawn by
ggplot2 (Wickham 2016) and sf (Pebesma 2018). The [Julia
vignette](../53_meshes.qmd) builds the same meshes and fits the same
models with IntegratedNestedLaplaceApproximation.jl (Frost 2026).

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(fmesher)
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

`SPDEtoy` has 200 observations `y` at random locations `(s1, s2)` in the
unit square, simulated from a Gaussian model with a Matérn field of
range about 0.4 (Krainski et al. 2019, sec. 2.1.4):

``` r
spdetoy <- read.csv("../spdetoy.csv")
coords <- as.matrix(spdetoy[, c("s1", "s2")])
dim(coords)
```

    [1] 200   2

The Paraná data are the longitude, latitude and altitude of 616 rain
gauges in and around the state of Paraná, and the state’s border, in
degrees:

``` r
stations <- read.csv("../parana_stations.csv")
border <- as.matrix(read.csv("../parana_border.csv"))
gauges <- as.matrix(stations[, c("longitude", "latitude")])
c(gauges = nrow(gauges), border_points = nrow(border))
```

           gauges border_points 
              616          2055 

A mesh is drawn by its edges. These helpers plot meshes side by side,
with points or lines over them:

``` r
mesh_edges <- function(mesh, name = "") {
    tv <- mesh$graph$tv
    e <- unique(t(apply(rbind(tv[, 1:2], tv[, 2:3], tv[, c(3, 1)]), 1, sort)))
    data.frame(mesh = name, x = mesh$loc[e[, 1], 1], y = mesh$loc[e[, 1], 2],
               xend = mesh$loc[e[, 2], 1], yend = mesh$loc[e[, 2], 2])
}
mesh_panels <- function(meshes, ncol, points = NULL, lines = NULL, xlab = NULL, ylab = NULL, size = 0.5) {
    edges <- do.call(rbind, Map(mesh_edges, meshes, names(meshes)))
    edges$mesh <- factor(edges$mesh, levels = names(meshes))
    p <- ggplot() +
        geom_segment(aes(x, y, xend = xend, yend = yend), data = edges, linewidth = 0.2, colour = "grey40")
    if (!is.null(lines)) {
        lines$mesh <- factor(lines$mesh, levels = names(meshes))
        p <- p + geom_path(aes(x, y, group = mesh), data = lines, colour = "blue", linewidth = 0.4)
    }
    if (!is.null(points)) {
        points$mesh <- factor(points$mesh, levels = names(meshes))
        p <- p + geom_point(aes(x, y), data = points, colour = "red", size = size)
    }
    p + facet_wrap(~mesh, ncol = ncol) + coord_equal() + labs(x = xlab, y = ylab) + theme_minimal()
}
on_panels <- function(xy, panels) {
    do.call(rbind, lapply(panels, function(m) data.frame(mesh = m, x = xy[, 1], y = xy[, 2])))
}
```

## Building a mesh

To see what the arguments do, Krainski et al. (2019, sec. 2.6.1) builds
meshes around the first five locations of the toy data, and around a
pentagon that covers the unit square, its **domain**:

``` r
p5 <- coords[1:5, ]
domain <- cbind(c(0, 1, 1, 0.7, 0), c(0, 0, 0.7, 1, 1))
meshes <- list("max.edge 0.5" = fm_mesh_2d_inla(p5, max.edge = c(0.5, 0.5)),
               "and cutoff 0.1" = fm_mesh_2d_inla(p5, max.edge = c(0.5, 0.5), cutoff = 0.1),
               "max.edge (0.1, 0.5), cutoff 0.1" = fm_mesh_2d_inla(p5, max.edge = c(0.1, 0.5), cutoff = 0.1),
               "offset (0, -0.65)" = fm_mesh_2d_inla(p5, max.edge = c(0.1, 0.5), offset = c(0, -0.65)),
               "domain" = fm_mesh_2d_inla(loc.domain = domain, max.edge = c(0.3, 0.5), offset = c(0.03, 0.5)),
               "domain and cutoff 0.1" = fm_mesh_2d_inla(loc.domain = domain, max.edge = c(0.3, 0.5),
                                                         offset = c(0.03, 0.5), cutoff = 0.1))
data.frame(mesh = names(meshes), nodes = sapply(meshes, function(m) m$n), row.names = NULL)
```

                                 mesh nodes
    1                    max.edge 0.5    61
    2                  and cutoff 0.1    36
    3 max.edge (0.1, 0.5), cutoff 0.1    81
    4               offset (0, -0.65)   203
    5                          domain   116
    6           domain and cutoff 0.1    88

``` r
mesh_panels(meshes, ncol = 3, points = on_panels(p5, names(meshes)[1:4]),
            lines = on_panels(domain[c(1:5, 1), ], names(meshes)[5:6]))
```

<div id="fig-arguments">

![](53_meshes_files/figure-commonmark/fig-arguments-1.png)

Figure 1: Meshes around five points (red) or a domain (blue), with
different arguments.

</div>

Without a cutoff, every point, and every vertex of the boundaries that
`fm_mesh_2d_inla` draws around the points, is a node, however close to
another, which leaves small and thin triangles (61 nodes); a cutoff of
0.1 merges those closer than that (36 nodes). A smaller `max.edge`
inside refines the inner domain only (81 nodes). By default the inner
domain reaches 5% of the points’ extent beyond them, and the extension a
further 15%; with `offset = c(0, -0.65)` the inner domain is the points’
convex hull, and the extension reaches 65% of their extent beyond it
(203 nodes). Around the domain (116 nodes), the corners of the widened
pentagon leave a few small triangles, which a cutoff removes (88 nodes).

## Non-convex hulls

A convex inner domain wastes nodes where the data are not. A
**non-convex hull**, `fm_nonconvex_hull`, follows the points at a
distance `convex`, with concave corners of radius at least `concave`;
negative values are fractions of the points’ extent, and the default is
$-0.15$ for both. The hull is the boundary of the inner domain (Krainski
et al. 2019, sec. 2.6.2):

``` r
hulls <- list("default" = fm_nonconvex_hull(p5),
              "convex 0.5" = fm_nonconvex_hull(p5, convex = 0.5, concave = -0.15),
              "concave 0.5" = fm_nonconvex_hull(p5, concave = 0.5),
              "concave 0.5, resolution 20" = fm_nonconvex_hull(p5, concave = 0.5, resolution = 20))
hull_meshes <- lapply(hulls, function(h) fm_mesh_2d_inla(boundary = h, cutoff = 0.05, max.edge = c(0.1, 0.2)))
data.frame(hull = names(hull_meshes), nodes = sapply(hull_meshes, function(m) m$n), row.names = NULL)
```

                            hull nodes
    1                    default   239
    2                 convex 0.5   766
    3                concave 0.5   295
    4 concave 0.5, resolution 20   291

``` r
mesh_panels(hull_meshes, ncol = 2, points = on_panels(p5, names(hull_meshes)))
```

<div id="fig-hulls">

![](53_meshes_files/figure-commonmark/fig-hulls-1.png)

Figure 2: Meshes with non-convex hulls around the five points (red) as
their inner boundaries.

</div>

The default hull keeps the inner domain close to the points, at 15% of
their extent. A larger `convex` widens it, here to 0.5 around each
point, which more than triples the mesh (766 nodes against 239); a
larger `concave` rounds its concave corners (295 nodes); and since the
hull is a contour of the distance from the points on a lattice of
`resolution` points each way, a coarser lattice gives a coarser hull
(291 nodes).

## Meshes for a region

The rain gauges of Paraná cover an irregular region. Following Krainski
et al. (2019, sec. 2.6.4), a non-convex hull of the gauges, at a
distance of 3% of their extent, is the inner boundary of two meshes, a
coarse one and a finer one with a wider extension:

``` r
parana_hull <- fm_nonconvex_hull(gauges, convex = -0.03, concave = -0.05, resolution = 100)
parana_coarse <- fm_mesh_2d_inla(boundary = parana_hull, max.edge = c(0.7, 0.7), cutoff = 0.35,
                                 offset = c(-0.05, -0.05))
parana_fine <- fm_mesh_2d_inla(boundary = parana_hull, max.edge = c(0.45, 1), cutoff = 0.2)
c(coarse = parana_coarse$n, fine = parana_fine$n)
```

    coarse   fine 
       187    381 

The state’s border can be the boundary instead, as a coastline would be
(Bakka 2017). A cutoff merges the border’s points that are closer than
it, and so simplifies the border:

``` r
parana_border <- fm_mesh_2d_inla(boundary = st_sfc(st_polygon(list(border))), max.edge = c(0.25, 1),
                                 cutoff = 0.1)
parana_border$n
```

    [1] 987

``` r
parana_meshes <- list(coarse = parana_coarse, finer = parana_fine, border = parana_border)
mesh_panels(parana_meshes, ncol = 3, points = on_panels(gauges, names(parana_meshes)),
            lines = on_panels(border, names(parana_meshes)), xlab = "longitude", ylab = "latitude", size = 0.2)
```

<div id="fig-parana">

![](53_meshes_files/figure-commonmark/fig-parana-1.png)

Figure 3: Meshes for Paraná: a coarse and a finer one around a
non-convex hull of the rain gauges, and one with the state’s border as
its inner boundary.

</div>

The coarse mesh has 187 nodes and a narrow extension, of 5% of the
gauges’ extent; the finer one has 381 nodes and the default extension of
15%. The mesh with the border as its inner boundary has 987 nodes, many
of them along the border, whose detail it keeps down to the cutoff of
0.1°. Following a boundary is worth its nodes where the boundary is
physical, like a coastline, or where predictions are wanted right up to
it; otherwise a hull of the data serves with fewer.

## Holes and physical boundaries

A field may live in a region with holes: fish in a lake with islands, or
animals in a forest crossed by rivers. A mesh of the region alone, holes
left out, keeps the field from borrowing strength across them, since the
SPDE only connects nodes along the mesh (Krainski et al. 2019, sec.
2.6.6). Here the region is a lake with an island and a bay of land,
after Krainski et al. (2019); an sf polygon with a hole is its boundary,
and a mesh with a single layer, without an extension, fills it:

``` r
outer <- rbind(c(0, 5), c(15, 0), c(15, 10), c(20, 10), c(20, 0), c(30, 0), c(30, 20), c(0, 20))
island <- rbind(c(5, 7), c(7, 7), c(7, 15), c(5, 15))
closed <- function(ring) rbind(ring, ring[1, ])
lake <- fm_mesh_2d_inla(boundary = st_sfc(st_polygon(list(closed(outer), closed(island)))), max.edge = 2)
lake$n
```

    [1] 351

The prior correlation of a Matérn field on this mesh, with range 10,
between its value at the node nearest the point $(3, 11)$, west of the
island, and its values elsewhere shows the effect: `fm_matern_precision`
gives the precision matrix of the field’s values at the nodes, and
`fm_evaluate` interpolates the correlations on a grid:

``` r
Q <- fm_matern_precision(lake, alpha = 2, rho = 10, sigma = 1)
S <- solve(as.matrix(Q))
k <- which.min(colSums((t(lake$loc[, 1:2]) - c(3, 11))^2))
correlation <- S[, k] / sqrt(diag(S) * S[k, k])
grid <- fm_evaluator(lake, lattice = fm_evaluator_lattice(lake, xlim = c(0, 30), ylim = c(0, 20),
                                                          dims = c(151, 101)))
correlation_map <- fm_evaluate(grid, field = correlation)
dim(correlation_map)
```

    [1] 151 101

At two points about 4.7 from it, one north of it in open water and one
east of it behind the island, the correlations are:

``` r
c(open_water = sum(fm_basis(lake, loc = cbind(3.3, 16.2)) * correlation),
  behind_island = sum(fm_basis(lake, loc = cbind(8, 11)) * correlation))
```

       open_water behind_island 
        0.5396451     0.1004159 

``` r
ggplot() +
    geom_raster(aes(x, y, fill = correlation),
                data = data.frame(expand.grid(x = grid$x, y = grid$y), correlation = as.vector(correlation_map))) +
    geom_segment(aes(x, y, xend = xend, yend = yend), data = mesh_edges(lake), colour = "white",
                 linewidth = 0.1, alpha = 0.5) +
    geom_point(aes(x, y), data = data.frame(x = lake$loc[k, 1], y = lake$loc[k, 2]), colour = "white", size = 2) +
    scale_fill_viridis_c(na.value = "transparent") +
    coord_equal() +
    labs(x = NULL, y = NULL) +
    theme_minimal()
```

<div id="fig-lake">

![](53_meshes_files/figure-commonmark/fig-lake-1.png)

Figure 4: Prior correlation of a Matérn field of range 10 with its value
at the node nearest the point (3, 11) (white), in a lake with an island
and a bay of land, and the mesh.

</div>

Behind the island the correlation is 0.10, against 0.54 in open water at
the same distance: the field connects the two points only around the
island, by a path of about 10, the range, at which a Matérn correlation
has fallen to about 0.1 (Lindgren et al. 2011). A hole’s edges, like the
mesh’s outer boundary, inflate the field’s variance along them; the
barrier model of Bakka et al. (2019) avoids this by keeping the land in
the mesh, with a short range there.

## A mesh in a projected coordinate system

Longitude and latitude are not distances: at Paraná’s latitude, about
25° south, a degree of longitude is 101 km and a degree of latitude 111
km, so that a mesh in degrees has triangles that are narrower east to
west than they look, and an isotropic field in degrees is not isotropic
on the ground. A **projected** coordinate reference system (CRS), here
UTM zone 22 south in kilometres, puts the gauges in distances on the
ground. `fm_transform` transforms the coordinates, and the mesh, which
carries its CRS, then takes `max.edge` and `cutoff` in kilometres:

``` r
lonlat <- fm_crs("+proj=longlat +datum=WGS84")
utm <- fm_crs("+proj=utm +zone=22 +south +datum=WGS84 +units=km")
gauges_km <- fm_transform(gauges, crs = utm, crs0 = lonlat)
border_km <- fm_transform(border, crs = utm, crs0 = lonlat)
hull_km <- fm_nonconvex_hull(gauges_km, convex = -0.03, concave = -0.05, resolution = 100)
parana_km <- fm_mesh_2d_inla(boundary = hull_km, max.edge = c(50, 100), cutoff = 20, crs = utm)
c(nodes = parana_km$n, extent_km = round(apply(gauges_km, 2, function(v) diff(range(v)))))
```

         nodes extent_km1 extent_km2 
           356        631        488 

``` r
mesh_panels(list(UTM = parana_km), ncol = 1, points = on_panels(gauges_km, "UTM"),
            lines = on_panels(border_km, "UTM"), xlab = "easting (km)", ylab = "northing (km)", size = 0.3)
```

<div id="fig-utm">

![](53_meshes_files/figure-commonmark/fig-utm-1.png)

Figure 5: A mesh for Paraná in UTM coordinates (km), with the state’s
border and the rain gauges.

</div>

The gauges span 631 km from west to east and 488 km from south to north.
With edges of at most 50 km inside and 100 km in the extension, and a
cutoff of 20 km, the mesh has 356 nodes, its triangles have the same
shape on the ground as on the map, and a model’s range, and its prior,
are in kilometres.

## The model

How much does the mesh matter for the posterior? Krainski et al. (2019,
secs. 2.5.4, 2.6.3) fits the toy data’s model on six meshes: two with
the data locations as nodes, one of them coarse, a third with a cutoff,
and three around the domain of about the same sizes. The model is

$$y_i = \beta_0 + u(s_i) + \epsilon_i, \qquad \epsilon_i \sim N(0, \sigma_e^2),$$

with $u$ a Matérn field with PC priors (Fuglstad et al. 2019),
$P(\rho < 0.3) = 0.5$ on its range and $P(\sigma > 10) = 0.01$ on its
standard deviation, as in the [SPDE
vignette](../../52_spde_intro/R/52_spde_intro.qmd):

``` r
toy_meshes <- list(mesh1 = fm_mesh_2d_inla(coords, max.edge = c(0.035, 0.1)),
                   mesh2 = fm_mesh_2d_inla(coords, max.edge = c(0.15, 0.2)),
                   mesh3 = fm_mesh_2d_inla(coords, max.edge = c(0.15, 0.2), cutoff = 0.02),
                   mesh4 = fm_mesh_2d_inla(loc.domain = domain, max.edge = c(0.0355, 0.1)),
                   mesh5 = fm_mesh_2d_inla(loc.domain = domain, max.edge = c(0.092, 0.2)),
                   mesh6 = fm_mesh_2d_inla(loc.domain = domain, max.edge = c(0.11, 0.2)))
data.frame(mesh = names(toy_meshes), nodes = sapply(toy_meshes, function(m) m$n), row.names = NULL)
```

       mesh nodes
    1 mesh1  2917
    2 mesh2   489
    3 mesh3   371
    4 mesh4  2884
    5 mesh5   487
    6 mesh6   361

``` r
mesh_panels(toy_meshes, ncol = 3, points = on_panels(coords, names(toy_meshes)), size = 0.3)
```

<div id="fig-toy-meshes">

![](53_meshes_files/figure-commonmark/fig-toy-meshes-1.png)

Figure 6: The six meshes for the toy data, with the data locations
(red).

</div>

## Fitting the model

Each mesh has its own SPDE model and projector matrix, so the model is
fitted once for each, through a stack:

``` r
fit_toy <- function(mesh) {
    spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.3, 0.5), prior.sigma = c(10, 0.01))
    stack <- inla.stack(data = list(y = spdetoy$y), A = list(fm_basis(mesh, loc = coords), 1),
                        effects = list(list(i = 1:mesh$n), list(beta0 = rep(1, nrow(spdetoy)))), tag = "est")
    inla(y ~ 0 + beta0 + f(i, model = spde), data = inla.stack.data(stack, spde = spde),
         control.predictor = list(A = inla.stack.A(stack)))
}
fits <- lapply(toy_meshes, fit_toy)
summary(fits$mesh5)
```

    Time used:
        Pre = 0.828, Running = 0.867, Post = 0.0369, Total = 1.73 
    Fixed effects:
           mean    sd 0.025quant 0.5quant 0.975quant  mode kld
    beta0 9.529 0.717      8.027    9.543     10.951 9.541   0

    Random effects:
      Name    Model
        i SPDE2 model

    Model hyperparameters:
                                            mean    sd 0.025quant 0.5quant
    Precision for the Gaussian observations 2.81 0.454      2.011    2.774
    Range for i                             0.38 0.093      0.239    0.366
    Stdev for i                             1.97 0.299      1.468    1.938
                                            0.975quant  mode
    Precision for the Gaussian observations      3.794 2.714
    Range for i                                  0.601 0.337
    Stdev for i                                  2.642 1.865

    Marginal log-Likelihood:  -303.03 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

The posterior means of the intercept, of the noise standard deviation,
and of the field’s range and standard deviation, and the log marginal
likelihood, on each mesh:

``` r
hyper <- function(fit, name) fit$summary.hyperpar[name, "mean"]
noise_sd <- function(fit) {
    inla.emarginal(function(t) 1 / sqrt(t), fit$marginals.hyperpar[["Precision for the Gaussian observations"]])
}
data.frame(mesh = names(fits), nodes = sapply(toy_meshes, function(m) m$n),
           beta0 = sapply(fits, function(f) f$summary.fixed[1, "mean"]), sigma_e = sapply(fits, noise_sd),
           range = sapply(fits, hyper, "Range for i"), sigma = sapply(fits, hyper, "Stdev for i"),
           mlik = sapply(fits, function(f) f$mlik[1, 1]), row.names = NULL)
```

       mesh nodes    beta0   sigma_e     range    sigma      mlik
    1 mesh1  2917 9.517676 0.4863696 0.3575981 1.890552 -300.1180
    2 mesh2   489 9.537656 0.5296928 0.3918901 1.850087 -304.3861
    3 mesh3   371 9.537686 0.5313276 0.3949467 1.830196 -302.1823
    4 mesh4  2884 9.530200 0.5367811 0.3533923 1.917711 -301.3550
    5 mesh5   487 9.529360 0.6026977 0.3799427 1.967322 -304.3222
    6 mesh6   361 9.518125 0.6528082 0.4082800 2.001285 -307.2021

``` r
r <- seq(0.1, 1, length.out = 300)
densities <- do.call(rbind, lapply(names(fits), function(name) {
    data.frame(mesh = name, range = r, density = inla.dmarginal(r, fits[[name]]$marginals.hyperpar[["Range for i"]]),
               around = ifelse(name %in% c("mesh4", "mesh5", "mesh6"), "domain", "points"))
}))
ggplot(densities, aes(range, density, colour = mesh, linetype = around)) +
    geom_line() +
    labs(linetype = "mesh around") +
    theme_minimal()
```

<div id="fig-range">

![](53_meshes_files/figure-commonmark/fig-range-1.svg)

Figure 7: Posterior densities of the range of the field on the six
meshes.

</div>

The intercept hardly depends on the mesh (9.52 to 9.54), and the field’s
range (0.35 to 0.41) and standard deviation (1.83 to 2.00) little; the
data were simulated with $\beta_0 = 10$, a range of about 0.40,
$\sigma =
\sqrt{5} \approx 2.24$ and $\sigma_e = \sqrt{0.3} \approx 0.55$
(Krainski et al. 2019, sec. 2.3). The noise standard deviation depends
on the mesh most: the finer the mesh, the more of the data’s small-scale
variation the field takes up, from 0.65 on mesh6, the coarsest, to 0.49
on mesh1, the finest. At the same size, the meshes with the data
locations as nodes leave less to the noise than those around the domain
(0.53 on mesh2 against 0.60 on mesh5, with about 490 nodes each), since
they represent the field exactly at the data. The log marginal
likelihood is highest on the finest meshes, mesh1 and mesh4. Bakka
(2017)’s edges of at most a fifth of the range are about 0.08 here:
mesh5’s largest inner edge, 0.092, nearly meets this, and mesh6’s, 0.11,
does not, and mesh6 departs most from the finest meshes.

## Assessing a mesh

A mesh can be checked before any fit, for a range guessed from the
problem, and after one, for the posterior range. `fm_assess` computes,
on a lattice over the mesh, the standard deviation of a Matérn field of
that range and unit variance, as the mesh represents it (Krainski et al.
2019, sec. 2.7). Away from the boundary it should be close to 1. The
column `sd.dev` is one plus its deviation from a local average of the
standard deviations around the nodes nearby: it departs from 1 where the
triangles are too large for the range. Here are the coarsest and the
finest meshes around the domain, for a range of 0.4:

``` r
assessments <- list(mesh6 = fm_assess(toy_meshes$mesh6, spatial.range = 0.4, alpha = 2),
                    mesh4 = fm_assess(toy_meshes$mesh4, spatial.range = 0.4, alpha = 2))
inside_range <- function(a, column) {
    xy <- st_coordinates(a)
    v <- a[[column]][xy[, 1] > 0 & xy[, 1] < 1 & xy[, 2] > 0 & xy[, 2] < 1]
    paste(signif(range(v[is.finite(v)]), 4), collapse = " to ")
}
data.frame(mesh = names(assessments), sd_dev_inside = sapply(assessments, inside_range, "sd.dev"),
           sd_inside = sapply(assessments, inside_range, "sd"), row.names = NULL)
```

       mesh   sd_dev_inside       sd_inside
    1 mesh6 0.8931 to 1.094 0.9296 to 1.115
    2 mesh4  0.956 to 1.035 0.9868 to 1.211

``` r
lattice <- do.call(rbind, lapply(names(assessments), function(name) {
    a <- assessments[[name]]
    data.frame(mesh = name, st_coordinates(a), sd.dev = a$sd.dev)
}))
lattice$mesh <- factor(lattice$mesh, levels = names(assessments))
ggplot(lattice, aes(X, Y, fill = sd.dev)) +
    geom_raster() +
    scale_fill_viridis_c(limits = c(0.9, 1.1), oob = scales::squish, na.value = "transparent") +
    facet_wrap(~mesh) +
    coord_equal() +
    labs(x = NULL, y = NULL) +
    theme_minimal()
```

<div id="fig-assess">

![](53_meshes_files/figure-commonmark/fig-assess-1.png)

Figure 8: The standard deviation of a Matérn field of range 0.4 on two
meshes, relative to its local average (sd.dev).

</div>

Inside the unit square, on mesh6, `sd.dev` ranges from 0.89 to 1.09, and
the field’s standard deviation from 0.93 to 1.11; on mesh4, `sd.dev`
stays between 0.96 and 1.04. The standard deviation dips inside each
triangle, the more the larger the triangle is for the range, so that on
mesh6 it varies by about 10% about its local average, and on mesh4,
wherever the data are, by about 4%; both are uneven in their extensions,
where no data are. The assessment needs no data, so it is cheap to
repeat for a new mesh or a new guess of the range.

## Official and forked R-INLA

The meshes and fits above use fmesher and R-INLA as installed, their
official builds. The Julia package fixes a number of their bugs, listed
with their fixes in [upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows forked builds that carry those
fixes. This section builds the six meshes and refits the model on them
with the forked builds, in a separate R process, and names the fix
behind each difference. The helper `rinla_builds.R` finds the forked
builds through the environment variables `INLA_FORK_LIB` and
`INLA_FORK_CALL` (see the vignettes’ README), and writes the summaries
of both builds’ fits for the Julia vignette’s comparison.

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

``` r
forked <- with_rinla_fork(function(coords, y, domain) {
    library(fmesher)
    meshes <- list(mesh1 = fm_mesh_2d_inla(coords, max.edge = c(0.035, 0.1)),
                   mesh2 = fm_mesh_2d_inla(coords, max.edge = c(0.15, 0.2)),
                   mesh3 = fm_mesh_2d_inla(coords, max.edge = c(0.15, 0.2), cutoff = 0.02),
                   mesh4 = fm_mesh_2d_inla(loc.domain = domain, max.edge = c(0.0355, 0.1)),
                   mesh5 = fm_mesh_2d_inla(loc.domain = domain, max.edge = c(0.092, 0.2)),
                   mesh6 = fm_mesh_2d_inla(loc.domain = domain, max.edge = c(0.11, 0.2)))
    fit_toy <- function(mesh) {
        spde <- inla.spde2.pcmatern(mesh, prior.range = c(0.3, 0.5), prior.sigma = c(10, 0.01))
        stack <- inla.stack(data = list(y = y), A = list(fm_basis(mesh, loc = coords), 1),
                            effects = list(list(i = 1:mesh$n), list(beta0 = rep(1, length(y)))), tag = "est")
        inla(y ~ 0 + beta0 + f(i, model = spde), data = inla.stack.data(stack, spde = spde),
             control.predictor = list(A = inla.stack.A(stack)))
    }
    list(fits = lapply(meshes, fit_toy), nodes = sapply(meshes, function(m) m$n), build = rinla_build())
}, coords = coords, y = spdetoy$y, domain = domain)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-0a32e95"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the number of mesh nodes and
the log marginal likelihood, and the largest differences in the
posterior means and standard deviations of the intercept and of the
hyperparameters, in units of the forked builds’ posterior standard
deviations:

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
differences <- sapply(names(fits), function(k) {
    a <- fits[[k]]
    b <- forked$fits[[k]]
    c("mesh nodes" = toy_meshes[[k]]$n - forked$nodes[[k]],
      "log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "intercept (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(ifelse(differences == 0, "0", ifelse(abs(differences) >= 1, sprintf("%.0f", differences),
                                                  sprintf("%.1e", differences))), align = "r")
```

|                         |    mesh1 |    mesh2 |   mesh3 |    mesh4 |    mesh5 |    mesh6 |
|:------------------------|---------:|---------:|--------:|---------:|---------:|---------:|
| mesh nodes              |        0 |        0 |       0 |        0 |        0 |        0 |
| log marginal likelihood | -1.9e-05 | -9.2e-05 | 8.4e-04 | -4.2e-05 | -4.4e-05 | -8.6e-05 |
| intercept (sd)          |  2.9e-05 |  1.2e-04 | 8.4e-04 |  7.4e-05 |  3.2e-05 |  7.7e-04 |
| hyperparameters (sd)    |  1.3e-04 |  3.1e-04 | 2.7e-03 |  2.3e-04 |  1.4e-04 |  4.3e-03 |

Both builds of fmesher give the same meshes, and the fits differ by at
most $4.3 \times 10^{-3}$ posterior standard deviations, in mesh6’s
hyperparameters, and the log marginal likelihoods by at most
$8.4 \times 10^{-4}$, on mesh3. Two fixes explain them. Nearly all come
from the fix of the log posterior of the hyperparameters for
all-Gaussian data, which R-INLA took from an expansion of the likelihood
whose terms cancel ([R-INLA bug
131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)).
The rest, up to $10^{-5}$ posterior standard deviations and
$2.4 \times 10^{-5}$ in the log marginal likelihoods, comes from the fix
of the skewness correction of the hyperparameters’ standard deviations,
which starts one of its two evaluations of the posterior of the
hyperparameters from the latent field that the other left ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)).
The forked program gives the same fits with the official fmesher, whose
fixes change nothing here. All the differences are far smaller than the
posterior uncertainty.

## Summary

In this vignette we:

1.  Built meshes around points and around a domain, and saw what
    `max.edge`, `cutoff` and `offset` do.
2.  Used non-convex hulls as inner boundaries.
3.  Built meshes for an irregular region, around its data or along its
    border.
4.  Meshed a region with a hole, and saw that the field’s correlation
    follows the region rather than crossing the hole.
5.  Built a mesh in a projected coordinate system, in kilometres.
6.  Fitted the same model on six meshes, and compared the posteriors.
7.  Assessed meshes by the standard deviation of a Matérn field on them.
8.  Built the meshes and refitted the model with the forked builds of
    fmesher and R-INLA, and named the fixes behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bakka2017mesh" class="csl-entry">

Bakka, Haakon. 2017. *Mesh Creation Including Coastlines*. BTopic104.
<https://haakonbakkagit.github.io/btopic104.html>.

</div>

<div id="ref-bakka2019non" class="csl-entry">

Bakka, Haakon, Jarno Vanhatalo, Janine B. Illian, Daniel Simpson, and
Håvard Rue. 2019. “Non-Stationary Gaussian Models with Physical
Barriers.” *Spatial Statistics* 29: 268–88.
<https://doi.org/10.1016/j.spasta.2019.01.002>.

</div>

<div id="ref-dambly2023integrated" class="csl-entry">

Dambly, Lea I., Nick J. B. Isaac, Kate E. Jones, Katherine L. Boughey,
and Robert B. O’Hara. 2023. “Integrated Species Distribution Models
Fitted in INLA Are Sensitive to Mesh Parameterisation.” *Ecography* 2023
(7): e06391. <https://doi.org/10.1111/ecog.06391>.

</div>

<div id="ref-frost2026integratednestedlaplaceapproximation"
class="csl-entry">

Frost, Simon. 2026.
*<span class="nocase">IntegratedNestedLaplaceApproximation.jl</span>:
Integrated Nested Laplace Approximation in Julia: R-INLA and
<span class="nocase">inlabru</span>*.
<https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl>.

</div>

<div id="ref-fuglstad2019constructing" class="csl-entry">

Fuglstad, Geir-Arne, Daniel Simpson, Finn Lindgren, and Håvard Rue.
2019. “Constructing Priors That Penalize the Complexity of Gaussian
Random Fields.” *Journal of the American Statistical Association* 114
(525): 445–52. <https://doi.org/10.1080/01621459.2017.1415907>.

</div>

<div id="ref-krainski2019advanced" class="csl-entry">

Krainski, Elias, Virgilio Gómez-Rubio, Haakon Bakka, et al. 2019.
*Advanced Spatial Modeling with Stochastic Partial Differential
Equations Using R and INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9780429031892>.

</div>

<div id="ref-lindgren2024basic" class="csl-entry">

Lindgren, Finn. 2024. *Basic Fmesher Use*. Fmesher article.
<https://inlabru-org.github.io/fmesher/articles/basic_use.html>.

</div>

<div id="ref-lindgren2026fmesher" class="csl-entry">

Lindgren, Finn. 2026. *Fmesher: Triangle Meshes and Related Geometry
Tools*. <https://CRAN.R-project.org/package=fmesher>.

</div>

<div id="ref-lindgren2011explicit" class="csl-entry">

Lindgren, Finn, Håvard Rue, and Johan Lindström. 2011. “An Explicit Link
Between Gaussian Fields and Gaussian Markov Random Fields: The
Stochastic Partial Differential Equation Approach.” *Journal of the
Royal Statistical Society Series B: Statistical Methodology* 73 (4):
423–98. <https://doi.org/10.1111/j.1467-9868.2011.00777.x>.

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

<div id="ref-righetto2020choice" class="csl-entry">

Righetto, Ana Julia, Christel Faes, Yannick Vandendijck, and Paulo
Justiniano Ribeiro. 2020. “On the Choice of the Mesh for the Analysis of
Geostatistical Data Using R-INLA.” *Communications in Statistics -
Theory and Methods* 49 (1): 203–20.
<https://doi.org/10.1080/03610926.2018.1536209>.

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
