# Building and checking meshes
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
- [Comparison with R-INLA](#comparison-with-r-inla)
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

`mesh_2d`, fmesher’s `fm_mesh_2d_inla` (Lindgren 2026), builds a
constrained refined Delaunay triangulation with two layers: an inner
domain around the data, with small triangles, and an outer extension
with larger ones. Its main arguments are:

| Argument | Meaning |
|:---|:---|
| `max_edge` | the largest edge length, in the inner domain and in the extension |
| `cutoff` | the distance below which points are merged into one vertex |
| `offset` | the widths of the inner domain around the points and of the extension; negative values are fractions of the points’ extent |
| `boundary` | the boundaries of the inner domain and of the extension: segments or polygons |
| `domain` | points whose convex hull, widened by the first offset, is the inner domain (fmesher’s `loc.domain`) |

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
2019). The meshes are built and the models fitted with
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) package that implements INLA (Rue et al. 2009) and ports
fmesher’s mesh generator, with figures drawn by Plots.jl (Christ et al.
2023). The [R vignette](R/53_meshes.qmd) builds the same meshes with
fmesher and fits the same models with R-INLA (Rue et al. 2026).

## Setup

The vignettes’ `figures.jl` defines `png_figure`, which shows a plot as
a PNG image: the meshes and maps use it, as their many edges and cells
would make large SVG files. Proj.jl lets the package transform
coordinates between reference systems.

``` julia
using IntegratedNestedLaplaceApproximation
using IntegratedNestedLaplaceApproximation: Polygon
using CSV, DataFrames, LinearAlgebra, Plots, Proj, Statistics
include("../figures.jl")
```

## Data

`SPDEtoy` has 200 observations `y` at random locations `(s1, s2)` in the
unit square, simulated from a Gaussian model with a Matérn field of
range about 0.4 (Krainski et al. 2019, sec. 2.1.4):

``` julia
spdetoy = CSV.read("spdetoy.csv", DataFrame)
coords = Matrix(spdetoy[:, [:s1, :s2]])
size(coords)
```

    (200, 2)

The Paraná data are the longitude, latitude and altitude of 616 rain
gauges in and around the state of Paraná, and the state’s border, in
degrees:

``` julia
stations = CSV.read("parana_stations.csv", DataFrame; missingstring = "NA")
border = Matrix(CSV.read("parana_border.csv", DataFrame))
gauges = Matrix(stations[:, [:longitude, :latitude]])
(gauges = size(gauges, 1), border_points = size(border, 1))
```

    (gauges = 616, border_points = 2055)

A mesh is drawn by its edges. These helpers plot meshes, alone or side
by side:

``` julia
function mesh_lines(mesh)
    x, y = Float64[], Float64[]
    for t in eachrow(mesh.triangles)
        append!(x, mesh.vertices[[t; t[1]], 1], NaN)
        append!(y, mesh.vertices[[t; t[1]], 2], NaN)
    end
    return x, y
end
mesh_plot(mesh, title = ""; kwargs...) =
    plot(mesh_lines(mesh)...; color = :grey40, linewidth = 0.4, aspect_ratio = :equal, label = "", title,
         titlefontsize = 9, kwargs...)
mesh_panels(panels; layout, size) = png_figure(plot(panels...; layout, size))
```

    mesh_panels (generic function with 1 method)

## Building a mesh

To see what the arguments do, Krainski et al. (2019, sec. 2.6.1) builds
meshes around the first five locations of the toy data, and around a
pentagon that covers the unit square, its **domain**:

``` julia
p5 = coords[1:5, :]
domain = [0 0; 1 0; 1 0.7; 0.7 1; 0 1]
meshes = ["max_edge 0.5" => mesh_2d(p5; max_edge = (0.5, 0.5)),
          "and cutoff 0.1" => mesh_2d(p5; max_edge = (0.5, 0.5), cutoff = 0.1),
          "max_edge (0.1, 0.5), cutoff 0.1" => mesh_2d(p5; max_edge = (0.1, 0.5), cutoff = 0.1),
          "offset (0, -0.65)" => mesh_2d(p5; max_edge = (0.1, 0.5), offset = (0, -0.65)),
          "domain" => mesh_2d(; domain, max_edge = (0.3, 0.5), offset = (0.03, 0.5)),
          "domain and cutoff 0.1" => mesh_2d(; domain, max_edge = (0.3, 0.5), offset = (0.03, 0.5), cutoff = 0.1)]
DataFrame(mesh = first.(meshes), nodes = nbasis.(last.(meshes)))
```

<div><div style = "float: left;"><span>6×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | mesh                            | nodes |
|----:|:--------------------------------|------:|
|     | String                          | Int64 |
|   1 | max_edge 0.5                    |    61 |
|   2 | and cutoff 0.1                  |    36 |
|   3 | max_edge (0.1, 0.5), cutoff 0.1 |    81 |
|   4 | offset (0, -0.65)               |   203 |
|   5 | domain                          |   116 |
|   6 | domain and cutoff 0.1           |    88 |

</div>

``` julia
panels = map(meshes) do (name, mesh)
    p = mesh_plot(mesh, name)
    occursin("domain", name) ? plot!(p, domain[[1:end; 1], 1], domain[[1:end; 1], 2]; color = :blue, label = "") :
        scatter!(p, p5[:, 1], p5[:, 2]; color = :red, markersize = 3, markerstrokewidth = 0, label = "")
end
mesh_panels(panels; layout = (2, 3), size = (900, 620))
```

<div id="fig-arguments">

<img src="53_meshes_files/figure-commonmark/fig-arguments-output-1.png"
width="864" height="595" />

Figure 1: Meshes around five points (red) or a domain (blue), with
different arguments.

</div>

Without a cutoff, every point, and every vertex of the boundaries that
`mesh_2d` draws around the points, is a node, however close to another,
which leaves small and thin triangles (61 nodes); a cutoff of 0.1 merges
those closer than that (36 nodes). A smaller `max_edge` inside refines
the inner domain only (81 nodes). By default the inner domain reaches 5%
of the points’ extent beyond them, and the extension a further 15%; with
`offset = (0, -0.65)` the inner domain is the points’ convex hull, and
the extension reaches 65% of their extent beyond it (203 nodes). Around
the domain (116 nodes), the corners of the widened pentagon leave a few
small triangles, which a cutoff removes (88 nodes).

## Non-convex hulls

A convex inner domain wastes nodes where the data are not. A
**non-convex hull**, `nonconvex_hull` (fmesher’s `fm_nonconvex_hull`),
follows the points at a distance `convex`, with concave corners of
radius at least `concave`; negative values are fractions of the points’
extent, and the default is $-0.15$ for both. The hull is the boundary of
the inner domain (Krainski et al. 2019, sec. 2.6.2):

``` julia
hulls = ["default" => nonconvex_hull(p5),
         "convex 0.5" => nonconvex_hull(p5; convex = 0.5, concave = -0.15),
         "concave 0.5" => nonconvex_hull(p5; concave = 0.5),
         "concave 0.5, resolution 20" => nonconvex_hull(p5; concave = 0.5, resolution = 20)]
hull_meshes = [name => mesh_2d(; boundary = hull, cutoff = 0.05, max_edge = (0.1, 0.2)) for (name, hull) in hulls]
DataFrame(hull = first.(hull_meshes), nodes = nbasis.(last.(hull_meshes)))
```

<div><div style = "float: left;"><span>4×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | hull                       | nodes |
|----:|:---------------------------|------:|
|     | String                     | Int64 |
|   1 | default                    |   238 |
|   2 | convex 0.5                 |   771 |
|   3 | concave 0.5                |   293 |
|   4 | concave 0.5, resolution 20 |   289 |

</div>

``` julia
panels = [scatter!(mesh_plot(mesh, name), p5[:, 1], p5[:, 2]; color = :red, markersize = 3, markerstrokewidth = 0,
                   label = "") for (name, mesh) in hull_meshes]
mesh_panels(panels; layout = (2, 2), size = (700, 640))
```

<div id="fig-hulls">

<img src="53_meshes_files/figure-commonmark/fig-hulls-output-1.png"
width="672" height="614" />

Figure 2: Meshes with non-convex hulls around the five points (red) as
their inner boundaries.

</div>

The default hull keeps the inner domain close to the points, at 15% of
their extent. A larger `convex` widens it, here to 0.5 around each
point, which more than triples the mesh (771 nodes against 238); a
larger `concave` rounds its concave corners (293 nodes); and since the
hull is a contour of the distance from the points on a lattice of
`resolution` points each way, a coarser lattice gives a coarser hull
(289 nodes). These node counts differ by a few from fmesher’s (239, 766,
295 and 291 in the R vignette): the package traces the contour with its
own marching squares, fmesher with R’s `contourLines`. Under
`INLACompat()`, with INLACompatGPL loaded, the hulls and the meshes are
fmesher’s.

## Meshes for a region

The rain gauges of Paraná cover an irregular region. Following Krainski
et al. (2019, sec. 2.6.4), a non-convex hull of the gauges, at a
distance of 3% of their extent, is the inner boundary of two meshes, a
coarse one and a finer one with a wider extension:

``` julia
parana_hull = nonconvex_hull(gauges; convex = -0.03, concave = -0.05, resolution = 100)
parana_coarse = mesh_2d(; boundary = parana_hull, max_edge = (0.7, 0.7), cutoff = 0.35, offset = (-0.05, -0.05))
parana_fine = mesh_2d(; boundary = parana_hull, max_edge = (0.45, 1), cutoff = 0.2)
(coarse = nbasis(parana_coarse), fine = nbasis(parana_fine))
```

    (coarse = 185, fine = 380)

The state’s border can be the boundary instead, as a coastline would be
(Bakka 2017). A cutoff merges the border’s points that are closer than
it, and so simplifies the border:

``` julia
parana_border = mesh_2d(; boundary = Polygon(border), max_edge = (0.25, 1), cutoff = 0.1)
nbasis(parana_border)
```

    987

``` julia
panels = map(["coarse" => parana_coarse, "finer" => parana_fine, "border" => parana_border]) do (name, mesh)
    p = mesh_plot(mesh, name; xlabel = "longitude", ylabel = "latitude")
    plot!(p, border[:, 1], border[:, 2]; color = :blue, linewidth = 1, label = "")
    scatter!(p, gauges[:, 1], gauges[:, 2]; color = :red, markersize = 1.2, markerstrokewidth = 0, label = "")
end
mesh_panels(panels; layout = (1, 3), size = (1000, 360))
```

<div id="fig-parana">

<img src="53_meshes_files/figure-commonmark/fig-parana-output-1.png"
width="960" height="346" />

Figure 3: Meshes for Paraná: a coarse and a finer one around a
non-convex hull of the rain gauges, and one with the state’s border as
its inner boundary.

</div>

The coarse mesh has 185 nodes and a narrow extension, of 5% of the
gauges’ extent; the finer one has 380 nodes and the default extension of
15% (fmesher’s hulls give 187 and 381). The mesh with the border as its
inner boundary has 987 nodes, many of them along the border, whose
detail it keeps down to the cutoff of 0.1°. Following a boundary is
worth its nodes where the boundary is physical, like a coastline, or
where predictions are wanted right up to it; otherwise a hull of the
data serves with fewer.

## Holes and physical boundaries

A field may live in a region with holes: fish in a lake with islands, or
animals in a forest crossed by rivers. A mesh of the region alone, holes
left out, keeps the field from borrowing strength across them, since the
SPDE only connects nodes along the mesh (Krainski et al. 2019, sec.
2.6.6). Here the region is a lake with an island and a bay of land,
after Krainski et al. (2019); a `Polygon` with a hole is its boundary,
and a mesh with a single layer, without an extension, fills it:

``` julia
outer = [0 5; 15 0; 15 10; 20 10; 20 0; 30 0; 30 20; 0 20]
island = [5 7; 7 7; 7 15; 5 15]
lake = mesh_2d(; boundary = Polygon(outer, island), max_edge = 2)
nbasis(lake)
```

    351

The prior correlation of a Matérn field on this mesh, with range 10,
between its value at the node nearest the point $(3, 11)$, west of the
island, and its values elsewhere shows the effect: `matern_precision`
(fmesher’s `fm_matern_precision`) is the precision matrix of the field’s
values at the nodes, and `MeshEvaluator` interpolates the correlations
on a grid:

``` julia
Q = matern_precision(lake, 2; range = 10)
Σ = inv(Matrix(Q))
k = argmin(vec(sum(abs2, lake.vertices[:, 1:2] .- [3 11]; dims = 2)))
correlation = Σ[:, k] ./ sqrt.(diag(Σ) .* Σ[k, k])
grid = MeshEvaluator(lake; xlim = (0, 30), ylim = (0, 20), dims = (151, 101))
correlation_map = evaluate_field(grid, correlation)
size(correlation_map)
```

    (151, 101)

At two points about 4.7 from it, one north of it in open water and one
east of it behind the island, the correlations are:

``` julia
(open_water = (basis(lake, [3.3 16.2]) * correlation)[1], behind_island = (basis(lake, [8.0 11.0]) * correlation)[1])
```

    (open_water = 0.5396451018367892, behind_island = 0.1004159124516808)

``` julia
p = heatmap(grid.lattice.x, grid.lattice.y, permutedims(correlation_map); color = :viridis, aspect_ratio = :equal,
            colorbar_title = "correlation", xlims = (0, 30), ylims = (0, 20), size = (700, 470))
plot!(p, mesh_lines(lake)...; color = :white, linewidth = 0.3, alpha = 0.5, label = "")
scatter!(p, lake.vertices[k:k, 1], lake.vertices[k:k, 2]; color = :white, markersize = 5, label = "")
png_figure(p)
```

<div id="fig-lake">

<img src="53_meshes_files/figure-commonmark/fig-lake-output-1.png"
width="672" height="451" />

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
ground. `transform_crs` (fmesher’s `fm_transform`) transforms the
coordinates, and the mesh, which carries its CRS, then takes `max_edge`
and `cutoff` in kilometres:

``` julia
lonlat = CRS("+proj=longlat +datum=WGS84")
utm = CRS("+proj=utm +zone=22 +south +datum=WGS84 +units=km")
gauges_km = transform_crs(gauges, utm; from = lonlat)
border_km = transform_crs(border, utm; from = lonlat)
hull_km = nonconvex_hull(gauges_km; convex = -0.03, concave = -0.05, resolution = 100)
parana_km = mesh_2d(; boundary = hull_km, max_edge = (50, 100), cutoff = 20, crs = utm)
(nodes = nbasis(parana_km), extent_km = round.(vec(maximum(gauges_km; dims = 1) .- minimum(gauges_km; dims = 1))))
```

    (nodes = 360, extent_km = [631.0, 488.0])

``` julia
p = mesh_plot(parana_km; xlabel = "easting (km)", ylabel = "northing (km)", size = (640, 520))
plot!(p, border_km[:, 1], border_km[:, 2]; color = :blue, linewidth = 1, label = "")
scatter!(p, gauges_km[:, 1], gauges_km[:, 2]; color = :red, markersize = 1.5, markerstrokewidth = 0, label = "")
png_figure(p)
```

<div id="fig-utm">

<img src="53_meshes_files/figure-commonmark/fig-utm-output-1.png"
width="614" height="499" />

Figure 5: A mesh for Paraná in UTM coordinates (km), with the state’s
border and the rain gauges.

</div>

The gauges span 631 km from west to east and 488 km from south to north.
With edges of at most 50 km inside and 100 km in the extension, and a
cutoff of 20 km, the mesh has 360 nodes (fmesher’s hull gives 356), its
triangles have the same shape on the ground as on the map, and a model’s
range, and its prior, are in kilometres.

## The model

How much does the mesh matter for the posterior? Krainski et al. (2019,
secs. 2.5.4, 2.6.3) fits the toy data’s model on six meshes: two with
the data locations as nodes, one of them coarse, a third with a cutoff,
and three around the domain of about the same sizes. The model is

$$y_i = \beta_0 + u(s_i) + \epsilon_i, \qquad \epsilon_i \sim N(0, \sigma_e^2),$$

with $u$ a Matérn field with PC priors (Fuglstad et al. 2019),
$P(\rho < 0.3) = 0.5$ on its range and $P(\sigma > 10) = 0.01$ on its
standard deviation, as in the [SPDE
vignette](../52_spde_intro/52_spde_intro.qmd):

``` julia
toy_meshes = ["mesh1" => mesh_2d(coords; max_edge = (0.035, 0.1)),
              "mesh2" => mesh_2d(coords; max_edge = (0.15, 0.2)),
              "mesh3" => mesh_2d(coords; max_edge = (0.15, 0.2), cutoff = 0.02),
              "mesh4" => mesh_2d(; domain, max_edge = (0.0355, 0.1)),
              "mesh5" => mesh_2d(; domain, max_edge = (0.092, 0.2)),
              "mesh6" => mesh_2d(; domain, max_edge = (0.11, 0.2))]
DataFrame(mesh = first.(toy_meshes), nodes = nbasis.(last.(toy_meshes)))
```

<div><div style = "float: left;"><span>6×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | mesh   | nodes |
|----:|:-------|------:|
|     | String | Int64 |
|   1 | mesh1  |  2917 |
|   2 | mesh2  |   489 |
|   3 | mesh3  |   371 |
|   4 | mesh4  |  2884 |
|   5 | mesh5  |   487 |
|   6 | mesh6  |   361 |

</div>

``` julia
panels = [scatter!(mesh_plot(mesh, name), coords[:, 1], coords[:, 2]; color = :red, markersize = 1.2,
                   markerstrokewidth = 0, label = "") for (name, mesh) in toy_meshes]
mesh_panels(panels; layout = (2, 3), size = (900, 620))
```

<div id="fig-toy-meshes">

<img src="53_meshes_files/figure-commonmark/fig-toy-meshes-output-1.png"
width="864" height="595" />

Figure 6: The six meshes for the toy data, with the data locations
(red).

</div>

## Fitting the model

Each mesh has its own SPDE model and projector matrix, so the model is
fitted once for each, through a stack:

``` julia
function fit_toy(mesh)
    spde = spde2_pcmatern(mesh; prior_range = (0.3, 0.5), prior_sigma = (10.0, 0.01))
    stack = INLAStack(; data = (y = spdetoy.y,), A = [basis(mesh, coords), 1],
                      effects = [(i = 1:nbasis(mesh),), (beta0 = ones(nrow(spdetoy)),)], tag = "est")
    return inla(@inlaformula(y ~ 0 + beta0 + f(i, spde)), stack)
end
fits = [name => fit_toy(mesh) for (name, mesh) in toy_meshes]
last(fits[5])
```

    INLAResult (ExactNumerics, 3 hyperparameters)

    Fixed effects:
     Row │ name   mean     sd        0.025quant  0.5quant  0.975quant  mode     kl ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ beta0  9.52901  0.720293     8.02357     9.543     10.9524  9.56492  0. ⋯
                                                                    1 column omitted

    Random effect i: 487 nodes

    Hyperparameters:
     Row │ name                               mean      sd         0.025quant  0.5 ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ Precision for the Gaussian obser…  2.80591   0.454738     2.01349   2.7 ⋯
       2 │ Range for i                        0.379785  0.0924305    0.238813  0.3
       3 │ Stdev for i                        1.96744   0.29966      1.46718   1.9
                                                                   3 columns omitted

    log marginal likelihood: -303.0179482003017 (integration), -303.0301583923821 (Gaussian)

## Results

The posterior means of the intercept, of the noise standard deviation,
and of the field’s range and standard deviation, and the log marginal
likelihood, on each mesh:

``` julia
hyper(fit, name) = fit.summary_hyperpar[findfirst(==(name), fit.summary_hyperpar.name), :mean]
noise_sd(fit) = mean(transform_marginal(t -> 1 / sqrt(t),
                                        fit.marginals_hyperpar["Precision for the Gaussian observations"]))
DataFrame(mesh = first.(fits), nodes = nbasis.(last.(toy_meshes)),
          beta0 = [f.summary_fixed[1, :mean] for f in last.(fits)], sigma_e = noise_sd.(last.(fits)),
          range = [hyper(f, "Range for i") for f in last.(fits)], sigma = [hyper(f, "Stdev for i") for f in last.(fits)],
          mlik = [f.mlik.integration for f in last.(fits)])
```

<div><div style = "float: left;"><span>6×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | mesh   | nodes |   beta0 |  sigma_e |    range |   sigma |     mlik |
|----:|:-------|------:|--------:|---------:|---------:|--------:|---------:|
|     | String | Int64 | Float64 |  Float64 |  Float64 | Float64 |  Float64 |
|   1 | mesh1  |  2917 | 9.51795 | 0.486209 | 0.357322 | 1.89035 | -298.818 |
|   2 | mesh2  |   489 | 9.53794 | 0.529592 | 0.391443 | 1.84862 | -303.085 |
|   3 | mesh3  |   371 | 9.53746 |  0.53138 | 0.395095 | 1.83066 | -300.877 |
|   4 | mesh4  |  2884 | 9.53003 | 0.536849 | 0.353491 | 1.91853 | -300.052 |
|   5 | mesh5  |   487 | 9.52901 | 0.602841 | 0.379785 | 1.96744 | -303.018 |
|   6 | mesh6  |   361 | 9.51719 | 0.652788 |  0.40817 | 1.99953 | -305.895 |

</div>

``` julia
p = plot(; xlabel = "range", ylabel = "density", legend = :topright)
for (name, fit) in fits
    m = fit.marginals_hyperpar["Range for i"]
    r = range(0.1, 1.0; length = 300)
    plot!(p, r, pdf.(Ref(m), r); label = name, linewidth = 2,
          linestyle = name in ("mesh4", "mesh5", "mesh6") ? :dash : :solid)
end
p
```

<div id="fig-range">

![](53_meshes_files/figure-commonmark/fig-range-output-1.svg)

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
problem, and after one, for the posterior range. `mesh_assessment` with
`method = :fmesher` (fmesher’s `fm_assess`) computes, on a lattice over
the mesh, the standard deviation of a Matérn field of that range and
unit variance, as the mesh represents it (Krainski et al. 2019, sec.
2.7). Away from the boundary it should be close to 1. The column
`sd_dev` is one plus its deviation from a local average of the standard
deviations around the nodes nearby: it departs from 1 where the
triangles are too large for the range. Here are the coarsest and the
finest meshes around the domain, for a range of 0.4:

``` julia
assessments = ["mesh6" => mesh_assessment(last(toy_meshes[6]), 0.4; method = :fmesher),
               "mesh4" => mesh_assessment(last(toy_meshes[4]), 0.4; method = :fmesher)]
DataFrame(mesh = first.(assessments),
          sd_dev_inside = [extrema(filter(isfinite, a.sd_dev[(0 .< a.x .< 1) .& (0 .< a.y .< 1)])) for a in last.(assessments)],
          sd_inside = [extrema(filter(isfinite, a.sd[(0 .< a.x .< 1) .& (0 .< a.y .< 1)])) for a in last.(assessments)])
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | mesh   | sd_dev_inside       | sd_inside           |
|----:|:-------|:--------------------|:--------------------|
|     | String | Tuple…              | Tuple…              |
|   1 | mesh6  | (0.893099, 1.09379) | (0.929633, 1.11489) |
|   2 | mesh4  | (0.956022, 1.03519) | (0.986841, 1.21083) |

</div>

``` julia
function lattice_map(a, column, title)
    xs, ys = sort(unique(a.x)), sort(unique(a.y))
    z = fill(NaN, length(ys), length(xs))
    for (x, y, v) in zip(a.x, a.y, a[!, column])
        z[searchsortedfirst(ys, y), searchsortedfirst(xs, x)] = v
    end
    return heatmap(xs, ys, z; color = :viridis, aspect_ratio = :equal, title, titlefontsize = 9,
                   clims = (0.9, 1.1), colorbar_title = String(column))
end
mesh_panels([lattice_map(a, :sd_dev, name) for (name, a) in assessments]; layout = (1, 2), size = (900, 360))
```

<div id="fig-assess">

<img src="53_meshes_files/figure-commonmark/fig-assess-output-1.png"
width="864" height="346" />

Figure 8: The standard deviation of a Matérn field of range 0.4 on two
meshes, relative to its local average (sd_dev).

</div>

Inside the unit square, on mesh6, `sd_dev` ranges from 0.89 to 1.09, and
the field’s standard deviation from 0.93 to 1.11; on mesh4, `sd_dev`
stays between 0.96 and 1.04. The standard deviation dips inside each
triangle, the more the larger the triangle is for the range, so that on
mesh6 it varies by about 10% about its local average, and on mesh4,
wherever the data are, by about 4%; both are uneven in their extensions,
where no data are. The assessment needs no data, so it is cheap to
repeat for a new mesh or a new guess of the range.

## Comparison with R-INLA

The [R vignette](R/53_meshes.qmd) builds the meshes with the official
and the forked builds of fmesher, and fits the toy model on them with
R-INLA’s official and forked builds, the latter carrying the fixes of
the bugs that this package fixes. Under `INLACompat()`, which needs the
companion package INLACompatGPL (Frost 2026a), `mesh_2d` and `basis`
follow fmesher’s arithmetic, and the fit R-INLA’s approximations. Here
the model on `mesh5`:

``` julia
using INLACompatGPL
include("../comparison.jl")
compat = INLACompat()
mesh_compat = mesh_2d(; domain, max_edge = (0.092, 0.2), numerics = compat)
spde_compat = spde2_pcmatern(mesh_compat; prior_range = (0.3, 0.5), prior_sigma = (10.0, 0.01))
stack_compat = INLAStack(; data = (y = spdetoy.y,), A = [basis(mesh_compat, coords; numerics = compat), 1],
                         effects = [(i = 1:nbasis(mesh_compat),), (beta0 = ones(nrow(spdetoy)),)], tag = "est")
fit_compat = inla(@inlaformula(y ~ 0 + beta0 + f(i, spde_compat)), stack_compat; numerics = compat)
comparison_table(last(fits[5]), fit_compat, "mesh5")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| beta0 | 9.529 (0.7203) | 9.5294 (0.7174) | 9.5294 (0.7174) | 9.5294 (0.7174) |
| Precision for the Gaussian observations | 2.8059 (0.4547) | 2.807 (0.4541) | 2.807 (0.4541) | 2.807 (0.4541) |
| Range for i | 0.37979 (0.09243) | 0.37994 (0.09261) | 0.37994 (0.09262) | 0.37994 (0.09261) |
| Stdev for i | 1.9674 (0.2997) | 1.9673 (0.299) | 1.9673 (0.299) | 1.9673 (0.299) |
| log marginal likelihood | -303.02 | -304.32 | -304.32 | -304.32 |

`INLACompat()` reproduces the forked build’s fit bit for bit, as it does
on the other five meshes. The official build differs from it by at most
$1.4 \times 10^{-4}$ posterior standard deviations, through the fixes
that the R vignette’s section “Official and forked R-INLA” names. The
default numerics differ by up to about 4e-3 posterior standard
deviations, in the summaries that R-INLA computes from tabulated
marginals and the package exactly, and their log marginal likelihood is
1.3 above R-INLA’s, whose estimate includes an offset that depends on
its integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Built meshes around points and around a domain, and saw what
    `max_edge`, `cutoff` and `offset` do.
2.  Used non-convex hulls as inner boundaries.
3.  Built meshes for an irregular region, around its data or along its
    border.
4.  Meshed a region with a hole, and saw that the field’s correlation
    follows the region rather than crossing the hole.
5.  Built a mesh in a projected coordinate system, in kilometres.
6.  Fitted the same model on six meshes, and compared the posteriors.
7.  Assessed meshes by the standard deviation of a Matérn field on them.
8.  Compared a fit with R-INLA’s official and forked builds.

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

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-christ2023plots" class="csl-entry">

Christ, Simon, Daniel Schwabeneder, Christopher Rackauckas, Michael
Krabbe Borregaard, and Thomas Breloff. 2023.
“<span class="nocase">Plots.jl</span> – a User Extendable Plotting API
for the Julia Programming Language.” *Journal of Open Research Software*
11: 5. <https://doi.org/10.5334/jors.431>.

</div>

<div id="ref-dambly2023integrated" class="csl-entry">

Dambly, Lea I., Nick J. B. Isaac, Kate E. Jones, Katherine L. Boughey,
and Robert B. O’Hara. 2023. “Integrated Species Distribution Models
Fitted in INLA Are Sensitive to Mesh Parameterisation.” *Ecography* 2023
(7): e06391. <https://doi.org/10.1111/ecog.06391>.

</div>

<div id="ref-frost2026inlacompatgpl" class="csl-entry">

Frost, Simon. 2026a. *<span class="nocase">INLACompatGPL.jl</span>:
GPL-Licensed Companion of
<span class="nocase">IntegratedNestedLaplaceApproximation.jl</span>:
R-INLA’s GSL, Rmath and Inlabru Code for INLACompat*.
<https://github.com/ecorecipes/INLACompatGPL.jl>.

</div>

<div id="ref-frost2026integratednestedlaplaceapproximation"
class="csl-entry">

Frost, Simon. 2026b.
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

</div>
