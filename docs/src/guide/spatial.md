```@meta
CurrentModule = IntegratedNestedLaplaceApproximation
```

# [Spatial models](@id guide-spatial-models)

SPDE models represent Gaussian fields with Matérn covariance through a
finite-element basis on a mesh (Lindgren, Rue and Lindström, 2011). This
covers R-INLA's `inla.spde2.pcmatern` and `inla.spde2.matern`, with
fmesher's finite-element matrices and basis functions reproduced to the last
bits (under `INLACompat`, those of fmesher with its fork's fixes; see
[`fem_matrices`](@ref) and [`basis`](@ref)). At points on mesh vertices and
edges, fmesher's projector carries rounding residuals (weights of order
1e-17) that depend on the triangle its point location picks. `INLACompat`
reproduces them
([`FmesherLocator`](@ref IntegratedNestedLaplaceApproximation.FmesherLocator)),
so stacks keep the same columns as R-INLA's; `ExactNumerics` gives exact
zeros. Build projectors under the fit's numerics, e.g.
`basis(mesh, points; numerics = INLACompat())`.

## Meshes

[`mesh_2d`](@ref) is fmesher's `fm_mesh_2d_inla`, and [`rcdt_2d`](@ref) its
`fm_rcdt_2d_inla`, from a port of fmesher's mesh generator: under
`INLACompat` the meshes are fmesher's bit for bit (the vertices, their order
and the triangles), so a model fitted on a mesh built in Julia is the model
R-INLA fits on fmesher's. Under `ExactNumerics` the geometric predicates are
exact, which changes a mesh only where points are nearly co-circular or
collinear.

```julia
# A triangulation around the data locations (fmesher's fm_mesh_2d_inla).
mesh = mesh_2d(hcat(df.sx, df.sy); max_edge = (0.1, 0.3), offset = (0.1, 0.3), numerics = INLACompat())

# Within a domain's outline (fmesher's loc.domain), as vignette 52's mesh.
mesh = mesh_2d(; domain = [0 0; 1 0; 1 0.7; 0.7 1; 0 1], max_edge = (0.092, 0.2))

# Or import an fmesher mesh: TriangleMesh(mesh$loc, mesh$graph$tv).
mesh = TriangleMesh(loc, tv)

# On the sphere (fm_mesh_2d_inla with a geocentric crs): points in longitude
# and latitude, meshed on the unit sphere (lengths in radians), and the mesh
# on the Earth in kilometres. EPSG codes need PROJ (`using Proj`).
globe = mesh_2d(lonlat; points_crs = CRS("EPSG:4326"), crs = CRS(:globe), max_edge = (0.1, 0.3))

# The Delaunay triangulation of the points within their convex hull
# (fmesher's fm_delaunay_2d, R-INLA's inla.delaunay), without refinement.
tri = delaunay_2d(hcat(df.sx, df.sy))

# A 1-D mesh (fm_mesh_1d, degree 1), optionally cyclic or with Dirichlet ends.
mesh1 = IntervalMesh(0:0.5:10; boundary = :neumann)
```

[`fem_matrices`](@ref) gives the mass and stiffness matrices, and
[`basis`](@ref) the projector matrix from mesh nodes to points.

## Domain boundaries

[`nonconvex_hull`](@ref) is fmesher's `fm_nonconvex_hull` (its default
method): a boundary that follows the data at a distance `convex`, with
concave corners of radius at least `concave`. The data are points, or
polygons and lines (any GeoInterface geometry), whose hull follows their
edges and fills the polygons, as fmesher's does. [`nonconvex_hulls`](@ref) gives
several, such as the inner and outer boundaries of a mesh. Both return
[`Segments`](@ref) (fmesher's `fm_segm`), which [`mesh_2d`](@ref) takes as
boundaries, in layers as fmesher's `boundary = list(inner, outer)`, with
holes and several parts; `interior` adds lines that the triangles' edges
follow.

```julia
using IntegratedNestedLaplaceApproximation: Polygon, Polyline      # public, not exported

hulls = nonconvex_hulls(points; convex = (0.1, 0.3))   # the inner and outer boundaries
mesh = mesh_2d(points; boundary = hulls, max_edge = (0.05, 0.2))
coast = Polygon(outer_ring, lake)                       # a polygon with a hole
mesh = mesh_2d(points; boundary = coast, interior = Polyline(river), max_edge = 0.1)
hulls = nonconvex_hulls(coast; convex = (0.1, 0.3))      # around the polygon, lake and all
```

The hulls are fmesher's bit for bit under `INLACompat` with
INLACompatGPL loaded, which supplies R's `contourLines`; without it
`INLACompat` refuses unless opted in (`INLACompat(fallbacks = true)`), and
then the contours come from the package's marching squares, and the hulls
agree with fmesher's to the simplification's tolerance, but for saddle cells
of the distance field, which the package resolves as the bilinear
interpolant does and R by the points' positions (so a bridge one lattice
cell wide between two parts of a hull may be there in one and not the
other). [`polygons`](@ref) turns
boundary segments into [`Polygon`](@ref)s, e.g. for [`pixels`](@ref)'s
mask, and [`join_segments`](@ref), [`split_segments`](@ref) and
[`simplify_segments`](@ref) are fmesher's `fm_segm_join`, `fm_segm_split`
and `fm_simplify`.

## Prediction grids

[`MeshEvaluator`](@ref) is fmesher's `fm_evaluator`: the projector from a
mesh to a lattice of points ([`Lattice2D`](@ref)) or to given points, with
which [`evaluate_field`](@ref) evaluates fields (`fm_evaluate`).
[`pixels`](@ref) is `fm_pixels`: the centres of a grid of pixels over a
mesh, kept if they lie in the mesh or in polygons.

```julia
ev = MeshEvaluator(mesh; dims = (200, 150))      # a lattice over the mesh's vertices
values = evaluate_field(ev, field)               # a 200 × 150 matrix, NaN outside the mesh
heatmap(ev.lattice.x, ev.lattice.y, values)      # e.g. with Makie

grid = pixels(mesh; dims = (100, 100), mask = Polygon(domain))   # a DataFrame of x and y
mask = pixels(mesh; dims = (100, 100), format = :raster)         # with Rasters.jl: a Raster
```

On a [`SphereMesh`](@ref) the lattice is a map of the sphere
(`projection = :longlat`, `:longsinlat` or `:mollweide`;
[`mesh_2d_map`](@ref)). Under `INLACompat` the lattices, projectors, values
and pixels are fmesher's bit for bit, so that predictions on them use R's
points; build them with the fit's numerics.

### Plots

With Makie loaded (the package's extension), Makie's functions draw the
package's meshes, segments, polygons, lines and lattices:

```julia
using CairoMakie
plot(mesh)                                     # its edges (wireframe); a SphereMesh in 3-D
mesh(mesh; color = field)                      # a field's values at the vertices
plot(Segments(boundary)); poly(Polygon(outer, hole)); lines(Polyline(part1, part2))
heatmap(ev, evaluate_field(ev, field))         # a field on a MeshEvaluator's (or a Lattice2D's) grid
```

Plots.jl draws the samplers, through their recipes: a [`Polygon`](@ref)
(or a vector of them) as a shape of all its rings, a [`Polyline`](@ref) as
a path of its parts and a [`MultiPoint`](@ref) as a scatter. Plots fills
each ring, so a hole shows by its outline; `seriestype = :path` draws the
outlines alone:

```julia
using Plots
plot(Polygon(outer, hole); fillalpha = 0.3); plot!(Polyline(part1, part2)); plot!(MultiPoint(points))
```

## Coordinate reference systems

A [`CRS`](@ref) is fmesher's `fm_crs`: a WKT2 text, with an optional oblique
rotation. fmesher's predefined CRSs ([`PREDEFINED_CRS`](@ref)) and WKT2
texts need nothing more; EPSG codes, PROJ strings and transformations need
PROJ, from the package extension on Proj.jl (`using Proj`). Meshes,
[`Segments`](@ref), lattices and integration samplers ([`Polygon`](@ref),
[`Polyline`](@ref), [`MultiPoint`](@ref)) carry a CRS ([`crs`](@ref),
[`set_crs`](@ref)), and [`transform_crs`](@ref) (fmesher's `fm_transform`)
transforms them, or points, between CRSs. [`integration_points`](@ref)
transforms its points into a sampler's CRS as fmesher does.

```julia
using Proj
lonlat, utm = CRS("EPSG:4326"), CRS("EPSG:32630")       # or CRS(4326), CRS("+proj=utm +zone=30 ...")
xy = transform_crs(points, utm; from = lonlat)              # k × 2 matrices
coast = transform_crs(Segments(coast_lonlat; crs = lonlat), utm)

# A mesh in UTM (fmesher's fm_mesh_2d_inla(..., crs = )): the points (from
# points_crs) and segments with a CRS are transformed into it first, so that
# max_edge, offset and cutoff are in its units (metres); the mesh carries it.
mesh = mesh_2d(points; points_crs = lonlat, boundary = Segments(coast_lonlat; crs = lonlat), crs = utm,
               max_edge = 5e3)

# On the sphere: data in longitude and latitude onto a unit-sphere mesh.
sphere = set_crs(globe_mesh(8), CRS(:sphere))
s = transform_crs(points, CRS(:sphere); from = CRS(:longlat_norm))
ev = MeshEvaluator(sphere; crs = CRS(:mollweide_globe), dims = (360, 180))   # a Mollweide map
```

The WKT tools ([`ellipsoid_radius`](@ref), [`set_ellipsoid_radius`](@ref),
[`length_unit`](@ref), [`set_length_unit`](@ref), [`is_geocentric`](@ref),
[`projection_type`](@ref), [`crs_bounds`](@ref) and the item tree,
[`wkt_tree`](@ref)) give fmesher's results on its texts, character for
character. Under `INLACompat` the transformations are fmesher's bit for bit
(checked against R's sf on PROJ 9.5.1, with Proj.jl on PROJ 9.9): its steps
through the unit sphere for oblique rotations and changes of radius, R's
arithmetic for the rotations, and its bounds, where points outside become
`NaN`. fmesher loses the datum of CRSs read from strings such as
`"EPSG:27700"` (it reads them again from their PROJ strings) and drops the
datum shift between ellipsoids of different radii, so that its
transformations from WGS 84 to the British National Grid are some 100 m
off; `ExactNumerics` keeps both, and agrees with sf's `st_transform`.

## GeoInterface geometries

The package's [`Polygon`](@ref), [`Polyline`](@ref) and [`MultiPoint`](@ref)
implement GeoInterface's traits, and [`crs`](@ref) is GeoInterface's own `crs`
(the function that Rasters.jl and other packages export), whose values,
[`CRS`](@ref)s, are GeoFormatTypes CRS formats.

Any GeoInterface geometry (Shapefile.jl's, GeoDataFrames.jl's, LibGEOS.jl's,
GeometryBasics.jl's and others') serves where the package's do: as a mesh's
boundary, interior lines or points ([`mesh_2d`](@ref), [`rcdt_2d`](@ref)), as
integration samplers (alone, in a vector, in a table with a `geometry` column
such as GeoDataFrames', whose CRS its geometries take, or as a feature
collection, its features' `weight` properties as the samplers' weights), and
as the domain of [`pixels`](@ref)' mask, [`mesh_intersection`](@ref),
[`hexagon_lattice`](@ref), [`mesh_contains`](@ref), [`nonconvex_hull`](@ref),
[`bounding_box`](@ref) and [`PolygonCovariate`](@ref). Their CRSs
(GeoFormatTypes values) are read as `CRS(format)`, and `Polygon(geometry)`,
`Polyline(geometry)` and `MultiPoint(geometry)` convert them explicitly, and
[`transform_crs`](@ref) transforms them (into the package's types).

A multipolygon becomes one `Polygon` of all its rings, which the even-odd rule
reads as the union of its polygons, as sf does for valid ones; a ring is a
hole if an odd number of the others enclose it, and the overlaps of an invalid
multipolygon's polygons are left out.

```julia
using Shapefile                                     # or GeoDataFrames, LibGEOS, ...
table = Shapefile.Table("coast.shp")
coast = table.geometry[1]                           # a GeoInterface (multi)polygon
mesh = mesh_2d(points; boundary = coast, max_edge = 0.1)
mesh = mesh_2d(sites; domain = coast, max_edge = 0.1)   # sites: GeoInterface points; coast widens the domain
ips = integration_points(mesh; samplers = table)    # each row a sampler
cells = hexagon_lattice(coast; edge_len = 0.05)
```

## Tensor product spaces

A [`TensorSpace`](@ref) is fmesher's `fm_tensor`: the product of function
spaces, such as a mesh in space and a 1-D mesh in time, whose basis
functions are the products of theirs, the first space's index fastest.
[`basis`](@ref) takes one set of locations per space, and
[`fem_matrices`](@ref) gives fmesher's Kronecker sums (`cc`, `g1`, `g2`). As
a component's mapper it maps space-time inputs, as inlabru's
`bm_fmesher(fm_tensor(...))`, its input a named tuple of the spaces':

```julia
tensor = TensorSpace(space = mesh, time = IntervalMesh(1:5))
fem = fem_matrices(tensor)
Q = IntegratedNestedLaplaceApproximation.stored_sum(fem.cc, fem.g1)   # inlabru's fem$cc + fem$g1
cmp = @inlaformula(~ Intercept(1) + field((space = (x, y), time = t), Generic0(Q); mapper = MeshMapper(tensor)))
A = basis(tensor, (space = points, time = times))      # also for predictions
```

Under `INLACompat` the bases, the matrices and inlabru's fits are fmesher's
and inlabru's bit for bit. The matrices keep fmesher's stored zeros (the
zero stiffness of right angles), and R-INLA makes every stored entry of a
`generic0` model's matrix an edge of its graph, as [`Generic0`](@ref) does.
Julia's `+` leaves zeros out where R's keeps them, so add such matrices with
[`stored_sum`](@ref) to keep R-INLA's graph (and its fit's last digits).

Lattices are function spaces too: [`basis`](@ref) gives a [`Lattice2D`](@ref)'s
bilinear basis (and a [`LatticeND`](@ref)'s multilinear one) at points along
its axes, fmesher's `fm_basis` on lattices, so a lattice can map a component
([`MeshMapper`](@ref)) or be a factor of a tensor space.

## Mesh tools

fmesher's other mesh functions, bit for bit under `INLACompat`:

```julia
fine = subdivide_mesh(mesh, 2)                      # fm_subdivide: fine.mesh, fine.triangle, fine.bary
part = mesh_intersection(mesh, polygon)        # fm_mesh_intersection (planar and sphere meshes)
sub = submesh(mesh, 1:100)                     # fm_subset
parts = mesh_components(mesh)                  # fm_components: parts.vertex, parts.triangle, parts.info
mesh_contains(polygon, mesh)                   # fm_contains: the triangles whose centroids it contains
sizes = mesh_sizes(mesh)                       # fm_sizes: face areas, edge lengths, vertex areas
centroids(mesh); bounding_box(mesh)            # fm_centroids, fm_bbox
hexagon_lattice(polygon; edge_len = 0.1)       # fm_hexagon_lattice
fem = fem_matrices(mesh, 3; aniso = (γ, v))    # fm_fem: g1–g3, k1–k3, b1, va, ta, g1aniso–g3aniso
d = basis_derivatives(mesh, points)            # fm_basis(..., derivatives = TRUE): d.A, d.dx, d.dy, d.dz
B = raw_basis(sphere_mesh; type = :harmonics, n = 3)  # fm_raw_basis
Q = matern_precision(mesh, 2; range = 0.3, sigma = 1)  # fm_matern_precision
X = matern_sample(mesh, 5; range = 0.3)        # fm_matern_sample
b = barycentric_coordinates(mesh, points)      # fm_bary: b.index (triangles, 0 outside), b.where
barycentric_points(mesh, b)                    # fm_bary_loc
```

[`SpaceCollection`](@ref) is `fm_collect`: separate function spaces, such
as meshes of disjoint regions, as one space with a block-diagonal basis.
[`qcovariance`](@ref) gives covariances of projected fields from a
precision (`fm_covariance`), and [`qsample`](@ref) samples from it
(`fm_sample`). [`simplices`](@ref) (`fm_bary_simplex`) and the manifold
queries [`manifold`](@ref), [`is_manifold`](@ref), [`manifold_type`](@ref)
and [`manifold_dim`](@ref) (`fm_manifold` and its kin, with manifolds as
symbols such as `:R2`) are public but not exported:
`using IntegratedNestedLaplaceApproximation: manifold`.

## SPDE terms

```julia
spde = spde2_pcmatern(mesh; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
result = inla(@inlaformula(y ~ 1 + x + f((sx, sy), spde; name = "field")), df)
result.summary_hyperpar          # "Range for field", "Stdev for field"
result.summary_random["field"]   # the field at the mesh nodes
```

The term is indexed by coordinate columns, so the projector is built
internally. A column of node numbers instead, as in
`f(i, spde)` with `i` in `1, …, n` (data observed at the mesh's nodes),
indexes the term by node, as R-INLA's `f(i, model = spde)` does, without a
projector (a 1-D mesh's one column is its coordinate, so there a stack
indexes by node). Rows with missing responses predict the field at their
locations. Under [`INLACompat`](@ref), a model whose only other effect is
the intercept, such as `y ~ 1 + f((sx, sy), spde)`, is compiled as R-INLA
fits it, with the projector as `control_predictor`'s `A` (see below), so
that its linear predictor has R-INLA's `APredictor` rows (the data rows)
followed by its `Predictor` rows (the mesh nodes). In other formulas (with
more effects, or groups, replicates or weights) a projected term keeps the
package's own layout, for which R-INLA has no single counterpart: to fit as
an R-INLA script does, build its stack with [`INLAStack`](@ref) and pass
that as the data (see below). `prior_range = (ρ₀, p)` means `P(range < ρ₀) = p` and
`prior_sigma = (σ₀, p)` means `P(σ > σ₀) = p`, the PC priors of Fuglstad
et al. (2019). [`spde2_matern`](@ref) gives the classical
parameterisation with log τ and log κ. [`integrate_to_zero`](@ref) adds
R-INLA's integrate-to-zero constraint.

The smoothness is `ν = α - d/2`, with `α = 2` by default. `α = 1` is exact,
and other `0 < α < 2` use R-INLA's approximation of the fractional operator,
e.g. `alpha = 1.5` for an exponential covariance in 2-D
(`fractional_method = :parsimonious` or `:null`).

[`spde_result`](@ref) is R-INLA's `inla.spde2.result`. It gives the
posterior marginals of `log τ`, `log κ` and the log nominal variance and
range, computed as R-INLA computes them, and their exponentials:

```julia
res = spde_result(result, "field")
res.summary_log_range_nominal         # a DataFrame, as R's summary.log.range.nominal
mean(res.marginals_range_nominal[1])  # the nominal range √(8ν)/κ
```

R-INLA's helpers for SPDE models are here too. [`spde_precision`](@ref)
gives a model's precision at `θ` (`inla.spde.precision`), from the node
values [`spde2_theta2phi0`](@ref), [`spde2_theta2phi1`](@ref) and
[`spde2_theta2phi2`](@ref). [`spde_sample`](@ref) draws fields from it.
[`basis`](@ref) sums a projector's rows by blocks, for example
over the integration points of each area. [`spde2_matern_sd_basis`](@ref)
turns bases for a non-stationary standard deviation and range into
`spde2_matern`'s `B_tau` and `B_kappa`:

```julia
Q = spde_precision(spde, [log(0.5), 0.0])                 # the precision at θ
u = spde_sample(spde, [log(0.5), 0.0])                    # a draw of the field
x = mesh.vertices[:, 1]
b = spde2_matern_sd_basis(mesh, [zero(x) one.(x) x], [log(0.3) 1])  # log σ = θ₁ + θ₂x, log range = log 0.3 + θ₃
spde_ns = spde2_matern(mesh; B_tau = b.B_tau, B_kappa = b.B_kappa)
```

[`matern_cov`](@ref) and [`matern_cov_s2`](@ref) are R-INLA's Matérn
covariance functions, in ℝᵈ and on the sphere, also for its oscillating
models (`theta`).

[`mesh_assessment`](@ref) is R-INLA's `inla.mesh.assessment` and, with
`method = :fmesher`, fmesher's `fm_assess`: the standard deviation of a unit
Matérn field of a given range on a lattice over the mesh, and its deviation
from the local mean, which grows where the mesh is too coarse for the range.
[`mesh_query`](@ref) (`inla.mesh.query`) finds the triangles around
triangles or vertices:

```julia
a = mesh_assessment(mesh, 0.3; dims = (200, 200))   # x, y, sd, sd_dev, edge_len
a = mesh_assessment(mesh, 0.3; method = :fmesher)   # fm_assess: also sd_bound; 317 × 317 points
mesh_query(mesh; vt_neighbours = (4, 1:2)).vt_neighbours   # triangles near vertex 4
```

## Barrier models

R-INLA's barrier model ([`barrier_pcmatern`](@ref), `inla.barrier.pcmatern`;
Bakka et al., 2019) is a Matérn-like field whose range shrinks to a fraction
of itself in a set of the mesh's triangles, the barrier (an island, a
coastline), so that dependence does not cross it. Its nodes are the mesh's:

```julia
centroids = [sum(mesh.vertices[mesh.triangles[t, :], :]; dims = 1) ./ 3 for t in axes(mesh.triangles, 1)]
barrier = findall(c -> 0.45 < c[1] < 0.55 && c[2] < 0.7, centroids)                 # a wall's triangles
model = barrier_pcmatern(mesh, barrier; prior_range = (0.5, 0.5), prior_sigma = (1.0, 0.5))
result = inla(@inlaformula(y ~ 1 + f(s, model)), df)                        # s: the observations' nodes
barrier_polygon(mesh, barrier)                                               # the barrier's outline
```

The hyperparameters are `log σ` and `log r` (`Theta1` and `Theta2`, as
R-INLA's `rgeneric` model names them). [`barrier_fem`](@ref) and
[`barrier_q`](@ref) are R-INLA's `inla.barrier.fem` and `inla.barrier.q`;
under `INLACompat` all are R-INLA's bit for bit (without the INLAspacetime
package, which R-INLA uses when it is installed). In the package's test
example (Gaussian observations at 70 of the mesh's nodes, three
hyperparameters), `ExactNumerics`' "integration" marginal likelihood is 1.4
above R-INLA's. Most of that is R-INLA's design offset, which `INLACompat`
keeps (see [`log_marginal_likelihood`](@ref IntegratedNestedLaplaceApproximation.log_marginal_likelihood)):
at R-INLA's own mode and design the exact quadrature is 1.6 above R-INLA's
value. Both integrate around the same mode, though that example's posterior
of θ has a higher one, where the field interpolates the data and the
observations' precision sits at the mode of its default prior
(`log τ ≈ 9.9`).

## Stacks and predictor matrices

R-INLA's `inla.stack` workflow assembles observation and prediction blocks
into one predictor matrix ([`INLAStack`](@ref)). The `f()` terms are then
indexed by node, as in R-INLA:

```julia
idx = basis(mesh, :field)
est = INLAStack(; data = (y = df.y,), A = [basis(mesh, hcat(df.sx, df.sy)), 1],
                effects = [(; Intercept = 1, idx...), (x = df.x,)], tag = "est")
pred = INLAStack(; data = (y = missing,), A = [basis(mesh, newpoints)],
                 effects = [(; Intercept = 1, idx...)], tag = "pred")
stack = vcat(est, pred)
result = inla(@inlaformula(y ~ 0 + Intercept + x + f(field, spde)), stack)
result.summary_fitted_values[stack_index(stack, "pred").data, :]
```

[`stack_lhs`](@ref) and [`stack_rhs`](@ref) are the stack's data and effect
columns (R-INLA's `inla.stack.LHS` and `inla.stack.RHS`), which
[`stack_data`](@ref) merges.

`inla(formula, d; control_predictor = (A = A,))` is the same without a
stack: `A` maps the formula's predictor (one row per column of `A`) to the
observations. The linear predictor then has R-INLA's `APredictor` rows
followed by its `Predictor` rows.

## Groups, replicates and copies

SPDE terms take `group` (with `control_group`) and `replicate`, by
coordinates or through a stack with [`basis`](@ref) and
[`basis`](@ref):

```julia
inla(@inlaformula(y ~ 1 + f((sx, sy), spde; group = time, control_group = GroupAR1())), df)
```

`n_iid_group = k` in [`spde2_pcmatern`](@ref) or [`spde2_matern`](@ref) is
R-INLA's `n.iid.group`: `k` independent copies in one model, so that
[`integrate_to_zero`](@ref) constrains their average; its projector comes
from `basis(mesh, points; group)`.

## Other meshes and models

* [`SphereMesh`](@ref) imports fmesher meshes on the sphere
  (`SphereMesh(mesh$loc, mesh$graph$tv)`), and [`globe_mesh`](@ref)
  triangulates fmesher's globe points; SPDE terms on them take three
  coordinate columns, and [`integration_points`](@ref) integrates over them
  as fmesher does (bit for bit under `INLACompat`). [`mesh_2d`](@ref) and
  [`rcdt_2d`](@ref) build them from data as fmesher does (see Meshes,
  above): from points on a sphere (three columns), with `globe = k` points,
  or with a geocentric `crs`, which is meshed on the unit sphere, with
  `max_edge`, `offset` and `cutoff` in radians, and transformed into `crs`
  afterwards.
* [`TetrahedronMesh`](@ref) is fmesher's `fm_mesh_3d`, a tetrahedralisation
  from given vertices and tetrahedra (`TetrahedronMesh(mesh$loc,
  mesh$graph$tv)` imports an fmesher one). Its finite element matrices,
  projectors (fmesher's point location under `INLACompat`), evaluators and
  utilities are fmesher's bit for bit, and the SPDE models take it with
  `d = 3` (so `ν = α - 3/2`): R-INLA's fits of a field in space bit for bit,
  with a projector in `control_predictor` or with three coordinate columns
  (`f((x, y, z), spde)`). Neither fmesher nor the package builds
  tetrahedralisations (fmesher's `fm_delaunay_3d` calls Qhull).
* `IntervalMesh(knots; degree = 2)` gives fmesher's quadratic B-spline
  basis, on which R-INLA's Matérn models use the full mass matrix.
* [`spde3_generic`](@ref) is R-INLA's experimental `spde3` model, which adds
  a weighted quadratic form `M₃ᵀD₃M₃` to the `spde2` precision.
* A matrix `theta_prior_prec` in [`spde2_matern`](@ref) gives a joint
  multivariate normal prior ([`MvNormalPrior`](@ref)).

## In inlabru

An SPDE model maps coordinates through its mesh, so it can be used directly
as a labelled effect:

```julia
fit = inla(@inlaformula(y ~ Intercept(1) + field((sx, sy), spde)), df)
```

The same model is the basis of log-Gaussian Cox processes; see
[inlabru models](@ref).
