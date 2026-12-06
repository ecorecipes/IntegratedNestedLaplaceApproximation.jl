```@meta
CurrentModule = IntegratedNestedLaplaceApproximation
```

# Excursion sets and contour maps

Where does a field exceed a level, and how certain is a map of it? The
marginal probabilities `P(x(s) > u)` answer the question one location at a
time. Excursion sets answer it jointly (Bolin and Lindgren 2015): the
positive excursion set `E⁺` of level `u` at credibility `1 - α` is the
largest set where the field exceeds `u` *everywhere* with probability at
least `1 - α`. Contour credible regions do the same for the crossings of
`u`, and the quality measures of contour maps say how many contour levels
the uncertainty of a posterior mean supports (Bolin and Lindgren 2017). The
package ports the methods of the R package excursions (Bolin and Lindgren
2018) from the papers and the package's documentation:

| Task | excursions (R) | Julia |
|:--|:--|:--|
| Excursion sets, contour avoiding sets and credible regions of a Gaussian | `excursions` | [`excursions`](@ref) |
| The same for a fitted model (EB, QC, NI, NIQC, iNIQC) | `excursions.inla` | [`excursions(fit, name)`](@ref excursions(::AbstractRNG, ::INLAResult, ::AbstractString)) |
| Contour maps and their quality measures of a Gaussian | `contourmap` | [`contour_map`](@ref) |
| The same for a fitted model (EB, QC) | `contourmap.inla` | [`contour_map(fit, name)`](@ref contour_map(::AbstractRNG, ::INLAResult, ::AbstractString)) |
| The sets on a continuous domain (a triangulation or a lattice) | `continuous` | [`continuous_sets`](@ref) |
| Gaussian probabilities of boxes, on a sparse precision | `gaussint` | [`gaussian_probability`](@ref) |
| Marginal variances of a sparse precision | `excursions.variances` | `Vector(diag(qinv(Q)))` ([`qinv`](@ref)) |

Not ported: the Monte Carlo versions (`excursions.mc`, `contourmap.mc`),
simultaneous confidence bands (`simconf` and its versions), the contour
curves of a mean on a triangulation (`tricontour`, `tricontourmap`; Makie's
`tricontourf` draws them), `submesh.grid` (`nodes` of
[`continuous_sets`](@ref) does its work), R's `pretty` levels and the
P-optimal level types of `contourmap`, and `contourmap.colors`.

## Excursion sets of a Gaussian

[`excursions`](@ref) takes the mean and the sparse precision of a Gaussian
vector, such as a Gaussian posterior or the nodes of a GMRF:

```julia
ex = excursions(Xoshiro(1), μ, Q; u = 0, type = :above, alpha = 0.1)
ex.E          # the excursion set at credibility 0.9 (a BitVector)
ex.F          # the excursion function
ex.rho        # the marginal probabilities P(x > 0)
```

`type` is `:above` (R's `">"`), `:below` (`"<"`), `:avoiding` (`"!="`, the
contour avoiding set: jointly above `u` in one part and below it in
another) or `:contour` (`"="`, the contour credible region, the complement
of the avoiding set: it contains all crossings of `u` with probability at
least `1 - α`). The result, an [`Excursions`](@ref), has these sets and the
excursion function `F`: for each node, `1 - α` for the smallest `α` whose
set contains it, so that the set at any `α` is where `F ≥ 1 - α`. `F` is
the joint counterpart of the marginal probabilities, and is at most `rho`.
For `:contour`, `F` is the contour function, one minus the contour
avoidance function, and the credible region is where it exceeds `α`. `M` marks the avoiding
set's sides (`1` above, `0` below, `-1` elsewhere).

The sets are found in a family of candidates, the nodes taken in decreasing
order of their marginal probabilities (Bolin and Lindgren 2015, Section
3.2), and one sequential integration gives the joint probabilities of all
of them. `F_limit` (by default `alpha`) stops it once they fall below
`1 - F_limit`; `F` is `NaN` there. `nodes` analyses some nodes (R's `ind`),
integrating out the others. `method = :QC` with the marginal probabilities
`rho` of a non-Gaussian posterior moves each node's level so that the
Gaussian has them (the quantile correction).

## Excursion sets of fitted models

For a fit, [`excursions(fit, name)`](@ref excursions(::AbstractRNG, ::INLAResult, ::AbstractString))
takes a latent term, a fixed effect or the linear predictor (`"Predictor"`),
or a stack's tag. Its `method` handles the posterior's departure from a
Gaussian (Bolin and Lindgren 2015, Section 3.3), in increasing order of
accuracy and cost:

| `method` | the joint probabilities | the levels |
|:--|:--|:--|
| `:EB` | the Gaussian approximation at the configuration of highest posterior density | `u` |
| `:QC` | the same | moved to the posterior marginals' probabilities |
| `:NI` | the mixture of the Gaussian approximations over the θ configurations | `u` |
| `:NIQC` | the same | moved, for each configuration, to the posterior marginals' |
| `:iNIQC` | the same | moved, for each configuration, to its own marginals (with the VB correction) |

```julia
fit = inla(@inlaformula(y ~ 1 + f(region, BYM2(graph))), df; family = Poisson(), E = :E)
ex = excursions(fit, "Predictor"; u = 0, method = :NIQC, alpha = 0.05)     # log relative risk > 0
ex = excursions(fit, stack, "pred"; u = 0.2, u_link = true, method = :QC)  # prevalence > 0.2 at a stack's rows
```

`u_link = true` takes `u` on the scale of the data, which each predictor
row's link maps to the linear predictor; rows without data have the
identity link unless the fit gave them one (`control_predictor = (link =
1,)`, R-INLA's `control.predictor = list(link = 1)`). The paper recommends
QC for Gaussian likelihoods and NIQC for others when `α` is small.

The Gaussian approximations keep the model's linear constraints (the
sum-to-zero constraints of intrinsic models such as `RW1`, `Besag` or
`BYM2`), which the joint probabilities need. A latent term of a model
without constraints is integrated on the sparse precision; otherwise, and
for the linear predictor, the covariance of the nodes integrated is
computed from the precision's factor, which takes `O(m³)` operations for
`m` nodes and `O(m²)` per sample: thousands of nodes are slow, and
`F_limit < 1` and `nodes` keep them few.

## Contour maps

A contour map of a posterior mean with `K` levels splits the domain into
the level sets `G₀, …, G_K` between them. [`contour_map`](@ref) computes it
and how well it describes the field (Bolin and Lindgren 2017):

```julia
m = contour_map(μ, Q; n_levels = 3, measures = (:P0, :P1, :P2))
m.levels, m.G, m.map       # the levels, each node's level set, and the set's value
m.F, m.M                   # the contour map function and the contour avoiding sets at alpha
m.measures.P2              # the probability that the crossings of each set's value stay in the set
```

`P2` is the joint credibility of the map: with that probability, every
crossing of the value `u_k^e` that colours the set `G_k` lies in `G_k`.
`P1` is the looser requirement that the crossings of each level lie in the
two sets beside it, and `P0` the mean of the contour map function. Choose
the largest number of levels whose `P2` is above the credibility wanted:

```julia
K = findlast(k -> contour_map(μ, Q; n_levels = k, compute_F = false, measures = (:P2,)).measures.P2 >= 0.9, 1:6)
```

The levels are `:standard` (equally spaced within the range of the mean),
`:equalarea` (level sets of about equal size), or given with `levels`.
[`contour_map(fit, name)`](@ref contour_map(::AbstractRNG, ::INLAResult, ::AbstractString))
maps a fit's posterior means with the QC method (or the Gaussian at the
configuration of highest posterior density with EB).

## Continuous domains

The sets above are sets of nodes. When the nodes are the vertices of a
triangulation, such as an SPDE mesh, the field between them is their
piecewise linear interpolation, and [`continuous_sets`](@ref) gives the sets
on the domain itself (Bolin and Lindgren 2017, Section 3.2): it interpolates
the excursion, contour avoidance or contour map function within each
triangle and keeps the parts where it is at least `1 - α`. The default
`:log` interpolation is linear in `log F` (on target or conservative for
high credibilities); `:linear` and the conservative `:step` (each triangle's
smallest value) are the alternatives. Where a contour of the mean passes
between two nodes, the contour avoidance and contour map functions vanish,
so triangles with corners in different level sets belong to the credible
region.

```julia
ex = excursions(μ, Q; u = 0, alpha = 0.1, F_limit = 1)   # μ, Q at the vertices of `mesh`
s = continuous_sets(ex, mesh)                    # or a Lattice2D of the nodes
s.M[1]                                           # the excursion set, a Polygon
s.M[-1]                                          # the rest of the domain
s.F, s.geometry                                  # the interpolated function on the mesh split once
m = contour_map(μ, Q; n_levels = 3, alpha = 0.1, F_limit = 1)
continuous_sets(m, mesh).P0                      # P0 of the interpolated contour map function
```

The interpolation needs the function at the corners outside the sets too,
so compute it with `F_limit = 1` (or well above `α`): values not computed
count as 0, and a warning says so when they shrink the sets.

The sets are labelled as the nodes are in `M`: `1` and `0` for the sets
above and below `u`, `0` to `K` for the level sets of a contour map, `-1`
for the contour credible region (for an excursion set, its complement). For
a fit, the nodes are the rows of the stack's prediction `tag` (vertex `v`
the `v`-th row), or another order given with `nodes`.

## Gaussian probabilities

[`gaussian_probability`](@ref) is the sequential integration itself: the
probability that the Gaussian with a sparse precision lies in a box, with
the probabilities of the nested subsets of its nodes in the order given.

```julia
r = gaussian_probability(Xoshiro(1), μ, Q, μ .- 1, μ .+ 1)
r.probability, r.error     # the box's probability and its Monte Carlo standard error
```

## Plots

The results are vectors over the nodes, so the package's plots of fields
show them (with Makie loaded):

```julia
mesh(mesh; color = ex.F)                          # the excursion function on an SPDE mesh
heatmap(ev, evaluate_field(ev, ex.F))             # on a lattice (MeshEvaluator)
mesh(mesh; color = Float64.(ex.E))                # the set
lines(ex.F); lines!(ex.rho)                       # along a time series
s = continuous_sets(ex, mesh)
mesh(s.geometry; color = s.F)                     # the interpolated excursion function
poly!(s.M[1]; color = (:red, 0.5))                # the excursion set on the domain
```

## Computation

Bolin and Lindgren (2015, Section 3.1) write the probability of a box for
a Gaussian Markov random field as a sequence of one-dimensional integrals:
with the Cholesky factor `L` of the precision, each node given the later
ones is Gaussian, with mean and variance from `L`'s column. The integrals
are estimated by sequential importance sampling: each node is drawn from
its conditional truncated to its limits, and each sample's weight is the
product of the truncated probabilities. The average weight after the `k`th
node is the probability of the first `k` nodes' limits, so one pass gives
the whole excursion function. The nodes integrated come last in the
precision's elimination order, in reverse, after the others in a
fill-reducing order of their own, so that the factor's trailing block is
the factor of their marginal precision. Where the covariance of the nodes
is computed instead (constraints, the linear predictor), its Cholesky
factor gives the conditionals in the same way, and nodes that the
constraints determine are point masses.

The estimates carry Monte Carlo errors (`F_error`, about
`1/sqrt(n_iter)` relative). The samples run in batches on threads, each
batch with its own generator seeded from the one given, so a seed gives the
same result whatever the number of threads.

## Differences from the R package

The R package's results agree with the package's within Monte Carlo error
(`test/excursions/test_excursions.jl` compares them on the examples of its
paper and documentation, `test/reference/R/excursions.R`), but for these
differences, found on excursions 2.5.11 (CRAN) with R-INLA 26.11.21. Where
R departs from the papers, the package follows the papers.

* nodes of equal marginal probability join the family together here (their
  `F` is the same), and one at a time in R;
* with `F.limit < 1`, R integrates the nodes surely in the set in another
  order, so their `F` is not the family's;
* for `type = "="`, R's `E` is the contour avoiding set, here the credible
  region;
* `excursions.inla` integrates each configuration's precision without the
  model's linear constraints, so that for a term with a sum-to-zero
  constraint its excursion functions are about one half; here the
  constraints are kept;
* `excursions.inla`'s EB orders the nodes by the posterior marginals, here
  (as the paper defines EB) by the Gaussian's; and its QC and NIQC move
  the levels by marginal variances that, for predictor rows with a
  covariate, are not the Gaussian approximation's (up to half as large
  again in its documentation's example; fixed in R's development
  version);
* `excursions.inla`'s iNIQC gives values far below NI's (most near zero)
  with R-INLA's compact mode; here, for a Gaussian likelihood, it equals
  NI;
* `contourmap` lowers the bottom level set's lower level to the minimum of
  the mean when that is lower than the papers' `2u₁ - u₂`, which changes
  `u₀^e` and `P2`; here the papers' definition holds;
* `contourmap.inla` maps the Gaussian's mean with QC too, where its
  documentation says INLA's posterior mean, as here; and when `P0` is
  requested with `P1` and `P2`, those two are missing (EB) or equal (QC);
* `excursions` with `method = "QC"` returns the Gaussian's marginal
  probabilities as `rho`, here the given ones, which order the nodes;
* nodes outside `ind` have `F = 0` in R and `NaN` here, and the values of
  `contourmap`'s map 0 in R and `NaN` here;
* `gaussint`'s nested probabilities `Pv[i]` are for the nodes `i:n`, which
  [`gaussian_probability`](@ref) gives with `order = n:-1:1`;
* `continuous` integrates the log interpolation for `P0` approximately,
  more accurately with more `subdivisions`; [`continuous_sets`](@ref)
  integrates it exactly. Its sets, its interpolated function and its other
  `P0`s are R's to rounding;
* `continuous` builds the triangulation of a lattice with fmesher, which
  splits square cells along either diagonal; here each cell is split along
  the same diagonal. And `continuous` fails for a lattice given as
  `list(x, y)` (excursions 2.5.11);
* both take values of `F` that were not computed as 0, but `continuous`
  warns only when `alpha > F.limit`; [`continuous_sets`](@ref) also warns
  when such values are next to the sets of the log or linear
  interpolation, which they shrink.

## References

* Bolin, D. and Lindgren, F. (2015). Excursion and contour uncertainty
  regions for latent Gaussian models. *Journal of the Royal Statistical
  Society, Series B* 77(1), 85–106.
* Bolin, D. and Lindgren, F. (2017). Quantifying the uncertainty of contour
  maps. *Journal of Computational and Graphical Statistics* 26(3), 513–524.
* Bolin, D. and Lindgren, F. (2018). Calculating probabilistic excursion
  sets and related quantities using excursions. *Journal of Statistical
  Software* 86(5), 1–20.
* Rue, H. and Held, L. (2005). *Gaussian Markov Random Fields: Theory and
  Applications.* Chapman & Hall/CRC.
