```@meta
CurrentModule = IntegratedNestedLaplaceApproximation
```

# R-INLA coverage

This page compares R-INLA's R interface, version 26.11.21 (the version of
the parity goldens), with the package. It covers every function the R
package exports, every entry of its `control.*` lists, the arguments of
`inla()` and `f()`, and R-INLA's prior names. Classic mode
(`inla.mode = "classic"`, with its simplified and full Laplace strategies)
is out of scope ([Design notes](@ref), "Scope"), so options that only classic mode reads count
as not applicable. Likelihood and link names are covered in
[Porting from R-INLA](@ref) and [Family parity with R-INLA](@ref), and
inlabru's and fmesher's interfaces in [inlabru and fmesher coverage](@ref).

Each entry has one of these statuses:
* **covered**: the package does it, under the Julia name given;
* **partly**: the package does some of it, only at R's default, or only
  through a lower-level function; the note says which;
* **missing**: not in the package, with a priority of **high**, **medium** or
  **low**;
* **n/a**: not applicable. This covers R plumbing (binaries, options,
  files, R classes, graphics), anything deprecated or unused in R-INLA, and
  anything only classic mode uses.

"Internal" means the package computes it, but doesn't export it.

## Summary

Counts are by name: a row that lists four functions counts four.

| R-INLA | Total | Covered | Partly | Missing | n/a | Control lists |
|:--|--:|--:|--:|--:|--:|--:|
| Exported functions | 375 | 211 | 0 | 0 | 141 | 23 |
| `control.*` entries | 217 | 165 | 0 | 0 | 52 |  |
| `inla()` arguments | 41 | 16 | 0 | 0 | 11 | 14 |
| `f()` arguments | 58 | 49 | 0 | 0 | 9 |  |
| Prior names | 48 | 47 | 0 | 0 | 1 |  |

The control-list constructors among the exported functions, and the
`control.*` arguments of `inla()`, are classified entry by entry under
[Control lists](@ref).

The package covers compact-mode fitting as R-INLA does it:
* formulas and `f()` terms, with groups, replicates, copies, constraints
  and user-defined models;
* every criterion of `control.compute`;
* the integration designs and `control.mode`;
* both VB corrections, with all their options;
* the functions for marginals, sampling, linear combinations and stacks;
* the SPDE models and fmesher's main meshes.

Nothing is missing: [Gaps by priority](@ref) lists the gaps there were,
all closed. `control.inla`'s options are `inla`'s `control_inla`. The
package has its own threading and solvers, and no graphics, so R's options
for those are not applicable.

## Functions

### Fitting and results

| R-INLA | Status | Julia, or why not |
|:--|:--|:--|
| `inla` | covered | `inla` |
| `f` | covered | `f(...)` terms of `@inlaformula` (see [Arguments of f](@ref)) |
| `inla.dryrun` | covered | `compile` builds the model without fitting it (`ntheta`, `theta_names`, `initial_theta`) |
| `inla.rerun` | covered | `refit`: from the fit's mode with R's tighter settings (its search directions, the plain strategy, `h/5`, `tolerance/100`), R-INLA's rerun bit for bit |
| `inla.cpo` | covered | `refit_cpo`: refits without the observations whose CPO failed (or all, or chosen ones), from the fit's mode; R-INLA's own changes nothing in compact mode (a bug) |
| `inla.hyperpar` | n/a | classic mode only, and deprecated: in compact mode it warns and returns the fit unchanged |
| `inla.group.cv` | covered | `gcpo = GCPOOptions(...)` of `inla`, or `model_gcpo` |
| `inla.merge` | covered | `MergedFits(fits; prob)`: R-INLA's summaries, CPO and PO bit for bit; its marginals are the exact mixtures, which R-INLA interpolates on a new grid |
| `inla.priors.used` | covered | `priors_used(fit)`, a table of the free hyperparameters' and the fixed effects' priors (R-INLA also lists the group hyperparameter of every ungrouped term) |
| `inla.scopy.summary` | covered | `scopy_summary(fit, name; by, range)`, R-INLA's bit for bit under `INLACompat` |
| `inla.nmix.lambda.fitted` | covered | `nmix_lambda_fitted([rng], fit, n; return_posteriors, scale)`, without R-INLA's mode of the rounded draws |
| `inla.knmodels`, `inla.knmodels.sample` | covered | `knmodels`, `knmodels_sample`: the ten interaction types, R-INLA's fits bit for bit; its unread `diagonal`, its single option passed to `f()` and its repeated names of the 2d and 3d linear combinations fixed |
| `inla.compare.results` | n/a | compares a fit with MCMC output |
| `inla.collect.results`, `inla.load`, `inla.run.many` | n/a | read the `inla` program's output, source files, and run batches for INLAjoint |

### Marginals

| R-INLA | Status | Julia, or why not |
|:--|:--|:--|
| `inla.dmarginal` | covered | `pdf` |
| `inla.pmarginal` | covered | `cdf` |
| `inla.qmarginal` | covered | `quantile` |
| `inla.rmarginal` | covered | `rand` |
| `inla.emarginal` | covered | `expectation` |
| `inla.hpdmarginal` | covered | `hpd_interval` |
| `inla.mmarginal` | covered | `mode` |
| `inla.smarginal` | covered | `smoothed_density` |
| `inla.tmarginal` | covered | `transform_marginal` |
| `inla.zmarginal` | covered | `summarise`, `tabulated_summary` |
| `inla.is.marginal` | n/a | marginals are `TabulatedMarginal` or `PosteriorMarginal` values |
| `inla.rjmarginal`, `inla.rjmarginal.eval`, `inla.tjmarginal`, `inla.1djmarginal` | covered | `rand`, `joint_marginal_eval`, `transform_marginal`, `joint_marginal_densities`, of `inla`'s `selection` (a `JointMarginal`, whose `summary()` is `summarise`) |

### Sampling

| R-INLA | Status | Julia, or why not |
|:--|:--|:--|
| `inla.posterior.sample` | covered | `posterior_sample` (`use.improved.mean` is `improved_mean`; `skew.corr` changes nothing in compact mode, whose configurations R stores without skewness; select by indexing the samples) |
| `inla.posterior.sample.eval` | covered | `generate` and `predict` evaluate expressions of the effects over samples, and `PosteriorSamples` are indexed by name |
| `inla.hyperpar.sample` | covered | `hyperparameter_sample` (`internal`, `improve_marginals`) |
| `inla.iidkd.sample` | covered | `iidkd_sample([rng], fit, name, n; return_cov)` |

### Linear combinations

| R-INLA | Status | Julia, or why not |
|:--|:--|:--|
| `inla.make.lincomb`, `inla.make.lincombs` | covered | `LinearCombinations`, one combination per row of weights |

### Data and responses

| R-INLA | Status | Julia, or why not |
|:--|:--|:--|
| `inla.surv` | covered | `SurvivalTime` |
| `inla.mdata` | covered | `mdata`, `MData` |
| `as.inla.surv`, `is.inla.surv`, `as.inla.mdata`, `is.inla.mdata` | n/a | R class tests and coercions |
| `inla.agaussian` | covered | the `AGaussian` family, and `agaussian(y, s)`, its summary statistics (ȳ, v, ldet, m, n) in R's arithmetic |
| `inla.coxph` | covered | `coxph_expansion` (the data expansion) and `family = CoxPH(...)` |
| `inla.group`, `inla.idx` | covered | `bin_covariate` (`method = :cut` or `:quantile`, `idx_only`; R's bins and medians bit for bit), also in formulas, `f(bin_covariate(x; n = 20), RW2())`; `node_index` |
| `inla.cut` | covered | `conflict_pvalues`: node-splitting conflict p-values by group (Ferkingstad, Held and Rue, 2017), from refits without the group and of the group alone with the first refit's θ posterior as prior; R-INLA's degrees of freedom are wrong for precise predictors (fixed) |
| `inla.stack`, `inla.stack.sum` | covered | `INLAStack(; data, A, effects, tag)` |
| `inla.stack.join`, `inla.stack.mexpand` | covered | `vcat(stacks...)`, which also builds the response matrix of several likelihoods |
| `inla.stack.A` | covered | the stack's field, `stack.A` |
| `inla.stack.data` | covered | `stack_data` |
| `inla.stack.index` | covered | `stack_index` |
| `inla.stack.compress` | covered | `stack_compress` |
| `inla.stack.remove.unused` | covered | `stack_remove_unused` |
| `inla.stack.LHS`, `inla.stack.RHS` | covered | `stack_lhs`, `stack_rhs`: the data and the effect columns (`stack_data` merges them) |
| `inla.stack.response` | n/a | R's `responses` list holds the `inla.surv` and `inla.mdata` objects that its data lists cannot; a stack's data columns hold `SurvivalTime`s and `mdata` directly |
| `inla.rbind.data.frames` | n/a | an R data-frame utility |

### Model definitions

| R-INLA | Status | Julia, or why not |
|:--|:--|:--|
| `inla.rgeneric.define`, `inla.cgeneric.define` | covered | `UserLatent`, with Julia functions in place of R code or compiled C |
| `inla.rgeneric.q`, `inla.cgeneric.q` | n/a | `UserLatent`'s functions are Julia functions, callable directly |
| `inla.rgeneric.wrapper`, `inla.rgeneric.ar1.model`, `inla.rgeneric.ar1.model.opt`, `inla.rgeneric.iid.model` | n/a | R's internal wrapper and example models (`AR1()` and `IID()` are built in) |
| `inla.cloglike.define` | covered | `UserLikelihood` |
| `inla.jp.define` | covered | the function itself, `control_expert = (jp = f,)` (see `jp` below) |
| `inla.rprior.define` | covered | `UserPrior` |
| `inla.scopy.define` | covered | `SCopy` |
| `inla.scale.model`, `inla.scale.model.internal` | covered | `scale_model`, `scale_model_internal` (exact under `ExactNumerics`, R-INLA's bit for bit under `INLACompat`) |
| `inla.fgn` | covered | `fgn`: the coefficients of FGN's mixture of AR(1)s and its autocorrelations, R-INLA's bit for bit under `INLACompat` |
| `inla.ar.pacf2phi`, `inla.ar.phi2pacf`, `inla.ar.pacf2acf`, `inla.ar.phi2acf` | covered | `ar_pacf2phi`, `ar_phi2pacf`, `ar_pacf2acf`, `ar_phi2acf`: R-INLA's bit for bit (its `solve` as reference LAPACK's `dgesv`) |
| `inla.matern.cov` | covered | `matern_cov` (R's bit for bit under `INLACompat`), with the oscillating models (`theta`, `norm_corr`) |
| `inla.matern.cov.s2` | covered | `matern_cov_s2` (R's bit for bit under `INLACompat`) |
| `inla.barrier.fem`, `inla.barrier.pcmatern`, `inla.barrier.polygon`, `inla.barrier.q` | covered | `barrier_fem`, `barrier_pcmatern`, `barrier_polygon` (the outline as coordinate rings), `barrier_q`: R-INLA's bit for bit (its rgeneric model, without INLAspacetime) |

### PC priors

The package has each of these priors as a type for a hyperparameter, with its log density on the internal scale (`logdensity`). `UserScale(prior)` is the prior's law on the user scale, a Distributions.jl distribution whose `pdf`, `cdf`, `quantile` and `rand` are R's `d`, `p`, `q` and `r` functions. The package computes them exactly, where R interpolates several from tables; `test/latent/test_pc_prior_functions.jl` compares them with R's. The priors that no R-INLA model takes (the von Mises concentration's, the multivariate ones and the correlation matrices') are Distributions.jl distributions themselves.

| R-INLA | Status | Julia, or why not |
|:--|:--|:--|
| `inla.pc.dprec`, `inla.pc.pprec`, `inla.pc.qprec`, `inla.pc.rprec` | covered | `UserScale(PCPrecision(u, α))` |
| `inla.pc.dcor0`, `inla.pc.pcor0`, `inla.pc.qcor0`, `inla.pc.rcor0` | covered | `UserScale(PCCorrelation0(u, α))` |
| `inla.pc.dcor1`, `inla.pc.pcor1`, `inla.pc.qcor1`, `inla.pc.rcor1` | covered | `UserScale(PCCorrelation1(u, α))` |
| `inla.pc.dalphaw`, `inla.pc.palphaw`, `inla.pc.qalphaw`, `inla.pc.ralphaw` | covered | `UserScale(PCAlphaW(λ))` |
| `inla.pc.dgamma`, `inla.pc.pgamma`, `inla.pc.qgamma`, `inla.pc.rgamma` | covered | `UserScale(PCGamma(λ))` |
| `inla.pc.dgammacount`, `inla.pc.pgammacount`, `inla.pc.qgammacount`, `inla.pc.rgammacount` | covered | `UserScale(PCGammaCount(λ))` |
| `inla.pc.dgevtail`, `inla.pc.pgevtail`, `inla.pc.qgevtail`, `inla.pc.rgevtail` | covered | `UserScale(PCGevTail(λ, 0, 1))` |
| `inla.pc.dsn`, `inla.pc.psn`, `inla.pc.qsn`, `inla.pc.rsn` | covered | `UserScale(PCSkewNormal(λ))`; R's functions are wrong for skewness below −0.013, where their table uses a Taylor series for every shape |
| `inla.pc.ddof` | covered | `UserScale(PCDof(u, α))` |
| `inla.prw2.drange`, `inla.prw2.prange`, `inla.prw2.qrange`, `inla.prw2.rrange` | covered | `UserScale(pc_prw2_range(range0, α, h))` |
| `inla.pc.dvm0`, `inla.pc.pvm0`, `inla.pc.qvm0`, `inla.pc.rvm0`, `inla.pc.dvminf`, `inla.pc.pvminf`, `inla.pc.qvminf`, `inla.pc.rvminf` | covered | `PCVonMises0(λ)`, `PCVonMisesInf(λ)` (or `(u, α)`), with exact quantiles where R interpolates a spline |
| `inla.pc.ar.dpacf`, `inla.pc.ar.rpacf` | covered | `PCPacf(p, λ)` |
| `inla.pc.cormat.dtheta`, `inla.pc.cormat.rtheta`, `inla.pc.cormat.theta2R`, `inla.pc.cormat.R2theta` | covered | `PCCorrelationAngles(p, λ)`, `correlation_from_angles(θ)`, `angles_from_correlation(R)` |
| `inla.pc.cormat.R2r`, `inla.pc.cormat.r2R`, `inla.pc.cormat.r2theta`, `inla.pc.cormat.theta2r`, `inla.pc.cormat.dim2p`, `inla.pc.cormat.p2dim` | covered | the lower triangle of `R` by columns, `R[i, j]` for `j < i`, with the functions above; `p(p - 1)/2` |
| `inla.pc.cormat.permute` | n/a | a random reordering of the correlations, a testing aid whose result need not be a correlation matrix |
| `inla.pc.multvar.h.default`, `inla.pc.multvar.simplex.d`, `inla.pc.multvar.simplex.r`, `inla.pc.multvar.sphere.d`, `inla.pc.multvar.sphere.r` | covered | `pc_default_distance`, `PCSimplex(λ, b)`, `PCSphere(λ, H)`, with any `distance`; R-INLA 26.11.21's `sphere.d` fails for a diagonal `H` given as a vector |

### Links

| R-INLA | Status | Julia, or why not |
|:--|:--|:--|
| `inla.link.cauchit`, `inla.link.invcauchit`, `inla.link.ccloglog`, `inla.link.invccloglog`, `inla.link.cgevit`, `inla.link.invcgevit`, `inla.link.cloglog`, `inla.link.invcloglog`, `inla.link.gevit`, `inla.link.invgevit`, `inla.link.identity`, `inla.link.invidentity`, `inla.link.inverse`, `inla.link.invinverse`, `inla.link.log`, `inla.link.invlog`, `inla.link.logit`, `inla.link.invlogit`, `inla.link.loglog`, `inla.link.invloglog`, `inla.link.neglog`, `inla.link.invneglog`, `inla.link.probit`, `inla.link.invprobit`, `inla.link.robit`, `inla.link.invrobit`, `inla.link.sn`, `inla.link.invsn` | covered | `linkfun` and `linkinv` of the link types (`CauchitLink`, `ProbitLink`, `RobitLink`, ...), which carry the links' parameters |
| `inla.link.invqpoisson` | covered | `link_invqpoisson`, R-INLA's bit for bit under `INLACompat` |
| `inla.link.tan`, `inla.link.invtan`, `inla.link.tan.pi`, `inla.link.invtan.pi` | n/a | R functions with no link in the `inla` program |
| `inla.link.invalid`, `inla.link.invinvalid` | n/a | R's placeholder for an invalid link |

### Sparse matrices and GMRFs

| R-INLA | Status | Julia, or why not |
|:--|:--|:--|
| `inla.qinv` | covered | `qinv` (`constr`, R-INLA's TAUCS computation under `INLACompat`) |
| `inla.qsolve` | covered | `qsolve` (`method` `:solve`, `:forward`, `:backward`; `reordering`) |
| `inla.qsample` | covered | `qsample` (`b`, `mu`, `constr`, `sample`, `logdens`; `rng` for R's `seed`, whose random numbers it cannot reproduce) |
| `inla.qreordering` | covered | `qreordering`: R-INLA's `metis` (also `auto` and `default`), `identity` and `reverseidentity`; the other reorderings (`band`, `amd`, `genmmd`, ...) are not ported |
| `inla.reorderings` | n/a | R's list of the names of reorderings (see `qreordering`) |
| `inla.as.sparse`, `inla.as.dgTMatrix`, `inla.dBind`, `inla.row.kron` | n/a | R `Matrix` utilities: SparseArrays' `sparse` and `blockdiag`; a row-wise Kronecker product is a one-liner (`KroneckerMapper` in inlabru models) |
| `inla.spy` | n/a | a plot |

### Graphs and lattices

| R-INLA | Status | Julia, or why not |
|:--|:--|:--|
| `inla.read.graph`, `inla.write.graph`, `inla.debug.graph` | covered | `read_graph` (as neighbour lists), `write_graph` (the file first) and `debug_graph`: R-INLA's ASCII and binary graph files, byte for byte; a graph file names a graph wherever a graph is taken |
| `inla.graph2matrix`, `inla.matrix2graph` | n/a | graphs are adjacency matrices or neighbour lists |
| `inla.geobugs2inla` | covered | `geobugs2inla`: GeoBUGS's adjacency data (`adj`, `num`) to an ASCII graph file, byte for byte |
| `inla.lattice2node`, `inla.lattice2node.mapping`, `inla.node2lattice`, `inla.node2lattice.mapping`, `inla.matrix2vector`, `inla.vector2matrix` | n/a | Julia's `LinearIndices`, `vec` and `reshape`: lattice models number their nodes column-major, as R-INLA does |
| `inla.extract.el` | n/a | an R list utility |

### SPDE models

| R-INLA | Status | Julia, or why not |
|:--|:--|:--|
| `inla.spde2.matern` | covered | `spde2_matern` |
| `inla.spde2.pcmatern` | covered | `spde2_pcmatern` |
| `inla.spde2.generic` | covered | `SPDE2(mesh, M, B, hyperparameters)` |
| `inla.spde.make.A` | covered | `basis(mesh, points; group, replicate, ngroup, nrep, weights, block, n_block, block_rescale)`, R-INLA's bit for bit |
| `inla.spde.make.index` | covered | `basis(mesh, name; ngroup, nrep)` |
| `inla.spde.result`, `inla.spde2.result` | covered | `spde_result` |
| `inla.spde.precision`, `inla.spde2.precision` | covered | `spde_precision` (spde2 and spde3 models), R-INLA's bit for bit under `INLACompat` |
| `inla.spde2.theta2phi0`, `inla.spde2.theta2phi1`, `inla.spde2.theta2phi2` | covered | `spde2_theta2phi0`, `spde2_theta2phi1`, `spde2_theta2phi2` |
| `inla.spde.make.block.A` | covered | `basis(A; block, n_block, weights, block_rescale)`, R-INLA's bit for bit |
| `inla.spde.sample` | covered | `spde_sample` (`qsample` of `spde_precision`, as R-INLA, which deprecates it, recommends) |
| `inla.spde2.matern.sd.basis` | covered | `spde2_matern_sd_basis`, R-INLA's bit for bit under `INLACompat` |
| `inla.spde.models`, `inla.spde1.models`, `inla.spde2.models` | n/a | R's lists of models |
| `inla.spde1.create`, `inla.spde1.imatern`, `inla.spde1.matern`, `inla.spde1.matern.osc`, `inla.spde1.precision`, `inla.spde1.result` | n/a | R-INLA's old SPDE format, kept for backward compatibility |
| `param2.matern.orig` | n/a | the parameterisation helper behind `inla.spde2.matern` |

### Meshes

R-INLA's mesh functions have been deprecated since 23.08.18 in favour of fmesher's (`fm_*`), which the package follows; [inlabru and fmesher coverage](@ref) classifies fmesher's own.

| R-INLA | Status | Julia, or why not |
|:--|:--|:--|
| `inla.mesh.2d`, `inla.mesh.create`, `inla.mesh.create.helper` | covered | `mesh_2d` (fmesher's `fm_mesh_2d_inla`) and `rcdt_2d` (`fm_rcdt_2d_inla`), fmesher's triangulations bit for bit under `INLACompat`; `TriangleMesh` for a given triangulation |
| `inla.mesh.1d` | covered | `IntervalMesh` |
| `inla.mesh.1d.A`, `inla.mesh.1d.bary` | covered | `basis` |
| `inla.mesh.fem`, `inla.mesh.1d.fem` | covered | `fem_matrices` |
| `inla.mesh.segment` | covered | `Polygon`, `Polyline` |
| `inla.mesh.projector`, `inla.mesh.project` | covered | `MeshEvaluator` and `evaluate_field` (fmesher's `fm_evaluator` and `fm_evaluate`, which they wrap): on a lattice over the mesh or at points |
| `inla.mesh.deriv` | covered | `basis_derivatives` (fmesher's `fm_basis(..., derivatives = TRUE)`, which it wraps) |
| `inla.diameter` | covered | `diameter` of a point set, a mesh or a lattice (fmesher's `fm_diameter`), public but not exported (Graphs.jl exports the name) |
| `inla.nonconvex.hull`, `inla.nonconvex.hull.basic` | covered | `nonconvex_hull`, `nonconvex_hulls` (fmesher's `fm_nonconvex_hull` and `fm_extensions`) |
| `inla.mesh.basis` | covered | `raw_basis` (fmesher's `fm_raw_basis`, which it wraps): B-splines and spherical harmonics |
| `inla.mesh.boundary`, `inla.mesh.interior` | covered | the mesh's `segments.boundary` and `segments.interior` (fmesher's `fm_segm(mesh, boundary)`); `split_segments` takes groups out, as their `grp` should (fmesher ignores it) |
| `extract.groups` | covered | `split_segments(segments; groups)`; R-INLA's `extract.groups` now gives every segment the first group's label instead (its replacement, `fm_segm(segm, grp = groups)`, relabels rather than extracts) |
| `inla.mesh.components` | covered | `mesh_components` (fmesher's `fm_components`) |
| `inla.mesh.lattice` | covered | `Lattice2D` (fmesher's `fm_lattice_2d`) |
| `inla.mesh.map`, `inla.mesh.map.lim` | covered | `mesh_2d_map` and the public `map_limits` (fmesher's `fm_mesh_2d_map` and `fm_mesh_2d_map_lim`) |
| `inla.simplify.curve`, `inla.contour.segment` | covered | the public `simplify_curve` and `contour_segments` (fmesher's `fm_simplify_helper` and `fm_segm_contour_helper`) |
| `inla.mesh.query` | covered | `mesh_query`: R-INLA's neighbourhoods of triangles and vertices |
| `inla.mesh.assessment` | covered | `mesh_assessment`, a `DataFrame` where R returns an `sp` object; R-INLA's bit for bit under `INLACompat` |
| `inla.delaunay` | covered | `delaunay_2d` (fmesher's `fm_delaunay_2d`, which it wraps): R's `chull` for the boundary, then `rcdt_2d` without refinement; fmesher's mesh bit for bit under `INLACompat` |
| `as.inla.mesh.segment`, `inla.sp2segment`, `inla.over_sp_mesh` | n/a | R's `sp` classes |
| `meshbuilder` | n/a | a Shiny application |
| `inla.fmesher.smorg` | n/a | R's interface to the fmesher program |

### Coordinate reference systems

| R-INLA | Status | Julia, or why not |
|:--|:--|:--|
| `inla.CRS`, `inla.CRSargs`, `inla.as.CRS.list`, `inla.as.CRSargs.list`, `inla.as.list.CRS`, `inla.as.list.CRSargs`, `inla.as.wkt.wkt_tree`, `inla.as.wkt_tree.wkt`, `inla.crs_get_ellipsoid_radius`, `inla.crs_get_lengthunit`, `inla.crs_get_wkt`, `inla.crs_is_geocent`, `inla.crs_set_ellipsoid_radius`, `inla.crs_set_lengthunit`, `inla.has_PROJ6`, `inla.identical.CRS`, `inla.spTransform`, `inla.sp_get_crs`, `inla.wkt_get_ellipsoid_radius`, `inla.wkt_get_lengthunit`, `inla.wkt_is_geocent`, `inla.wkt_predef`, `inla.wkt_set_ellipsoid_radius`, `inla.wkt_set_lengthunit`, `inla.wkt_tree_get_item`, `inla.wkt_tree_set_item`, `inla.wkt_unit_params` | n/a | coordinate reference systems, deprecated in R-INLA for fmesher's and sf's; the package takes plain coordinates (`SphereMesh` and `globe_points` on the sphere) |

### Control-list constructors

| R-INLA | Status | Julia, or why not |
|:--|:--|:--|
| `control.bgev`, `control.compute`, `control.expert`, `control.family`, `control.fixed`, `control.gcpo`, `control.group`, `control.hazard`, `control.inla`, `control.lincomb`, `control.link`, `control.lp.scale`, `control.mix`, `control.mode`, `control.numa`, `control.pom`, `control.predictor`, `control.scopy`, `control.sem`, `control.stiles`, `control.taucs`, `control.update`, `control.vb` | control list | classified entry by entry in [Control lists](@ref) |
| `inla.set.control.bgev.default`, `inla.set.control.compute.default`, `inla.set.control.expert.default`, `inla.set.control.family.default`, `inla.set.control.fixed.default`, `inla.set.control.gcpo.default`, `inla.set.control.group.default`, `inla.set.control.hazard.default`, `inla.set.control.inla.default`, `inla.set.control.lincomb.default`, `inla.set.control.link.default`, `inla.set.control.lp.scale.default`, `inla.set.control.mix.default`, `inla.set.control.mode.default`, `inla.set.control.pom.default`, `inla.set.control.predictor.default`, `inla.set.control.scopy.default`, `inla.set.control.sem.default`, `inla.set.control.stiles.default`, `inla.set.control.taucs.default`, `inla.set.control.update.default`, `inla.set.control.vb.default` | n/a | R's defaults of the control lists |
| `ctrl_check`, `ctrl_class`, `ctrl_default`, `ctrl_object`, `ctrl_type`, `ctrl_update` | n/a | R's control-list plumbing |

### Installation, options and output

| R-INLA | Status | Julia, or why not |
|:--|:--|:--|
| `INLA`, `inla.binary.install`, `inla.binary.path`, `inla.upgrade`, `inla.update`, `inla.prune`, `inla.pin`, `inla.unpin`, `inla.version`, `inla.changelog`, `inla.doc`, `inla.external.lib`, `inla.remote`, `inla.ssh.copy.id`, `inla.tempdir`, `inla.getOption`, `inla.setOption`, `local_inla_options`, `inla.get.inlaEnv`, `inla.models`, `inla.list.models` | n/a | R package plumbing: binaries, options, documentation and model registries (the package's docstrings and `rinla_family` play the last part) |
| `inla.stiles.graph2mtx`, `inla.stiles.install`, `inla.stiles.mtx2graph`, `inla.stiles.releases`, `inla.stiles.spy.graph`, `inla.stiles.spy.mtx`, `inla.stiles.status` | n/a | the sTiles solver |
| `inla.generate.colors`, `inla.dev.new`, `inla.ks.plot` | n/a | graphics |

R-INLA's S3 methods are:
* `summary` and `print`, for fits, marginals, meshes, graphs and stacks
  (here, the `show` methods of the corresponding types);
* `merge`, which is `inla.merge` (`MergedFits`);
* `plot`, for fits, marginals, meshes, graphs and survival data (n/a: the
  package has no graphics).

## Control lists

### `control.compute`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `dic`, `cpo`, `po`, `waic`, `residuals` | covered | the `inla` keywords of the same names |
| `control.gcpo` | covered | `gcpo = GCPOOptions(...)` |
| `hyperpar`, `mlik`, `return.marginals`, `return.marginals.predictor` | covered | always computed (the marginals when indexed) |
| `config` | covered | always kept (`fit.theta.configurations`, `fit.latent.configurations`), and used by `posterior_sample` |
| `q`, `graph` | covered | `latent_graph(fit)`: the graph of the latent field's posterior precision (R's `graph`, an adjacency matrix here); with its diagonal, the pattern that `q`'s image draws (R's reordered matrix and Cholesky factor are classic mode's) |
| `smtp` | n/a | the sparse solver: `INLACompat` reproduces TAUCS (`smtp = "taucs"`) |
| `openmp.strategy`, `internal.opt`, `save.memory` | n/a | performance options (`INLACompat` assumes `internal.opt = FALSE`) |

### `control.inla`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `int.strategy` | covered | `design`: `GridDesign()` (`auto`, `grid`), `CCDDesign()`, `EmpiricalBayes()` (`eb`), `UserDesign` (`user`, `user.std`, `user.expert`) |
| `int.design` | covered | `UserDesign(design)` |
| `cmin` | covered | `cmin`, also in `control_inla`; `Inf` is R-INLA's adaptive step of the likelihoods' finite differences under `INLACompat`. R-INLA's macOS build takes it for the default `-Inf` too (Apple's `isinf` is 1 for `-Inf`), a portability bug; its Linux build does not, nor does the package. Without a bound, a Newton step whose precision is not positive definite bounds the curvature at 0 and is halved until it goes uphill, as R-INLA with the fixes does (`fix/125-unbounded-curvature-newton-abort`; R-INLA aborts) |
| `control.vb` | covered | `vb` |
| `optimiser` | covered | R's one optimiser (`default` and `gsl` are the same), ported as `INLAOptimizer`; R-INLA's line searches take a concave robust fit's maximum as their step, a bug the package fixes (fix/120-robust-line-minimum-concave) |
| `print.joint.hyper` | covered | the configurations, `fit.theta.configurations` |
| `lincomb.derived.correlation.matrix` | covered | the fit's `lincomb_derived_correlation_matrix` and `lincomb_derived_covariance_matrix` |
| `h`, `tolerance`, `tolerance.f`, `tolerance.g`, `tolerance.x`, `restart`, `optimise.strategy`, `use.directions`, `num.gradient`, `num.hessian`, `force.diagonal`, `stupid.search`, `stupid.search.max.iter`, `stupid.search.factor` | covered | `control_inla` of `inla` (see [`ControlINLA`](@ref IntegratedNestedLaplaceApproximation.ControlINLA)), R-INLA's fits bit for bit under `INLACompat`; R-INLA's stupid search counts its attempts only once (its step grows once, and `stupid.search.max.iter` has no effect unless at most 1), a bug the package fixes |
| `tolerance.step`, `step.factor`, `stencil`, `step.len`, `b.strategy`, `compute.initial.values` | covered | `control_inla`, R-INLA's Newton iterations under `INLACompat`; R-INLA's writer turns stencils other than 5 and 7 (`inla.rerun`'s 9) into 5, as `control_inla` does |
| `dz`, `interpolator`, `hessian.correct.skewness.only`, `cpo.diff` | covered | `control_inla`, also under `ExactNumerics`; all R-INLA's interpolators: `auto`, `ccd`, `gridsum`, `gaussian`, and the numerical `ccdintegrate`, `nearest`, `linear`, `quadratic` and `weighted.distance` (R-INLA's bit for bit under `INLACompat`, with its cubature from INLACompatGPL) |
| `reordering`, `constr.marginal.diagonal`, `global.node.factor`, `global.node.degree` | covered | `control_inla`, for every factorisation of an `INLACompat` fit (GMRFLib's settings); the reorderings `auto`, `default`, `metis`, `identity` and `reverseidentity` |
| `adjust.weights` | covered | accepted by `control_inla`; compact mode does not read it |
| `numint.maxfeval`, `numint.relerr`, `numint.abserr` | covered | `control_inla`'s `numint_maxfeval`, `numint_relerr`, `numint_abserr` ([`NumInt`](@ref IntegratedNestedLaplaceApproximation.NumInt)) |
| `strategy`, `fast`, `linear.correction`, `npoints`, `cutoff`, `adaptive.max`, `improved.simplified.laplace` | n/a | classic mode, out of scope; compact mode does not read them |
| `diff.logdens`, `skip.configurations` | n/a | used only by classic mode's code |
| `diagonal` | covered | `control_inla`'s `diagonal`, also under `ExactNumerics`: a constant on the diagonal of the latent field's posterior precision in every Gaussian approximation, R-INLA's fits bit for bit under `INLACompat`. R-INLA drops it in its Newton iterations' trust-region restart and from `config = TRUE`'s `Q`, bugs the package fixes (as R-INLA with the fixes, fix/119-expert-diagonal-dropped) |
| `adapt.hessian.mode`, `adapt.hessian.max.trials`, `adapt.hessian.scale` | n/a | written by R, never read by the 26.11.21 program |
| `huge` | n/a | obsolete: the program ignores it with a warning |
| `verbose` | n/a | logging |
| `parallel.linesearch` | covered | `control_inla`'s `parallel_linesearch`: R-INLA's parallel line search (bfgs4.c, a robust fit to 8 points of each bracket, its number with one thread) and one more optimiser run without it, R-INLA's fits bit for bit under `INLACompat` with INLACompatGPL. R-INLA pairs the values after a non-finite one with the wrong steps, a bug the package fixes (fix/121-parallel-linesearch-misaligned-steps) |

### `control.vb`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `enable`, `strategy`, `iter.max`, `emergency`, `f.enable.limit`, `hessian.update`, `hessian.strategy` | covered | `vb = (...)`, `VBOptions` |
| `verbose` | n/a | logging |

### `control.predictor`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `A` | covered | `control_predictor = (A = A,)` |
| `link` | covered | `control_predictor = (link = k,)` |
| `compute` | covered | always computed |
| `cdf`, `quantiles` | covered | `control_predictor = (quantiles = ..., cdf = ...)`, for the linear predictor and the fitted values (the latter's cdf at `g⁻¹(c)`, as R-INLA) |
| `hyper`, `fixed`, `prior`, `param`, `initial`, `precision`, `cross` | n/a | the predictor's noise precisions and cross sum-to-zero constraints exist only in classic mode |

### `control.fixed`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `mean`, `mean.intercept`, `prec`, `prec.intercept`, `expand.factor.strategy` | covered | `control_fixed` |
| `cdf`, `quantiles` | covered | `control_fixed = (quantiles = ..., cdf = ...)` |
| `correlation.matrix` | covered | `control_fixed = (correlation_matrix = true,)`: one linear combination per fixed effect after `lincombs`, and the fit's `lincomb_derived_correlation_matrix` and `lincomb_derived_covariance_matrix` |
| `remove.names` | covered | `control_fixed = (remove_names = ["(Intercept)"],)`: fixed effects left out after the coding, R-INLA's fit bit for bit |
| `compute` | n/a | marginals are computed when indexed |

### `control.mode`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `result`, `theta`, `x`, `restart`, `fixed` | covered | `control_mode` |

### `control.family`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `hyper`, `initial`, `prior`, `param`, `fixed`, `link`, `variant`, `link.simple`, `beta.censor.value`, `cenpoisson.I` | covered | the family's keywords (see [Porting from R-INLA](@ref) and [Family parity with R-INLA](@ref)) |
| `control.mix`, `control.pom`, `control.link`, `control.bgev` | covered | `Mix`, `CumulativeOrdinal`, the link types, `BlendedGEV` (below) |
| `cloglike` | covered | `UserLikelihood` |
| `sn.shape.max` | n/a | not read by the `inla` program |
| `gev.scale.xi` | n/a | only for the `gev` family, which R-INLA disables |
| `control.sem` | n/a | `sem` is not ported |
| `dummy` | n/a | a placeholder |

### `control.link`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `model`, `variant`, `hyper`, `quantile`, `a`, `initial`, `fixed`, `prior`, `param` | covered | the link types and `rinla_link` |
| `order` | n/a | read only by the undocumented `special1` link, which is not ported |

### `control.mix`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `model`, `hyper`, `initial`, `fixed`, `prior`, `param`, `npoints`, `integrator` | covered | `Mix(family, model; npoints, integrator, precision)` |

### `control.pom`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `cdf` | covered | `CumulativeOrdinal`'s `cdf` |
| `fast` | n/a | the program uses its fast probit approximation whatever `fast` says, as the package does |

### `control.bgev`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `q.location`, `q.spread`, `q.mix` | covered | `BlendedGEV`'s `q_location`, `q_spread`, `q_mix` |
| `beta.ab` | n/a | the inla program ignores it (`"argument beta_ab is not used"`) |

### `control.sem`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `B`, `idx` | n/a | `sem` is not ported |

### `control.group`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `model`, `order`, `cyclic`, `graph`, `scale.model`, `adjust.for.con.comp`, `hyper`, `initial`, `fixed`, `prior`, `param` | covered | `control_group = GroupExchangeable()`, `GroupExchangeablePos()`, `GroupAR1()`, `GroupAR(p)`, `GroupRW1()`, `GroupRW2()`, `GroupBesag(graph)` or `GroupIID()`, with their keywords |

### `control.scopy`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `covariate`, `n` | covered | `SCopy(of; covariate, nbeta)` |

### `control.hazard`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `model`, `hyper`, `fixed`, `initial`, `prior`, `param`, `constr`, `diagonal`, `n.intervals`, `cutpoints`, `strata.name`, `scale.model` | covered | `CoxPH(; hazard, n_intervals, cutpoints, constr, diagonal, strata)`; the hazard model carries its hyperparameters and `scale_model` |

### `control.gcpo`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `enable` | covered | `gcpo = true`, or `GCPOOptions(...)` |
| `num.level.sets`, `size.max`, `min.overlap`, `strategy`, `groups`, `selection`, `group.selection`, `friends`, `weights`, `epsilon`, `prior.diagonal`, `correct.hyperpar`, `keep`, `remove`, `remove.fixed`, `type.cv` | covered | `GCPOOptions`' fields of the same names (`_` for `.`) |
| `verbose` | n/a | logging |

### `control.expert`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `jp` | covered | `control_expert = (jp = f,)`: the joint log prior `f(θ)`, or `f(θ, names)`, of all the free hyperparameters on the internal scale, in place of their own priors; a `UserPrior` of them all serves too. (A model's joint prior of its own hyperparameters is a `JointPrior`, such as `AR`'s `PCPacf`) |
| `cpo.manual`, `cpo.idx` | covered | `refit_cpo(fit; idx = ...)`, which refits without the observations (R-INLA reads these in classic mode only) |
| `globalconstr` | covered | `control_expert = (globalconstr = (A = A, e = e),)`: linear constraints on the whole latent field, in R-INLA's order of its nodes |
| `disable.gaussian.check` | covered | `control_expert = (disable_gaussian_check = true,)`: Gaussian data treated as any other (Newton iterations, the VB correction), R-INLA's fit bit for bit under `INLACompat` |
| `opt.solve`, `opt.storage`, `opt.num.threads`, `memory.alignment`, `blas.num.threads`, `pin.to.pcores` | n/a | performance options |

### `control.update`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `result` | covered | `control_update = (result = fit,)` ([`ThetaUpdatePrior`](@ref)); R-INLA's prior does not integrate to one, and R-INLA multiplies it by the Wishart prior's Jacobian (`iid2d` to `iid5d`, `intslope`; both fixed) |

### `control.lp.scale`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `hyper` | covered | `control_lp_scale = (hyper = (theta1 = (prior = ..., initial = ..., fixed = ...),),)` |

### `control.lincomb`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `verbose` | n/a | logging |

### `control.taucs`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `min.block.size`, `block.size` | n/a | solver tuning (`INLACompat` follows R's defaults) |

### `control.stiles`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `verbose`, `block.size`, `tile.size`, `tile.type`, `param` | n/a | the sTiles solver |

### `control.numa`

| Entry | Status | Julia, or why not |
|:--|:--|:--|
| `enable` | n/a | hardware |

## Arguments of inla

| Argument | Status | Julia, or why not |
|:--|:--|:--|
| `formula` | covered | `@inlaformula`, or a StatsModels formula with `random` |
| `family` | covered | `family` |
| `data` | covered | any Tables.jl table, or an `INLAStack` |
| `quantiles` | covered | `quantiles` |
| `E`, `offset`, `scale`, `weights`, `Ntrials` | covered | the keywords of the same names |
| `strata`, `link.covariates` | covered | `aux = (strata = :s,)`, `aux = (link_covariates = :z,)` |
| `lincomb` | covered | `lincombs` |
| `inla.mode` | covered | `compact`, the package's; `classic` is out of scope, and `twostage` aborts R-INLA's 26.11.21 program |
| `only.hyperparam` | n/a | a performance switch, superseded by `theta_posterior(compile(...).model)`, the hyperparameters' posterior alone |
| `contrasts` | covered | `contrasts`: StatsModels' codings, R's names (`"contr.sum"`, ..., see `RContrasts`) or matrices, with R's column names; ordered `CategoricalArray`s take `contr.poly`, R's bit for bit under `INLACompat` with INLACompatGPL (R's own is wrong from 23 levels on; corrected) |
| `selection` | covered | `selection`: the fit's `selection`, a `JointMarginal` |
| `lp.scale` | covered | `lp_scale`: a scale number per observation, R-INLA's fits bit for bit under `INLACompat` |
| `control.compute`, `control.predictor`, `control.family`, `control.inla`, `control.fixed`, `control.mode`, `control.expert`, `control.hazard`, `control.lincomb`, `control.update`, `control.lp.scale`, `control.stiles`, `control.taucs`, `control.numa` | control list | [Control lists](@ref) |
| `num.threads` | n/a | Julia's threads (see [Numerics and parity](@ref)); `INLACompat` assumes R's `1:1` |
| `safe` | covered | `safe` (default `true`): under `INLACompat`, the rerun from the mode of a fit whose Hessian R-INLA made diagonal for its negative eigenvalues (`inla.core.safe`'s `inla.rerun`), R-INLA's bit for bit; the retries after the program fails have no counterpart |
| `verbose`, `inla.call`, `inla.arg`, `keep`, `working.directory`, `silent`, `debug`, `.parent.frame` | n/a | R's interface to the `inla` program |

## Arguments of f

| Argument | Status | Julia, or why not |
|:--|:--|:--|
| `...` | covered | the term's column, or a tuple of columns |
| `model` | covered | the model (`IID()`, `RW1()`, ...; see [R-INLA models](@ref)) |
| `copy`, `same.as` | covered | `Copy(:name)`, `Copy(:name; same_as)` |
| `scopy`, `control.scopy` | covered | `SCopy(:name; covariate, nbeta)` |
| `n`, `values` | covered | `values` (`values = 1:n`) |
| `replicate`, `nrep`, `group`, `ngroup`, `control.group` | covered | the keywords of the same names |
| `constr`, `extraconstr`, `diagonal`, `rankdef` | covered | the keywords of the same names |
| `hyper`, `initial`, `prior`, `param`, `fixed` | covered | the model's hyperparameter keywords |
| `season.length` | covered | `Seasonal(; period)` |
| `cyclic` | covered | `RW1(; cyclic = true)`, and the other models that take it |
| `graph` | covered | an adjacency matrix or neighbour lists |
| `Cmatrix` | covered | `Generic0(C)`, `Generic1(C)`, ... |
| `Z` | covered | `ZModel(Z)` |
| `nrow`, `ncol`, `bvalue` | covered | `RW2D(nrow, ncol; zero_boundary)`, `Matern2D(nrow, ncol)` |
| `nu` | covered | `Matern2D(...; nu)` |
| `range` | covered | `CLinear(; range)`, `Copy(...; range)`, `MEC`, `MEB` |
| `precision` | covered | `kappa` of `Copy`, `SCopy`, `CLinear`, `FGN`, ... |
| `adjust.for.con.comp` | covered | `Besag(...; adjust_for_con_comp)` |
| `order` | covered | `AR(p)`, `FGN(; order)`, ... |
| `scale` | covered | `IID(; scale)`, `MEC(; scale)`, `MEB(; scale)` |
| `scale.model` | covered | the models' `scale_model` |
| `rgeneric`, `cgeneric` | covered | `UserLatent` |
| `args.slm` | covered | `SLM(X, W; Qbeta, rho_min, rho_max)` |
| `args.ar1c` | covered | `AR1C(Z; Qbeta)` |
| `args.intslope` | covered | `IntSlope(subject, strata, covariate)` |
| `locations` | covered | `DMatern(locations)` |
| `A.local` | covered | `A` |
| `mean.linear`, `prec.linear` | covered | `model = "linear"` is a fixed effect: `control_fixed`'s `mean` and `prec` by name |
| `quantiles` | covered | `f(...; quantiles = ...)` |
| `cdf` | n/a | R-INLA 26.11.21 errors on `f(cdf = ...)`: "no longer in use" |
| `vb.correct` | covered | `vb_correct = true`, `false` or the nodes to correct; by default every term under `INLACompat` (as R-INLA) and every term but copies under `ExactNumerics`; R-INLA's fit bit for bit |
| `graph.file` | covered | a graph file as the graph, `Besag("file.graph")` (R-INLA's `graph` takes one too; `graph.file` is its obsolete name) |
| `spde.prefix`, `spde2.prefix`, `spde2.transform`, `spde3.prefix`, `spde3.transform` | n/a | plumbing of R's SPDE objects (`SPDE2` and `SPDE3` hold their matrices and transform) |
| `compute` | n/a | marginals are computed when indexed |
| `of`, `debug` | n/a | internal and debugging |

## Priors

These are R-INLA's prior names, as used in
`hyper = list(theta = list(prior = ...))`.
[Family parity with R-INLA](@ref) says which family priors follow R's
arithmetic.

| Prior | Status | Julia, or why not |
|:--|:--|:--|
| `normal`, `gaussian` | covered | `GaussianPrior` |
| `loggamma` | covered | `LogGamma` |
| `gamma` | covered | `UserScalePrior(Gamma(a, 1/b), IdentityTransform())` |
| `laplace` | covered | `LaplacePrior` |
| `logtnormal`, `logtgaussian`, `minuslogsqrtruncnormal` | covered | `LogTNormal` |
| `flat`, `logflat`, `logiflat`, `none` | covered | `FlatPrior`, `LogFlat`, `LogIFlat`, `NoPrior` |
| `mvnorm` | covered | `MvNormalPrior` |
| `wishart1d`, `wishart2d`, `wishart3d`, `wishart4d`, `wishart5d` | covered | `WishartPrior` |
| `wishartkd` | covered | `WishartCholeskyPrior` |
| `dirichlet`, `pom` | covered | `DirichletCutpoints` |
| `betacorrelation`, `logitbeta` | covered | Beta distributions on the user scale (`UserScalePrior`), shifted to (−1, 1) for a correlation |
| `linksnintercept` | covered | `LinkSNIntercept` |
| `pc.prec`, `pc.dof`, `pc.cor0`, `pc.cor1`, `pc.alphaw`, `pc.gamma`, `pc.mgamma`, `pc.gammacount`, `pc.gevtail`, `pc.egptail`, `pc.sn`, `pc.range`, `pc.fgnh`, `pc.prw2.range` | covered | `PCPrecision`, `PCDof`, `PCCorrelation0`, `PCCorrelation1`, `PCAlphaW`, `PCGamma`, `PCMGamma`, `PCGammaCount`, `PCGevTail`, `PCEgpTail`, `PCSkewNormal`, `PCRange`, `PCHurst`, `PCPRW2Range` |
| `pc.matern` | covered | `spde2_pcmatern` (`PCRange`, `PCStdev`) |
| `table:` | covered | `TablePrior` |
| `rprior:` | covered | `UserPrior` |
| `expression:` | covered | as for `rprior:`, a `UserPrior` (or a `HyperPrior`) written in Julia; `UniformSD` for the usual one. R's expression strings are not parsed |
| `pc.ar` | covered | `AR(p; pacf = PCPacf(p, λ))`, the joint prior; the official inla program leaves its order unset, so it takes a constant of 9.1e10 for the first partial autocorrelation and the others' own priors (corrected, as in R-INLA with the fixes, the tests' reference) |
| `ref.ar` | covered | `AR(p; pacf = RefPacf(p))`, R-INLA's fits bit for bit under `INLACompat`; the official program normalises its AR(3) prior with 1.12 for 1.12247 (corrected, as in R-INLA with the fixes) |
| `jeffreystdf` | covered | `JeffreysTDf()`, R-INLA's fit bit for bit under `INLACompat`; the official program's normalising constant is 3e-5 small (corrected, as in R-INLA with the fixes) |
| `pc` | covered | `PCBYM2Phi`, the adaptive PC prior of `bym2`'s and `rw2diid`'s φ that the name stands for (R-INLA's table under `INLACompat`) |
| `pc.spde.GA` | covered | `spde2_pcmatern`'s priors in 2-D: the prior of R-INLA's deprecated `inla.spde2.matern(prior.pc.rho, prior.pc.sig)`, `pc.matern` for d = 2 |
| `invalid` | n/a | a placeholder |

## Gaps by priority

Effort estimates are **S** (about a day), **M** (up to a week) and **L** (a
few weeks). They include the goldens and, where the feature changes a fit,
R's arithmetic under `INLACompat`. Arithmetic taken from R or GSL goes in
the GPL companion package. Items 1–3 are of high priority, 4–12 of
medium priority and 13–23 of low priority. Every row of the tables above
that is not covered or not applicable belongs to an item still open here.

1. **Covariate binning, `inla.group`** (with `inla.idx`); S. Done:
   `bin_covariate` and `node_index`, R's bins and medians bit for bit, and
   `f(bin_covariate(x), RW2())` in formulas. (`inla.cut` is not binning but
   node-splitting model criticism, done with item 16: `conflict_pvalues`.)
2. **`inla.scale.model`**; S. Done: `scale_model` and
   `scale_model_internal` scale a user's structure matrix (with its
   constraints) to unit generalised variance, as R code does for `generic0`.
3. **`control.inla` in `inla`**; M. Done: `inla`'s `control_inla` takes
   R-INLA's options of the optimiser, the Newton iterations, the
   hyperparameter marginals, the CPO and GMRFLib's reordering and
   constraint diagonal, its `diagonal` and parallel line search
   ([`ControlINLA`](@ref IntegratedNestedLaplaceApproximation.ControlINLA)),
   with R-INLA's fits bit for bit at values other than the defaults, and
   `refit` is `inla.rerun`. No `control.*` option is missing.
4. **`contrasts`**; S. Done: `inla`'s `contrasts` takes StatsModels'
   codings, R's names (`RContrasts`) or matrices, with R's names of the
   columns; ordered factors (ordered `CategoricalArray`s) default to
   `contr.poly`, as in R.
5. **Correlations of the fixed effects** (`control.fixed$correlation.matrix`);
   S. Done: `control_fixed = (correlation_matrix = true,)`, and the fit's
   `lincomb_derived_correlation_matrix`.
6. **Global constraints** (`control.expert$globalconstr`); S–M. These are
   constraints on the whole latent field, across terms, which R applies
   when it sets up a compact-mode model (`pre-opt.c`). Done:
   `control_expert = (globalconstr = (A = A, e = e),)`, R-INLA's fits bit
   for bit.
7. **`inla.cpo`** (with `cpo.manual` and `cpo.idx`); M. Refit without each
   failed observation, and recompute its CPO and PIT. Done: `refit_cpo`,
   whose refits are R-INLA's with the response `NA`, bit for bit (R-INLA's
   own `inla.cpo` refits nothing in compact mode).
8. Done: **PC prior functions** (`inla.pc.d/p/q/r*`, `inla.prw2.*range`,
   `inla.pc.ar.*pacf`), as `UserScale(prior)` and `PCPacf`.
9. **Non-convex hulls** (`inla.nonconvex.hull`, fmesher's
   `fm_nonconvex_hull`); M. Done: `nonconvex_hull` and `nonconvex_hulls`, which
   `mesh_2d` takes as boundaries; `mesh_2d` is fmesher's mesh generator,
   bit for bit under `INLACompat`.
10. **The barrier model** (`inla.barrier.*`); M–L. Port it as a latent
    model, with FEM matrices by region and R's barrier precision. R defines
    it through `rgeneric` and `cgeneric`. Done: `barrier_pcmatern`,
    `barrier_fem`, `barrier_q` and `barrier_polygon`, R-INLA's bit for bit
    (its `rgeneric` model and FEM loops, as without INLAspacetime).
11. **`selection` and joint marginals** (`inla.rjmarginal`,
    `inla.tjmarginal`, `inla.1djmarginal`, `inla.rjmarginal.eval`); M–L.
    This is the joint approximation of a selection of latent nodes over the
    θ design, with its sampler and transformations. Done: `inla`'s
    `selection` and `JointMarginal`, R-INLA's bit for bit under
    `INLACompat`, with its sampler, transformations, 1-D marginals and
    summary.
12. **Sparse-matrix tools** (`inla.qinv`, `inla.qsolve`, `inla.qsample`,
    `inla.qreordering`); S. Done: `qinv`, `qsolve`, `qsample` and
    `qreordering`, with R's interfaces, R-INLA's results bit for bit under
    `INLACompat`.
13. **Knorr-Held interactions** (`inla.knmodels`, `inla.knmodels.sample`);
    S–M. Build the four types, as vignette 46 does by hand for type IV. Done:
    `knmodels` and `knmodels_sample`, all ten types R-INLA's bit for bit.
14. **`quantiles` and `cdf` per term and per block** (`f()`,
    `control.fixed`, `control.predictor`); S. Done: `f()`'s `quantiles`,
    and `control_fixed`'s and `control_predictor`'s `quantiles` and `cdf`,
    R-INLA's columns; `f()` no longer takes `cdf` in R-INLA.
15. **INLA graph files** (`inla.read.graph`, `inla.write.graph`,
    `graph.file`, `inla.geobugs2inla`); S. Done: `read_graph`,
    `write_graph`, `debug_graph` and `geobugs2inla`, R-INLA's files byte for
    byte, and graph files wherever graphs are taken.
16. **`control.update`**; S. Use the previous fit's skewed Gaussian
    approximation of θ as a joint prior, as R's `inla_update_density`
    does, from its mode, eigenvectors and σ±. Done: `control_update =
    (result = fit,)` ([`ThetaUpdatePrior`](@ref)), and with it `conflict_pvalues`,
    both R-INLA's fits bit for bit.
17. **`lp.scale`**, with `control.lp.scale`; M. These are hyperparameters
    that scale groups of linear predictors in the likelihood. Done:
    `inla`'s `lp_scale` and `control_lp_scale`, R-INLA's fits bit for bit
    under `INLACompat`.
18. **Result helpers**; S each: `inla.priors.used`, `inla.scopy.summary`,
    `inla.nmix.lambda.fitted`, `inla.iidkd.sample`, `inla.merge`, and the
    statistics of `inla.agaussian`. Done: `priors_used`, `scopy_summary`,
    `nmix_lambda_fitted`, `iidkd_sample`, `MergedFits` and `agaussian`;
    R-INLA's results bit for bit under `INLACompat` where they are not
    random draws.
19. **Model helpers**; S. Export `inla.ar.*`, `inla.fgn`,
    `inla.spde.precision` and `inla.spde2.theta2phi*`, and the oscillating
    models of `inla.matern.cov`. Done: `ar_pacf2phi` and the other AR(p)
    maps, `fgn`, `spde_precision`, `spde2_theta2phi0/1/2` and
    `matern_cov(...; theta)`, R-INLA's bit for bit under `INLACompat`.
20. **SPDE and mesh helpers**; S each:
    * `inla.spde.make.block.A`, `inla.spde.sample` and
      `inla.spde2.matern.sd.basis` (done: `basis(A; block)`,
      `spde_sample`, `spde2_matern_sd_basis`);
    * `inla.mesh.basis`, a projector grid and mesh derivatives in 2-D;
    * the mesh utilities: lattices, boundaries, components, queries,
      Delaunay triangulations and contours.

    Done: `mesh_query` and `mesh_assessment`, R-INLA's bit for bit, and
    `delaunay_2d` (`inla.delaunay`, fmesher's `fm_delaunay_2d`), fmesher's
    meshes bit for bit; the others are fmesher's functions (`raw_basis`,
    `MeshEvaluator`, `basis_derivatives`, `Lattice2D`, `mesh_components`, ...).
21. **More interpolators for the hyperparameter marginals**; M:
    `ccdintegrate`, `gaussian`, `nearest`, `linear`, `quadratic` and
    `weighted.distance`, with `numint.*`. Done: `control_inla`'s
    `interpolator`, `numint_maxfeval`, `numint_relerr` and `numint_abserr`,
    R-INLA's marginals bit for bit under `INLACompat` (R-INLA's cubature,
    `integrator.c`, and GSL's index of the smallest values from
    INLACompatGPL; the package's cubature without it and under
    `ExactNumerics`).
22. **Priors**; S–M:
    * `pc.ar` as `AR`'s prior (`PCPacf` is its law), `ref.ar`, `jeffreystdf`,
      the generic `pc` and `pc.spde.GA`;
    * R's helpers for von Mises, correlation-matrix and multivariate PC
      priors.

    Done: `AR`'s joint priors (`PCPacf`, `RefPacf`, any multivariate
    distribution of the partial autocorrelations), `JeffreysTDf`,
    `PCVonMises0`, `PCVonMisesInf`, `PCSimplex`, `PCSphere` and
    `PCCorrelationAngles`; R-INLA's `ref.ar` and `jeffreystdf` fits bit for
    bit under `INLACompat`.
23. **Smaller options**; S each: `disable.gaussian.check`, `vb.correct`
    per term, `control.bgev$beta.ab`, `remove.names`, and
    `control.compute`'s `q` and `graph`. Done: `control_expert`'s
    `disable_gaussian_check`, `f()`'s `vb_correct`, `control_fixed`'s
    `remove_names` and `latent_graph`, R-INLA's fits bit for bit;
    `beta.ab` is unused by R-INLA's program.

Not planned:
* classic mode (see [Design notes](@ref), "Scope");
* R's graphics;
* R's plumbing for binaries, options and solvers;
* R's random number streams for sampling.
