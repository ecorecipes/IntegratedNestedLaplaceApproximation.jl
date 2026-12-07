```@meta
CurrentModule = IntegratedNestedLaplaceApproximation
```

# inlabru and fmesher coverage

An audit of the port against the R packages it follows for inlabru models:
inlabru 2.15.0.9007 and fmesher 0.8.0.9005, the versions to which
[`INLACompat`](@ref)'s parity is pinned (with R-INLA 26.11.21), with the
fixes of their forks `ecorecipes/inlabru` and `ecorecipes/fmesher`. It lists
every function the two packages export, and every `bru_options` entry, as
follows:

* **covered**: the port has an equivalent, named in the table (internal
  names are not exported; they are the port's code for the same step);
* **partly**: some of the function's cases or options are missing (named);
* **missing**: no equivalent, with a priority (high, medium, low);
* **n/a**: not applicable to the port: R plumbing (environments, rlang data
  masks, S3 classes, conversions), deprecated aliases, the message log,
  global options (the port's are keyword arguments), ggplot2 and rgl
  plotting, datasets and testthat helpers.

The audit is of the package at commit `cd6f12a`; rows are updated as gaps
close (since then: fmesher's prediction grids, lattices and sphere maps,
non-convex hulls, segments and mesh boundaries, coordinate reference
systems, tensor product spaces, integration on sphere meshes, lattices and
rasters, its mesh generator, its FEM extras, raw bases, Matérn tools and
mesh utilities, line samplers on sphere meshes, rasters from Rasters.jl,
plots with Makie and mesh intersections on the sphere, the two component
failures the audit found, which are fixed, and inlabru's warm restarts, its
observation conveniences, `bm_harmonics`, `spde.posterior`'s Matérn curves,
component layers, selectors and group and replicate mappers, `<label>_eval`,
its diagnostics, its smaller tools, its mapper algebra, sampling on the
sphere, its goodness-of-fit and plot-sampling tools, its cross-validation
partitions and its hierarchical mesh bases). The exports are
those of inlabru's `NAMESPACE` and of `getNamespaceExports("fmesher")`.
Where the classification depended on behaviour, the case was run. Section 4
orders the gaps by priority, with effort estimates.

## Summary

| Exports | Covered | Partly | Missing | n/a | Total |
|:--|--:|--:|--:|--:|--:|
| inlabru 2.15.0.9007 | 95 | 0 | 0 | 109 | 204 |
| fmesher 0.8.0.9005 | 120 | 0 | 1 | 51 | 172 |

The counts are of names, and groups of R plumbing weigh heavily in them:
109 of inlabru's 204 exports are not applicable, and 35 of fmesher's 120
covered functions are its CRS and WKT tools.

* **The inlabru workflow is covered.** This includes components with their
  mappers, groups, replicates, copies and marginal transforms; non-linear,
  aggregated and multiple observation models; Poisson processes and their
  integration points; spatial covariates; prediction; and the iterated INLA
  with its line search. Under `INLACompat` with the companion package
  INLACompatGPL these give inlabru's results bit for bit (see
  [Parity with inlabru](@ref)).
* **Two kinds of inlabru component failed in the port; both are fixed.**
  * Models with hidden nodes, R-INLA's models with `aug.factor > 1` (BYM,
    BYM2, CRW2, FGN, FGN2, Generic2 and RW2DIID), stopped with a
    `DimensionMismatch`. inlabru maps them with `bm_collect(hidden = TRUE)`;
    the port now gives them a `HiddenNodesMapper`, also with groups,
    replicates and copies.
  * `scopy` components: an `SCopy` model was not bound to the component it
    copies.
* **fmesher is covered where inlabru's fits use it.**
  * Covered, and bit for bit under `INLACompat`: integration points
    (`fm_int`, on 1-D, planar and sphere meshes, with samplers in other
    CRSs), mesh bases and projectors (`fm_basis`), finite element matrices
    (`fm_fem`) and globe points. 1-D meshes (`fm_mesh_1d`) and diameters
    are covered too, and lattices and rasters are integration domains by
    the port's own rules (fmesher has none yet).
  * Covered, and bit for bit under `INLACompat`: prediction grids
    (`fm_pixels`, `fm_evaluator`, `fm_evaluate` and lattices), the maps of
    the sphere (`fm_mesh_2d_map`), and non-convex hulls of point sets,
    polygons and lines (`fm_nonconvex_hull`, `fm_extensions`, with
    INLACompatGPL for R's `contourLines`) and segment objects (`fm_segm`),
    which `mesh_2d` takes as boundaries.
  * Covered, with Proj.jl: coordinate reference systems (`fm_crs`,
    `fm_transform` and the WKT tools), bit for bit under `INLACompat`.
    Official fmesher drops datum shifts in two places (the British National
    Grid is some 100 m off), which its fork fixes and the port follows.
  * Covered, and bit for bit under `INLACompat`: fmesher's mesh generator
    (`fm_mesh_2d_inla`, `fm_rcdt_2d_inla`), ported with its C++
    triangulation and refinement, so `mesh_2d` gives fmesher's
    triangulations (vertices, their order and the triangles'), including
    the meshes of the vignettes built from their data, and in a CRS, and
    refines meshes (`fm_refine`). `exact_predicates = true` makes meshes
    independent of the coordinates' scale (on a scale of 1e-4, fmesher's
    refinement never ends). Meshes on the sphere are covered too: points on
    a sphere, geocentric CRSs (meshed on the unit sphere) and globe points.
  * Covered: tensor product spaces (`fm_tensor`), for space-time
    components, bit for bit under `INLACompat`.
  * Covered, and bit for bit under `INLACompat`: finite element matrices of
    any order with fmesher's extras and anisotropy, basis derivatives, raw
    bases (spherical harmonics and B-splines), Matérn precisions, the mesh
    utilities (subdivision, subsets, components, intersections with
    polygons, also on the sphere, sizes, centroids, bounding boxes,
    hexagonal lattices and collections of spaces), barycentric coordinates
    and manifolds. fmesher's mesh assessment (`fm_assess`) agrees to
    rounding.
* **inlabru quirks.** Only the last seven affect the defaults; the port
  behaves as inlabru in the first two of them, and corrects the bands,
  evaluates `<label>_eval` in predictors, repeats a constant log-intensity
  in `lgcp_ic`, takes a matrix mapper's labels as given and samples
  Poisson processes on the sphere as such.
  * `bru_method$finite_diff` and `bru_method$taylor` are documented but
    never read.
  * `aggregate = "logitsum_logit"` always fails: it needs
    `rescale = TRUE`, which the string form never sets.
  * In `iinla`, `inherits(options$bru_method$autodiff, "pandemic")` is
    always `FALSE` for the string option, so the legacy `"pandemic"` mode
    takes the joint mode from `fit_state`.
  * `options = list(bru_initial = <bru fit>)` stops in `collect_misc_info`
    (`c.bru_log`: "non-numeric argument to binary operator"); `refit`
    continues a fit.
  * `make_hierarchical_mesh_basis` documents `method = "laplace"` and
    `alpha = (1 + d)/2` as its defaults, but takes `"graphdistance"` and
    `alpha = 1`, as the port does (inlabru bug 017; the fork's
    [`fix/017-hierarchical-basis-documented-defaults`](https://github.com/ecorecipes/inlabru/tree/fix/017-hierarchical-basis-documented-defaults)
    documents them).
  * `cv_partition` documents its `...` as unused, but passes them to
    `fm_nonconvex_hull` (018); and it stops in terra (`round(NULL)`) unless
    given `nrows` and `ncols` together, or `resolution` alone, although all
    three default to `NULL` (019). The fork's fix, which the port follows,
    takes terra's default grid of 10 rows and 10 columns for the arguments
    not given, and a resolution before `nrows` and `ncols`.
  * `materncov.bands` returns the correlation band's `lower` and `upper`
    swapped, and without uncertainty in the log variance no covariance
    band, although the range is uncertain; `spde.posterior` takes `α = 2`
    for every model.
  * `<label>_eval(...)` in an observation model's predictor stops with the
    default `bru_method` ("could not find function"); the legacy
    `autodiff = "pandemic"` evaluates it.
  * `lgcp_ic` with a log-intensity that does not depend on the data (an
    intercept alone) gives `NaN` for its Monte Carlo criteria: the
    predictor's single value is not repeated over the points.
  * In a component of a formula, an integer literal loses its type
    (`8L` becomes `8`), so `bm_matrix(8L)` there maps one column, labelled
    "8", instead of eight (`bm_matrix(ncol(B))` works).
  * `sample.lgcp` treats a sphere mesh without a geocentric CRS as a planar
    one (its strategy "rectangle" over `x` and `y`); on the sphere its
    "triangulated" strategy keeps uniform points of the flat triangles
    projected onto it, which are not uniform there, and its "spherical"
    and "sliced-spherical" strategies fail (`as.data.frame(x, y, z)` keeps
    `x` alone).

## 1. inlabru exports

### Fitting and observation models

| inlabru | Status | Port | Notes |
|:--|:--|:--|:--|
| `bru` | covered | `bru`, `inla(effects, observations...)` | Bit for bit under INLACompat on the core, LGCP and aggregation goldens and vignettes 64, 66, 67 and 68. |
| `lgcp` | covered | `lgcp` | `domain`, `samplers`, `ips`, `E`, `weights`; `formula` is `predictor`. |
| `bru_obs` | covered | `observation` (`family = :cp` for a Poisson process) | See the argument table below. |
| `bru_obs_list` | covered | `bru(components, obs...)` | Observation models are varargs. |
| `iinla` | covered | `bru` (`src/bru/iinla.jl`) | Internal driver. |
| `bru_rerun` | covered | `refit`, `initial = fit` | Bit for bit under INLACompat: R-INLA started at the final run's `mode$theta` and `mode$x`, inlabru's settings shrinking on. |
| `bru_set_missing`, `bru_set_missing<-` | covered | `set_missing` | Of a vector, an observation model or a fit, for `refit`; `keep` as inlabru's (rows kept, or negative rows blanked; one per observation model or by tag). The rerun is inlabru's, bit for bit under INLACompat. |
| `bru_obs_control_gcpo` | covered | `control_gcpo` of `observation` and `lgcp`; `bru_gcpo` (internal) | Each observation model's settings, its rows shifted into the fit's, combined with `bru`'s `gcpo`; a Poisson process's rows friends by block; R-INLA's rule that friends are the groups without level sets. |
| `bru_block_gcpo`, `bru_gcpo_table` | covered | `block_gcpo`, `gcpo_table` (also inlabru's names) | Long tables (`observation`, `block`, then the scores); R-INLA's scores to rounding (its covariances are CHOLMOD's), its groups exactly. |
| `bru_timings` | covered | `iteration_timings`; `iteration_log` | inlabru's tasks and iterations, but `Simplify`, which the port's `Linearise` does; CPU times from `getrusage`. |
| `bru_convergence_plot` | covered | `convergence_plot` | With Makie: inlabru's panels (tracks, mode less linearisation, changes by standard deviation, changes and standard deviations) by component, from the fit's iteration history (`fit.iterations`). |
| `bru_timings_plot` | covered | `timings_plot` | With Makie: CPU, system and elapsed times by task and iteration (`log`). |
| `bru_info`, `as_bru_info` | covered | `fit.iterations` (`IterationHistory`) |  |
| `bru_model`, `as_bru_model` | covered | `BruModel` |  |
| `bru_state` | covered | `fit_state` | Every property, as `(latent, hyperpar)` dictionaries by name (a vector for `predictor_sd`); bit for bit under INLACompat. |
| `bru_index` | covered | `observation_rows` | Tags or positions, `what = :all`, `:observed` or `:missing`. |
| `bru_names`, `bru_standardise_names` | covered | `bru_standardise_name` (internal) | Used for hyperparameter names in `generate`. |
| `bru_make_stack`, `bru_inla.stack.mexpand`, `bru_inla.stack.mjoin` | covered | `compiled_model` (internal), `INLAStack` | INLACompat with INLACompatGPL builds inlabru's stack for every linearisation. |
| `bru_compute_linearisation` | covered | `linearise` (internal) | inlabru's forward differences under INLACompat with INLACompatGPL, ForwardDiff otherwise. |
| `bru_is_additive`, `bru_is_linear`, `bru_is_rowwise` | covered | `additive`, `rowwise`, `is_linear` (internal) |  |
| `bru_used` | covered | `used` keyword, `<label>_latent` |  |
| `bru_response_size`, `bru_obs_control_family`, `bru_obs_inla_family`, `inla_subset_eval` | n/a | `obs.likelihood` etc. | Accessors of R objects. |
| `bru_inla_formula` | n/a |  | The port builds no R formula. |
| `bru_used_update`, `bru_used_vars`, `new_bru_used`, `new_bru_used_vars`, `bru_pred_expr`, `new_bru_pred_expr` | n/a |  | R expression plumbing. |
| `bru_eval`, `bru_eval_fun`, `bru_eval_in_data_context`, `bru_data_mask` | n/a | closures, `@inlaformula` | rlang data masks. |
| `as_bru_obs`, `as_bru_obs_list` | n/a |  | R conversions. |
| `like`, `like_list`, `bru_like_list`, `index_eval` | n/a |  | Deprecated (`bru_obs`, `bru_index`). |

inlabru's `bru_obs` arguments:

| Argument | Status | Port |
|:--|:--|:--|
| `formula` | covered | `observation(@inlaformula(y ~ predictor), data)`, or `observation(response, predictor)`; the predictor can use components' latent vectors and evaluators (`<label>_latent`, `<label>_eval(...)`), differentiated by latent value as inlabru does its root variables (inlabru 2.15.0.9007 evaluates `<label>_eval` there only with its legacy "pandemic" linearisation) |
| `family` | covered | a Distributions.jl family or `Likelihood`; `"cp"` is `family = :cp` (`observation`) |
| `data`, `response_data` | covered | `data`, `response_data` |
| `E`, `Ntrials`, `weights`, `scale` | covered | same names |
| `domain`, `samplers`, `ips` | covered | for `family = :cp`, and for other families as the rows of an aggregation (`data` joined by block) |
| `used`, `include`, `exclude`, `include_latent` | covered | `used` (labels; latent vectors as `<label>_latent`) |
| `is_rowwise`, `allow_combine` | covered | `rowwise` |
| `aggregate` | covered | the type strings as symbols; the rescaled `bm_logitsum` mappers as `:logitaverage_log` and `:logitaverage_identity` |
| `aggregate_input` | covered | `aggregate_block`, `aggregate_weights` |
| `response_block` | covered | `response_block` (a column of `response_data` or values; by default its `block` column) |
| `control.family` | covered | the family's or `Likelihood`'s priors and link |
| `control.gcpo` | covered | `control_gcpo` |
| `tag` | covered | `tag` |
| `data_extra`, `options`, `.envir` | n/a | closures and the calling scope |

### Components

| inlabru | Status | Port | Notes |
|:--|:--|:--|:--|
| `bru_comp` | covered | `Component`, effects of `@inlaformula` | See the argument table below. |
| `bru_comp_list`, `as_bru_comp`, `as_bru_comp_list` | covered | `Vector{Component}`, `effect_components` |  |
| `add_mappers`, `bm_autodetect` | covered | `default_mapper` (internal) |  |
| `bru_get_mapper` | covered | `model_mapper` (internal) | `SPDE2`/`SPDE3` → `MeshMapper`. |
| `bru_comp_env`, `bru_comp_env_extra`, `bru_comp_env<-`, `bru_comp_env_extra<-` | n/a |  | R environments. |
| `bru_input`, `bru_input_text`, `new_bru_input`, `ibm_input_available`, `ibm_input_get`, `ibm_input_new`, `ibm_input_set` | n/a | `component_input` (internal) | R input plumbing. |
| `input_eval` | n/a |  | Deprecated. |

`bru_comp` arguments:

| Argument | Status | Port |
|:--|:--|:--|
| `object` (label), `main`, `weights` | covered | `Component(label, main; weights)`; a function of the data, a column, a value or a `SpatialCovariate` |
| `model` | covered | `:linear`, `:const`/`:offset`, `:factor_full`, `:factor_contrast`, `:fixed`, or a latent model (`UserLatent` for `rgeneric`/`cgeneric`) |
| `mapper`, `n`, `values` | covered | `mapper` (an `AbstractMapper`), `n`, `values` |
| `...` (`INLA::f` options) | covered | `constr`, `extraconstr`, `diagonal`, `rankdef` on the component; priors, `scale_model`, `cyclic` etc. on the latent model |
| `mean.linear`, `prec.linear` | covered | `mean_linear`, `prec_linear` |
| `season.length`, `nrow`, `ncol` | covered | `Seasonal(; period)`, `RW2D(nrow, ncol)`, `Matern2D(nrow, ncol)` |
| `copy` | covered | `copy`, or `model = Copy(label; fixed = false)` |
| `scopy` | covered | `model = SCopy(label; covariate, ...)` |
| `group`, `ngroup`, `control.group`, `replicate`, `nrep` | covered | same names (`control_group`), via `KroneckerMapper` |
| `group_mapper`, `replicate_mapper` | covered | `group_mapper`, `replicate_mapper` (any mapper: a 1-D mesh over time, an index or factor mapper); bit for bit under INLACompat |
| `main_layer`, `main_selector`, `weights_layer`, `weights_selector`, `group_layer`, `group_selector`, `replicate_layer`, `replicate_selector` | covered | same names: a layer name or index, one per row, or a function of the data; a selector names the data column of each row's layer |
| `marginal` | covered | `marginal` (a distribution) |
| `A.msk`, `.envir`, `envir_extra` | n/a | deprecated; R environments |

### Mappers

| inlabru | Status | Port | Notes |
|:--|:--|:--|:--|
| `bm_linear` | covered | `LinearMapper` |  |
| `bm_index` | covered | `IndexMapper` |  |
| `bm_factor` | covered | `FactorMapper` | `:factor_full`, `:factor_contrast`. |
| `bm_const` | covered | `ConstMapper` |  |
| `bm_matrix` | covered | `MatrixMapper` |  |
| `bm_scale` | covered | `ScaleMapper`, component `weights` | A stage of a `PipeMapper`. |
| `bm_marginal` | covered | `Component(...; marginal = d)` | `marginal_transform`, R's arithmetic under INLACompat with INLACompatGPL. |
| `bm_aggregate` | covered | `aggregate = :sum`, `:average` | As observation aggregation (`Aggregation`), not as a component mapper. |
| `bm_logsumexp` | covered | `aggregate = :logsumexp`, `:logaverageexp` |  |
| `bm_logitaverage` | covered | `aggregate = :logitaverage` |  |
| `bm_logitsum` | covered | `aggregate = :logitsum_log`, `:logitsum_identity`; `:logitaverage_log`, `:logitaverage_identity`, `:logitaverage` | `rescale = FALSE` and `TRUE` with each link. inlabru's string `"logitsum_logit"` always errors (it needs `rescale = TRUE`). |
| `bm_expr` | covered | predictor closures, `@inlaformula` | Internal to inlabru's fullchain predictor. |
| `bm_taylor` | covered | `Linearisation` (internal) |  |
| `bm_fmesher` | covered | `MeshMapper` | `TriangleMesh`, `IntervalMesh` (degree 1 and 2), `SphereMesh`, `TetrahedronMesh`, `Lattice2D` and `LatticeND` (bilinear bases), `TensorSpace` (`fm_tensor`, its input a named tuple of the spaces') and `SpaceCollection` (`fm_collect`, its input `(loc = …, index = …)`), bit for bit under INLACompat. |
| `bm_multi` | covered | `MultiMapper`, `KroneckerMapper` | Named row-wise Kronecker products of affine mappers (fmesher's `fm_row_kron`; the offsets add up); a component's groups and replicates are a `KroneckerMapper`. Bit for bit under INLACompat. |
| `bm_pipe` | covered | `PipeMapper` | Stages by name, each mapping the previous effect; the Jacobian is the product of theirs (R's sparse products under INLACompat). A component's weights and marginal transform are its own pipe. |
| `bm_collect` | covered | `CollectMapper`, `HiddenNodesMapper` | Block-diagonal collections; with `hidden = true` the data see the first mapper, as for inlabru's own mapper of models with hidden nodes (the default `HiddenNodesMapper`). `CollectMapper(collection)` collects a `SpaceCollection`'s spaces. |
| `bm_harmonics` | covered | `HarmonicsMapper` | Bit for bit under INLACompat (the C library's `cos` and `sin`). |
| `bm_sum`, `bm_shift` | covered | `SumMapper`, `ShiftMapper` | Sums in order (R's `rowSums`), one input per part or a single input; shifting stages of a `PipeMapper`. |
| `bm_repeat`, `bm_repeat_indexing`, `bm_repeat_indexing_matrix` | covered | `RepeatMapper` (the indexing internal) | Contiguous and interleaved copies; mixed repeats as a `SumMapper`, as inlabru builds them. |
| `bm_reparam` | covered | `ReparamMapper` | `J B` by R's sparse product under INLACompat. |
| `bru_mapper`, `bru_mapper_define` | covered | `AbstractMapper`, `AbstractNonlinearMapper` | User mappers implement `latent_size`, `mapper_values`, `jacobian` and `mapper_offset` (affine; a component's mapper), or `mapper_value` and `mapper_jacobian` at a state (non-linear; a component's `marginal` stage, as in inlabru, where components take affine mappers). |
| `ibm_n`, `ibm_values`, `ibm_jacobian`, `ibm_eval`, `ibm_n_output` | covered | `latent_size`, `mapper_values`, `jacobian`, `mapper_offset`, `input_rows`; `mapper_value`, `mapper_jacobian` | The mapper interface; `mapper_value` and `mapper_jacobian` evaluate any mapper at a state as `ibm_eval` and `ibm_jacobian` do (bit for bit under INLACompat). |
| `ibm_as_taylor`, `ibm_is_linear` | covered | `linearise`, `is_linear`, `is_linear_mapper` (internal) |  |
| `ibm_eval2`, `ibm_is_rowwise`, `ibm_simplify`, `ibm_names`, `ibm_names<-`, `ibm_inla_subset`, `ibm_invalid_output`, `as_bru_mapper`, `as_bm_list`, `bru_get_mapper_safely` | n/a |  | R mapper plumbing. |
| `ibm_linear`, `bm_mesh_B`, `bru_mapper_aggregate`, `bru_mapper_collect`, `bru_mapper_const`, `bru_mapper_factor`, `bru_mapper_fmesher`, `bru_mapper_harmonics`, `bru_mapper_index`, `bru_mapper_linear`, `bru_mapper_logsumexp`, `bru_mapper_marginal`, `bru_mapper_matrix`, `bru_mapper_mesh_B`, `bru_mapper_multi`, `bru_mapper_pipe`, `bru_mapper_repeat`, `bru_mapper_scale`, `bru_mapper_shift`, `bru_mapper_sum`, `bru_mapper_taylor` | n/a |  | Deprecated aliases of the `bm_*` and `ibm_*` functions above. |

### Prediction and sampling

| inlabru | Status | Port | Notes |
|:--|:--|:--|:--|
| `predict` | covered | `predict` | `n.samples` → `n`, `seed` → `rng` (Julia's RNG: Monte Carlo summaries agree with R's statistically only); `drop`, `num.threads` n/a. A prediction of several outputs (a named tuple, or `list(...)`) gives a summary of each. |
| `generate` | covered | `generate` | Effects, `<label>_latent`, `<label>_eval(...)` (a component at other inputs; an iid component's new levels drawn with the sample's precision), hyperparameters by standardised name. |
| `bru_summarise` | covered | `summarise` | The moment estimators and the textbook Monte Carlo errors; inlabru's formulas under INLACompat. |
| `bru_forward_transformation` | covered | `normal_to_marginal` | A Distributions.jl distribution (or one per value) for R's `qfun` and parameters; R's nmath under INLACompat with INLACompatGPL, bit for bit. |
| `bru_inverse_transformation` | covered | `marginal_to_normal` | As the forward transformation. |
| `evaluate_model`, `evaluate_state`, `evaluate_effect_single_state` | n/a | `generate` | Legacy (`autodiff = "pandemic"`). |

### Spatial data and point processes

| inlabru | Status | Port | Notes |
|:--|:--|:--|:--|
| `eval_spatial` | covered | `evaluate_spatial` | `SpatialRaster` (terra; Rasters.jl's rasters and stacks with Rasters.jl loaded), `PolygonCovariate` (sf), with terra's and sf's point rules. |
| `bru_fill_missing` | covered | `fill_missing` |  |
| `fm_int` | covered | `integration_points` | Re-exported from fmesher; see the fmesher tables. |
| `sample.lgcp` | covered | `lgcp_sample` | 1-D, planar (`"triangulated"`) and on the sphere (`:triangulated`, exact on the sphere, and `:spherical`; `R`, the radius of the intensity's unit area); Julia's RNG. `"rectangle"` and `"sliced-spherical"`, other algorithms for the same processes, are left out; see the quirks above for inlabru's on the sphere. |
| `deltaIC` | covered | `delta_ic` | Fits as `name => fit` (R names them by their expressions). |
| `delta_IC`, `lgcp_IC` | covered | `delta_ic`, `lgcp_ic` | The criteria derived in the docstring; R-INLA's rows exactly, the Monte Carlo ones within their errors (Julia's RNG). A predictor without the data (an intercept) takes its value at every point, where inlabru gives `NaN`. |
| `cv_hex`, `cv_partition` | covered | `cv_hex`, `cv_partition` | terra's grid over the box of the samplers' non-convex hull (by `resolution`, or `nrows` and `ncols`, 10 each by default, as with the inlabru fork's fix 019; coloured as a chessboard or not) and sf's hexagons (grouped by column), cut to the samplers as GEOS's overlay cuts them: under INLACompat with INLACompatGPL (fmesher's hull), the grid, the pieces' order and the rings of each, bit for bit up to their order, first points and orientation. Where a sampler's vertex lies on a cell's side, its rings are cut one by one (the same region, but a ring can run along a side and back). Pieces without area are left out, where sf keeps points and lines. |
| `bincount`, `devel.cvmeasure`, `plotsample`, `point2count` | covered | `bincount`, `devel_cvmeasure`, `plotsample`, `point2count` | Binned counts against a 1-D fit's predictive quantiles (without inlabru's plot); the covariance and correlation of two parts of a prediction; a systematic plot sample cut to the region, and the counts in plots. Julia's RNG. |
| `sline`, `spoly`, `spatial.to.ppp` | n/a |  | sp and spatstat conversions. |

### SPDE helpers

| inlabru | Status | Port | Notes |
|:--|:--|:--|:--|
| `spde.posterior` | covered | `spde_posterior` | The range and variance marginals (also on the log scale) with their quantiles, and the Matérn correlation and covariance bands; to about 10⁻¹² under INLACompat (`spde_result`'s marginals are R-INLA's to a few ulps). The model's `α` rather than inlabru's fixed 2. |
| `materncov.bands` | covered | `matern_cov_bands` | ℝ¹, ℝ², circle and sphere; bit for bit under INLACompat. inlabru's swapped correlation band and its missing covariance band without variance uncertainty are corrected. |
| `inla.spde2.pcmatern_B`, `make_hierarchical_mesh_basis` | covered | `spde2_pcmatern(ReparamSpace(mesh, B); ...)`, `hierarchical_mesh_basis` | Bit for bit under INLACompat: the bases by graph distance, the model's `Bᵀ Mₖ B` (R's sparse products) and its fits, through `ReparamMapper(MeshMapper(mesh), B)`. The bases by Laplace extensions agree to rounding (about 10⁻¹⁴: Julia's sparse solvers, where R's Matrix package has its own). |
| `row_kron` | n/a |  | Deprecated (fmesher's `fm_row_kron`). |

### Options and logging

| inlabru | Status | Port | Notes |
|:--|:--|:--|:--|
| `bru_options`, `bru_options_default`, `bru_options_get`, `bru_options_set`, `bru_options_reset`, `bru_options_set_local`, `bru_options_check`, `bru_call_options`, `as.bru_options`, `local_bru_options_set` | n/a | keyword arguments | No global options; each option is a keyword (table below). |
| `bru_log`, `bru_log_abort`, `bru_log_bookmark`, `bru_log_bookmarks`, `bru_log_index`, `bru_log_message`, `bru_log_offset`, `bru_log_reset`, `bru_log_warn`, `new_bru_log` | n/a |  | inlabru's message log. |

### Plotting, tidiers, data and testing

| inlabru | Status | Port | Notes |
|:--|:--|:--|:--|
| `gg`, `gmap`, `multiplot`, `glplot`, `globe`, `plotmarginal.inla` | n/a |  | ggplot2 and rgl; with Makie, its own functions draw the package's meshes, segments, polygons, lines and fields on lattices, and `predictionband` predictions with their intervals. |
| `tidy`, `glance`, `augment` | covered | `tidy`, `glance`, `augment` | `DataFrame`s with broom's columns (`std.error`, `conf.low`, `.fitted`, ...). |
| `gorillas_sp`, `mexdolphin_sp`, `gorillas_sf_gcov` | n/a |  | Datasets; the vignettes export them as CSV. |
| `bru_safe_inla`, `bru_safe_sp`, `bru_safe_terra`, `local_basic_fixed_effect_testdata`, `local_basic_intercept_testdata`, `local_bru_safe_inla`, `local_bru_testthat_assign`, `local_bru_testthat_setup`, `local_bru_testthat_tolerances` | n/a |  | Package checks and testthat helpers. |

### S3 methods

inlabru registers 443 S3 methods for 72 generics. They are classified with
their generics above; by kind:

| Kind | Methods | Generics | Status |
|:--|--:|--:|:--|
| Mapper interface (`ibm_*`) | 160 | 14 | covered by `latent_size`, `mapper_values`, `jacobian` and `mapper_offset` (or `mapper_value` and `mapper_jacobian`) for each port mapper; the methods of missing mappers are missing with them |
| inlabru plumbing (`bru_input`, `bru_used`, `bru_is_*`, `as_bru_*`, `bru_index`, …) | 179 | 42 | as their generics above |
| `print`, `format`, `summary` | 53 | 3 | partly: `show` for `INLAResult` (runs and convergence) and the meshes only |
| `gg`, `glplot`, `plot` | 21 | 3 | n/a (ggplot2, rgl) |
| `[`, `c`, `length`, `as.character` | 19 | 4 | n/a (Julia vectors) |
| `eval_spatial` (sf, terra, stars, sp) | 6 | 1 | covered by `SpatialRaster` and `PolygonCovariate` |
| `tidy`, `glance`, `augment` | 3 | 3 | covered |
| `predict`, `generate` | 2 | 2 | covered |

## 2. fmesher functions

### Meshes

| fmesher | Status | Port | Notes |
|:--|:--|:--|:--|
| `fm_mesh_2d`, `fm_mesh_2d_inla` | covered | `mesh_2d` | Options below. The triangulations of fmesher with the fixes of the fork `ecorecipes/fmesher` (its branch `reference`, which the goldens come from) bit for bit under INLACompat (a port of its C++ mesh generator, `FmesherRCDT`). Under ExactNumerics the orientation predicates are exact and the elementary functions Julia's: the meshes agree except for nearly degenerate input (co-circular or nearly collinear points) and the extension polygons of some numbers of sides. The fork's fixes change meshes only where official fmesher goes wrong: a single `max.n.strict` limits both layers (015), a vertex into which `cutoff` merges points keeps the smallest of their `quality.spec` limits (014), a segment too short to split is no longer split (017), a vertex counts as on a constraint segment if its distance from the segment is within rounding of the coordinates (038; official fmesher's tolerance is absolute, and with coordinates in the thousands it adds crossing points at the same place for ever), and on the sphere the barycentric coordinates are gnomonic (012) and the formulas hold for any radius (032–035). Where fmesher's mesh generator never ends (planar coordinates on a scale of 1e-4) the port throws `RefinementError`, whose message suggests `exact_predicates = true`. `exact_predicates = true` (either mode) gives the fork's fixes 006 and 016, exact predicates and the in-circle determinant's sign as the Delaunay test, so meshes do not depend on the coordinates' scale; under INLACompat it gives the meshes of the fork's `fixes` bit for bit, 28 of 53 test meshes differing from the default ones (12 only in their order, 13 in under 3% of their vertices, 3 with many co-circular points in a quarter to two thirds). On the sphere (points on a sphere, or a geocentric `crs`, meshed on the unit sphere with lengths in radians) the meshes are `SphereMesh`es, bit for bit under INLACompat (20 goldens); under ExactNumerics Julia's elementary functions change the last bits of coordinates and a few vertices. Points on spheres of other radii are meshed on them (official fmesher assumes radius 1 in three formulas, and can hang). |
| `fm_rcdt_2d`, `fm_rcdt_2d_inla`, `fmesher_rcdt` | covered | `rcdt_2d`, `FmesherRCDT.fmesher_rcdt` (internal), `globe_mesh` | Bit for bit under INLACompat: `boundary` (segments), `interior`, `extend`, `refine`, `lattice`, `quality.spec`, `cutoff`. A number as `boundary` is the documented `fm_nonconvex_hull(loc, convex = boundary)` (bit for bit with INLACompatGPL) in both modes; fmesher itself fails there, as its hull now comes as `sf` (upstream report fmesher/026, fixed on the fork). `globe = k` is `rcdt_2d(; globe = k)`, bit for bit (`globe_mesh(k)` has the same points, its triangles in another order); `crs` as `mesh_2d`'s (geocentric CRSs on the unit sphere). `tv` (an initial triangulation) and `delaunay = FALSE` are missing (low). |
| `fm_delaunay_2d` | covered | `delaunay_2d` | `rcdt_2d` without refinement within the points' convex hull, R's `chull`; bit for bit under INLACompat (R's `chull` from INLACompatGPL). Without it, and under ExactNumerics, exact predicates decide which nearly collinear points are on the hull. |
| `fm_mesh_1d` | covered | `IntervalMesh` | `loc`, `interval`, `boundary` (one or a pair), `degree` 0, 1 and 2, `free.clamped`. |
| `fmesher_globe_points` | covered | `globe_points` | Bit for bit under INLACompat (the C library's `sincos`). |
| `fm_tensor` | covered | `TensorSpace` | Products of planar, sphere, 1-D and tensor spaces: `nbasis`, the manifold, `diameter`, `basis` (fmesher's order, by `fm_row_kron`) and `fem_matrices` (`cc`, `g1`, `g2`), bit for bit under INLACompat; space-time components through `MeshMapper`. |
| `fm_as_tensor`, `fm_as_tensor_list` | n/a | `TensorSpace` | R class conversions. |
| `fm_collect` | covered | `SpaceCollection` | Spaces of one kind as one space: `nbasis`, `basis` (each point's space by number or name; block diagonal) and `fem_matrices` (blocks); a component's mapper as `MeshMapper(collection)` (inlabru's `bm_fmesher`), bit for bit under INLACompat. |
| `fm_as_collect`, `fm_as_collect_list` | n/a | `SpaceCollection` | R class conversions. |
| `fm_lattice_2d` | covered | `Lattice2D` | Axes or a curvilinear grid; map `units` of the sphere; the boundary segments. Bit for bit under INLACompat. Duplicated axis values are an error under INLACompat, as in fmesher's fork (fix 009; official fmesher keeps them in `dims` and builds wrong points), and dropped under ExactNumerics. Its bilinear basis (`fm_basis`, `fm_dof`, `fm_diameter`): bit for bit under INLACompat; points outside the lattice and missing ones get zero rows, as in fmesher's fork (fix 011; official fmesher fails for them or misaligns its rows). |
| `fm_lattice_Nd` | covered | `LatticeND` | From axes, or limits and `dims` (the `fm_bbox` and `NULL` methods). Its multilinear basis (`fm_basis`, `fm_dof`): bit for bit under INLACompat (missing coordinates as for `fm_lattice_2d`). |
| `fm_subdivide` | covered | `subdivide_mesh` | Planar and sphere meshes, with `delaunay`, and each vertex's triangle and barycentric coordinates in the original mesh; bit for bit under INLACompat, with fmesher's boundary segments. |
| `fm_subset` | covered | `submesh` | Vertices and triangles (or tetrahedra) in fmesher's order, with fmesher's boundary segments. |
| `fm_components` | covered | `mesh_components` | Bit for bit under INLACompat (the parts' areas in R's arithmetic); vertices shared by parts that touch at a corner go to the last, with a warning, as in fmesher. 3-D meshes are connected through faces, with the parts' volumes. |
| `fm_mesh_intersection` | covered | `mesh_intersection` | Planar and sphere meshes and polygons or boundary segments (with holes): bit for bit under INLACompat, on the ports of fmesher's line splitting (`fm_split_lines`) and mesh generator. The mesh keeps the input mesh's CRS, as fmesher with the fork's fix 031 does. On a sphere a `Polygon` without a CRS is in longitude and latitude (the port's rule). With the fork's fixes, which INLACompat follows bit for bit, it intersects at any scale (official fmesher's tolerance for points on segments is absolute, so with coordinates in the thousands, metres in a projected CRS, it never finishes: fix 038) and on spheres of any radius (the CRS `:globe`'s, in km, where official fmesher's points where the polygon crosses edges are on the unit sphere: fixes 032 to 035); ExactNumerics gives the same meshes to rounding. |
| `fm_hexagon_lattice` | covered | `hexagon_lattice` | `edge_len`, `buffer_n` (`buffer`), `align` (`:origin`, `:bbox`, `:centroid` or a point); bit for bit on fmesher's cases. The inner buffer is an exact distance to the boundary, where fmesher's GEOS buffer approximates its arcs by polygons. |
| `fm_refine` | covered | `refine_mesh` | Bit for bit under INLACompat, planar and spherical, for meshes from `mesh_2d` and `rcdt_2d` (which record their segments, the meshes' `segments`) and meshes imported with their segments; a mesh imported from its triangles only is bounded by their boundary edges, as fmesher bounds such a mesh. |
| `fm_mesh_3d`, `fmesher_mesh3d` | covered | `TetrahedronMesh` | From given vertices and tetrahedra: fmesher's orientation and its dropping of unused vertices, the neighbours (`tetrahedron_graph`, public: `tt`, `tti`, `vv`), bit for bit; with `fem_matrices`, `mesh_sizes`, `basis`, `MeshEvaluator`, `is_within`, `bounding_box`, `diameter`, `centroids`, `mesh_components`, `submesh` and the SPDE models (`d = 3`), all bit for bit under INLACompat. |
| `fm_delaunay_3d` | missing |  | Low. Qhull's Delaunay tetrahedralisation, through the geometry package. |
| `fm_as_mesh_3d`, `fm_as_mesh_3d_list` | n/a | `TetrahedronMesh` | R class conversions. |
| `fm_mesh_components` | n/a |  | Deprecated (`fm_components`). |

`fm_mesh_2d_inla` options (`fm_mesh_2d` calls it), against `mesh_2d`:

| Option | Status | Port |
|:--|:--|:--|
| `loc` | covered | `points` (merged within `cutoff`) |
| `boundary` | covered | `boundary`: one boundary or a vector `[inner, outer]` of matrices, `Polygon`s (with holes) or `Segments`, with several parts |
| `offset`, `max.edge` | covered | `offset`, `max_edge` (one or two values; negative offsets relative to the diameter) |
| `min.angle`, `cutoff` | covered | `min_angle`, `cutoff` |
| `loc.domain`, `interior` | covered | `domain`, `interior` (`Segments`, `Polyline`s or line matrices) |
| `n` | covered | `n` (the extensions' numbers of sides) |
| `max.n`, `max.n.strict` | covered | `max_n`, `max_n_strict` (one or two values) |
| `crs` | covered | `crs`: boundaries and interior lines (`Segments` with a CRS) are transformed into it, and `points` and `domain` from `points_crs` (matrices carry no CRS); lengths are in its units, and the mesh carries it. A geocentric CRS is meshed on the unit sphere, with lengths in radians, and the mesh transformed into it. Bit for bit under INLACompat. |
| `plot.delay` | n/a | plotting |

`fm_rcdt_2d_inla`'s options are `rcdt_2d`'s (above). `fm_mesh_1d`: `loc`, `interval`, `boundary`,
`degree` (1 and 2; 0 is missing) and `free.clamped` are covered by
`IntervalMesh`.

### Boundaries and segments

| fmesher | Status | Port | Notes |
|:--|:--|:--|:--|
| `fm_nonconvex_hull`, `fm_nonconvex_hull_fm`, `fm_extensions` | covered | `nonconvex_hull`, `nonconvex_hulls` | The default method `"fm"`, with `convex`, `concave`, `resolution`, `eps`, `eps_rel`. Inputs are point sets, polygons and lines (any GeoInterface geometry, or a vector of them). For polygons and lines the hull is of their vertices, points along their edges and, in polygons, a hexagon lattice. Bit for bit under INLACompat with INLACompatGPL (R's `contourLines`), with fmesher's fork's fix 019 (a hull with `concave = 0` is a boundary, simplified with `eps_rel` too). Method `"sf"` (GEOS buffers) is missing (low; section 4). |
| `fm_simplify`, `fm_simplify_helper`, `fm_segm_contour_helper` | covered | `simplify_segments`, `simplify_curve`, `contour_segments` (the last two public, not exported) | Bit for bit under INLACompat. |
| `fm_segm`, `fm_segm_join`, `fm_segm_split`, `fm_is_bnd`, `fm_is_bnd<-`, `fm_as_segm` | covered | `Segments`, `join_segments`, `split_segments`, `s.boundary`, `Segments(s; boundary)`, `Segments(::Polygon)`, `Segments(::Polyline)`, `Segments(geometry)` | `polygons(s)` turns boundary segments into polygons (`fm_as_sfc`). Any GeoInterface polygon or line converts, as `sf` geometries do in fmesher. The parts of boundary segments split by group are boundary segments, as in fmesher's fork (fix 020; official fmesher makes them interior). |
| `fm_as_segm_list` | n/a | `Vector{Segments}` | R list conversion. |
| `fm_bbox` | covered | `bounding_box` | Meshes (a sphere's trailing coordinates of zero range dropped, as fmesher drops them; 3-D meshes), points, segments, lattices and polygons. |
| `fm_as_bbox`, `fm_as_bbox_list` | n/a |  | R class conversions. |
| `fm_nonconvex_hull_inla`, `fm_nonconvex_hull_inla_basic` | n/a |  | Deprecated (`fm_nonconvex_hull`). |

### Function spaces and evaluation

| fmesher | Status | Port | Notes |
|:--|:--|:--|:--|
| `fm_basis`, `fm_basis_mesh_1d`, `fm_basis_mesh_2d` | covered | `basis`, `basis_derivatives` | Bit for bit under INLACompat (`FmesherLocator`, and `TetrahedronLocator` on 3-D meshes). Derivatives (`derivatives = TRUE`) via `basis_derivatives`: `dA` and `d2A` on 1-D meshes of degree 0, 1 and 2, `dx`, `dy` and `dz` on planar and sphere meshes, bit for bit under INLACompat. Both numerics follow fmesher's fork's fixes 001 to 003 (degree-2 derivatives and cyclic rows), 007 (points on edges), 012 (gnomonic coordinates on the sphere) and 027 (zero degree-0 derivative rows at points nearest an end knot). |
| `fm_evaluator`, `fm_evaluate`, `fm_evaluator_lattice` | covered | `MeshEvaluator`, `evaluate_field` | Planar, sphere (on `longlat`, `longsinlat` and `mollweide` maps) and 1-D meshes, at points or on a lattice, and 3-D meshes at points; bit for bit under INLACompat (vignette 52 builds its grid so); with `crs`, points and lattices in another CRS than the mesh's are transformed into it (bit for bit, with Proj.jl), and a lattice in `crs` covers a planar mesh's vertices in `crs` (fmesher's fork's fix 025). |
| `fm_pixels` | covered | `pixels` | `dims`, `xlim`, `ylim`, `minimal`; `mask`: the mesh or polygons (as `sf::st_covered_by`, exactly); `format`: `:dataframe` (fmesher's `"sf"`), `:raster` (`"terra"`, with Rasters.jl: a `Raster` of the pixels kept, its cells fmesher's and its extent to rounding) or `:lattice` (the grid and its mask, for `"sp"`). Bit for bit under INLACompat. |
| `fm_raw_basis`, `fmesher_spherical_harmonics`, `fmesher_spherical_bsplines`, `fmesher_spherical_bsplines1` | covered | `raw_basis` | Basis covariates for non-stationary models (R-INLA's `inla.mesh.basis`): spherical harmonics (`rotation_invariant` or not) and B-splines on sphere meshes (`knots = :uniform_area` or `:uniform_latitude`), planar and 1-D meshes; bit for bit under INLACompat (the C library's trigonometry). On a sphere of radius other than 1 the B-splines are taken at `z` on the unit sphere, as in fmesher's fork (fix 028; official fmesher takes the unscaled `z`). |
| `fm_bary`, `fm_bary_loc`, `fm_bary_simplex`, `fmesher_bary` | covered | `barycentric_coordinates`, `barycentric_points`, `simplices` (public, not exported) | Planar and sphere meshes, 1-D meshes (`method`, `restricted`, cyclic), 2-D and N-d lattices and collections; bit for bit under INLACompat, with fmesher's fork's fixes 011, 012, 039 and 040. Points outside a lattice, missing points and points of no space in a collection have no simplex (official fmesher fails for them or misaligns its rows), sphere coordinates are gnomonic, and in a cyclic 1-D mesh's wrapping interval `fm_bary_loc` takes the interval's end (official fmesher the first knot). |
| `fm_is_within` | covered | `is_within` | fmesher's point location under INLACompat. |
| `fm_contains` | covered | `mesh_contains` | The triangles (by centroid) or vertices of a mesh in each polygon; polygons with a CRS by s2's rules on sphere meshes. Bit for bit under INLACompat. |
| `fm_vertices` | covered | `mesh.vertices` |  |
| `fm_centroids` | covered | `centroids` | Planar, sphere (projected onto the sphere) and 3-D meshes, in R's arithmetic. |
| `fm_dof` | covered | `nbasis` | Meshes, lattices and tensor spaces. |
| `fm_diameter` | covered | `diameter` (public, not exported) | Planar, 1-D, sphere and 3-D meshes, planar lattices, tensor spaces (`multi`) and point sets (planar). |
| `fm_manifold`, `fm_manifold_dim`, `fm_manifold_get`, `fm_manifold_type` | covered | `manifold`, `is_manifold`, `manifold_dim`, `manifold_type` (public, not exported) | As symbols (`:R2`, `:S1`). `fm_manifold(x, type)` is `is_manifold(x, types...)`. A `SpaceCollection` of spaces on different manifolds, which `fm_collect` refuses, has none (`nothing`). |
| `fm_vertex_projection` | covered | `vertex_projection` (internal) | `method = :stable`. |
| `fm_row_kron` | covered | `KroneckerMapper`, `basis(...; group, replicate)` | Internal. |
| `fm_sizes` | covered | `mesh_sizes` | Triangle areas, edge lengths and vertex areas, by fmesher's R (`method = :r`) or C++ (`:cpp`) computation, geodesic on the sphere; on 3-D meshes the tetrahedra's volumes, face areas and edge lengths and the vertices' volumes (fmesher's R); bit for bit under INLACompat. |
| `fmesher_bary3d` | covered | `barycentric_coordinates(mesh::TetrahedronMesh, points)`, `TetrahedronLocator` (internal) | fmesher's `TetraLocator`: its bounding-box trees' order and barycentric coordinates, bit for bit under INLACompat; ExactNumerics takes the tetrahedron in which a point is most interior, with exact zeros on faces. On 3-D meshes `simplices` and `barycentric_points` are `fm_bary_simplex` and `fm_bary_loc`, bit for bit. |

### FEM and SPDE helpers

| fmesher | Status | Port | Notes |
|:--|:--|:--|:--|
| `fm_fem`, `fmesher_fem` | covered | `fem_matrices` | `c0`, `c1`, `cc` and `g1`, `g2`, … of any `order` on planar, sphere and 1-D (degree 0, 1 and 2, with `g01`, `g02`, `g12`) meshes, `c0`, `g1` and `g2` (fmesher's R, up to order 2) and the consistent `c1` (which fmesher lacks) on 3-D meshes, with the 2-D extras (`b1`, `k1`, …, `va`, `ta`) and `aniso = (γ, v)` (`g1aniso`, …), as fmesher computes them: bit for bit under INLACompat, with its fork's fixes 001 to 004 for degree 2 (the wrapping interval of a cyclic mesh included). fmesher documents the anisotropic operator as `γI + vvᵀ` but uses `γ²I + vvᵀ`; so does the port. |
| `fm_qinv` | covered | `selected_inverse`, `taucs_qinv` (internal) |  |
| `fm_matern_precision`, `fm_matern_sample`, `fm_covariance`, `fm_sample` | covered | `matern_precision`, `matern_sample`, `qcovariance`, `qsample` | Precisions on planar, sphere and 1-D meshes for integer `alpha` (bit for bit under INLACompat; ν = 0 is an error, as in fmesher's fork, fix 029, where official fmesher returns NaN); samples (checked by their moments: R's random numbers are not reproduced); covariances of projected fields, and `partial = TRUE` (`qinv`). |

### Integration

| fmesher | Status | Port | Notes |
|:--|:--|:--|:--|
| `fm_int`, `fm_int_mesh_2d`, `fm_int_mesh_2d_core`, `fm_int_multi_sampler`, `new_fm_int` | covered | `integration_points` | 1-D, planar (polygons, lines, points, multipoints) and sphere meshes (polygons and points), discrete domains, products and multi-sampler tables; samplers with a CRS (`Polygon(...; crs)`): points transformed into a polygon's CRS and contained by s2's rules for longitude and latitude (geodesic edges, the smaller region), lines into the mesh's. Bit for bit under INLACompat, with Proj.jl for CRSs, and with fmesher's fork's fixes 005 (a cyclic 1-D mesh's `"direct"` rule covers the wrapping interval), 008 and 037 (line samplers on sphere meshes weighted by the arcs' lengths on the mesh's sphere, where official fmesher takes half of them for lines without a CRS and kilometres on the WGS 84 ellipsoid for lines with one). `fm_lattice_2d` and `SpatRaster` domains, which fmesher 0.8.0.9005 does not implement ("not yet implemented"): the port's own rules on `Lattice2D` (bilinear: a quarter of each cell's area per corner, samplers by subdivision) and `SpatialRaster` (cell centres weighted by cell area; Rasters.jl's rasters too), checked against exact integrals. |
| `fm_cprod` | covered | `integration_points` on a vector of domains |  |
| `fm_split_lines`, `fmesher_split_lines` | covered | `split_lines`, `split_at_edges` (internal) | fmesher's path tracing (`trace_path_new`), bit for bit under INLACompat, also along edges and through vertices, on planar and sphere meshes. |
| `fm_block`, `fm_block_eval`, `fm_block_log_weights`, `fm_block_logsumexp_eval`, `fm_block_weights` | covered | `block_matrix`, `block_sum`, `block_log_weights`, `block_logsumexp`, `block_weights` | Bit for bit under INLACompat (R's exp and log are the C library's, the sums in row order). |
| `fm_block_log_shift`, `fm_block_prep` | n/a |  | Their internal steps. |

`fm_int` options: `domain`, `samplers` and `name` are the domain pairs and
samplers of `integration_points`. In `int.args`, `method` is `method`, and
`nsub1` and `nsub2` are `nsub1` (1-D domains, default 30) and `nsub2` (2-D
domains and the cells of lattices, default 9), separately for each domain
of a product; the deprecated `nsub` sets both, as in fmesher. Bit for bit
under INLACompat.

### Coordinate reference systems

| fmesher | Status | Port | Notes |
|:--|:--|:--|:--|
| `fm_crs`, `fm_crs<-`, `fm_crs_oblique`, `fm_crs_oblique<-`, `fm_wkt`, `fm_proj4string`, `fm_crs_is_identical`, `fm_crs_is_null`, `fm_wkt_predef` | covered | `CRS`, `crs` (GeoInterface's), `set_crs`, `CRS(crs; oblique)`, `crs.oblique`, `crs.wkt`, `proj4string`, `==`, `nothing`, `PREDEFINED_CRS` | A `CRS` is a GeoFormatTypes CRS format, and `CRS(format)` reads GeoFormatTypes values (GeoInterface geometries' CRSs). WKT2 texts and the predefined CRSs need nothing more; EPSG codes and PROJ strings need Proj.jl (the package extension `INLAProjExt`). Under INLACompat strings are read as `fm_crs` reads them, through their PROJ string if that is the same CRS (fmesher's fork's fix 022; official fmesher always takes it, which drops the datum of e.g. `"EPSG:27700"`). |
| `fm_transform` | covered | `transform_crs` | Points, meshes (to a `SphereMesh` or `TriangleMesh` by the manifold), segments, lattices, polygons, lines; oblique rotations, changes of radius through the unit sphere, bounds and wrapped longitudes. Bit for bit under INLACompat with Proj.jl (R's sf on PROJ 9.5.1 against PROJ 9.9), with fmesher's fork's fixes 023 and 024: the path through the unit sphere only for spheres (official fmesher takes it between any ellipsoids of different radii, dropping the datum shift, ~100 m from WGS 84 to the British National Grid), and polygons' and lines' vertices transformed as points (official fmesher uses `st_transform`, without oblique rotations and changes of radius). |
| `fm_crs_bounds`, `fm_crs_is_geocent`, `fm_crs_projection_type`, `fm_crs_get_ellipsoid_radius`, `fm_crs_set_ellipsoid_radius`, `fm_ellipsoid_radius`, `fm_ellipsoid_radius<-`, `fm_crs_get_lengthunit`, `fm_crs_set_lengthunit`, `fm_length_unit`, `fm_length_unit<-`, `fm_wkt_get_ellipsoid_radius`, `fm_wkt_set_ellipsoid_radius`, `fm_wkt_get_lengthunit`, `fm_wkt_set_lengthunit`, `fm_wkt_is_geocent`, `fm_wkt_projection_type`, `fm_wkt_unit_params`, `fm_wkt_as_wkt_tree`, `fm_wkt_tree_as_wkt`, `fm_wkt_tree_get_item`, `fm_wkt_tree_set_item`, `fm_wkt_tree_projection_type`, `fm_crs_detect_manifold`, `fm_detect_manifold` | covered | `crs_bounds`, `is_geocentric`, `projection_type`, `ellipsoid_radius`, `set_ellipsoid_radius`, `length_unit` (unit names), `set_length_unit`, `wkt_tree`, `wkt_text`, `wkt_item`, `set_wkt_item`, `detect_manifold` | On a CRS or a WKT text; fmesher's results character for character (its WKT parser, R's 15 digits), with no PROJ. |
| `fm_CRS` | n/a | `CRS` | sp's `CRS` class. |
| `fm_mesh_2d_map`, `fm_mesh_2d_map_lim` | covered | `mesh_2d_map`, `map_limits` (public, not exported) | The `longlat`, `longsinlat` and `mollweide` maps of the sphere, both ways; bit for bit under INLACompat (the C library's trigonometry). |
| `fm_crs_graticule`, `fm_crs_plot`, `fm_crs_tissot` | n/a |  | Plotting. |

### Conversions

| fmesher | Status | Port | Notes |
|:--|:--|:--|:--|
| `fm_as_fm`, `fm_as_mesh_2d`, `fm_as_mesh_2d_list`, `fm_as_mesh_1d`, `fm_as_mesh_1d_list`, `fm_as_lattice_2d`, `fm_as_lattice_2d_list`, `fm_as_lattice_Nd`, `fm_as_lattice_Nd_list`, `fm_as_sfc`, `fm_as_list`, `fm_list` | n/a | `TriangleMesh(loc, tv)`, `SphereMesh(loc, tv)`, `IntervalMesh(loc; ...)`, `Lattice2D(x, y)` | R class conversions; meshes are imported from their vertices and triangles, lattices from their axes. |
| `fm_as_dgCMatrix`, `fm_as_dgTMatrix`, `fm_as_unpackedMatrix`, `fm_as_fmesher_sparse` | n/a | `SparseMatrixCSC` | Matrix package classes. |
| `fm_unify_coords`, `fm_store_points`, `fm_zm`, `fm_zm_input`, `fm_zm_target` | n/a |  | Coordinate format plumbing. |

### Plotting and utilities

| fmesher | Status | Port | Notes |
|:--|:--|:--|:--|
| `geom_fm`, `plot_rgl`, `lines_rgl`, `fm_generate_colors` | n/a |  | ggplot2 and rgl. |
| `fm_assess` | covered | `mesh_assessment(mesh, range; method = :fmesher)` | Also `alpha` and `dims`. Returns fmesher's columns, `sd_bound` included, as a `DataFrame`. The default stays R-INLA's `inla.mesh.assessment` (not deprecated), which is bit for bit. fmesher's standard deviations agree to about 1e-14: its `fm_qinv` inverts by CHOLMOD's factorisation, and the port uses its own selected inversion. |
| `fm_call_stack`, `fm_caller_name`, `fm_try_callstack`, `fm_safe_sp`, `local_fm_testthat_assign`, `local_fm_testthat_setup`, `local_fm_testthat_tolerances`, `fmexample_sp` | n/a |  | Utilities, testthat helpers and example data. |

## 3. `bru_options` entries

| Option | Default | Status | Port |
|:--|:--|:--|:--|
| `bru_verbose` | 0 | covered | `verbose` (1: each INLA run and the convergence check; 3: each step); `iteration_log(fit)` keeps every message |
| `bru_verbose_store` | `Inf` | n/a | the message log |
| `bru_max_iter` | 10 | covered | `max_iter` |
| `bru_run` | `TRUE` | partly | `BruModel(components, observations)` builds the model without fitting |
| `bru_initial` | none | covered | `initial`: latent values by label, or a previous fit to continue (`refit`); inlabru's own `bru_initial = <bru fit>` stops (see the quirks above) |
| `bru_int_args$method` | `"stable"` | covered | `method = :stable` or `:direct` |
| `bru_int_args$nsub1`, `$nsub2`, `$nsub` | 30, 9, unset | covered | `nsub1`, `nsub2`, `nsub` (`observation` and `lgcp`) |
| `bru_method$autodiff` | `"fullchain"` | covered | the fullchain linearisation; `"pandemic"` (legacy) is not planned |
| `bru_method$agg` | `"fullchain"` | covered | the fullchain aggregation (`inlabru_aggregate` under `INLACompat`); `"pandemic"` is not planned |
| `bru_method$finite_diff` | `"forward"` | n/a | never read by inlabru; under `INLACompat` the port takes inlabru's forward differences, under `ExactNumerics` exact derivatives (ForwardDiff) |
| `bru_method$taylor` | `"pandemic"` | n/a | never read by inlabru |
| `bru_method$search` | `"all"` | covered | `LineSearch(; finite, contract, expand, optimise)`; `line_search = nothing` for none |
| `bru_method$factor` | `(1 + √5)/2` | covered | `LineSearch(; factor)` |
| `bru_method$rel_tol` (`stop_at_max_rel_deviation`) | 0.1 | covered | `rel_tol` |
| `bru_method$max_step` | 2 | covered | `LineSearch(; max_step)` |
| `bru_method$line_opt_method` | `"onestep"` | covered | `LineSearch(; full = true)` for `"full"` |
| `bru_compress_cp` | `FALSE` | covered | `compress` (`observation` and `lgcp`) |
| `bru_debug` | `FALSE` | n/a | development switch |
| `bru_compat_pre_2_14_enable` | `TRUE` | n/a | R API compatibility |
| `E`, `Ntrials` | 1 | covered | observation defaults |
| `control.compute` | `config = TRUE`, `control.gcpo` | covered | `dic`, `waic`, `cpo`, `po`, `gcpo` (`GCPOOptions`, combined with the observation models' `control_gcpo`); joint samples are always available (`posterior_sample`) |
| `control.inla` | `int.strategy = "auto"` | partly | `design` (default `GridDesign()`, R's `"auto"`), `cmin`, `vb`; R-INLA's other `control.inla` options are not keywords of `bru` |
| `control.fixed` | `expand.factor.strategy = "inla"` | n/a | factors are `FactorMapper` components; priors are `mean_linear` and `prec_linear`, as inlabru advises; its `cdf` is `cdf` |
| other `inla()` options | — | partly | `quantiles`, `cdf`, the criteria, `lincomb` (`lincombs`, by component label), `selection`, and `control.mode` (`control_mode`: `theta`, `fixed`) for every run, bit for bit under INLACompat; `control.predictor` and R-INLA's other options are not passed through |

## 4. Prioritised gaps

Effort: **S** up to a day, **M** two to five days, **L** one to three
weeks, for a developer who knows the port, including goldens where
`INLACompat` parity applies. "Bitwise" means that `INLACompat` parity looks
feasible.

| Priority | Gap | Where | Effort | Notes |
|:--|:--|:--|:--|:--|
| Low | `fm_nonconvex_hull(method = "sf")`: hulls as GEOS buffers (`sf::st_buffer`) | `src/spde/nonconvex_hull.jl` | M | GEOS is LGPL, so this would be a LibGEOS.jl package extension, or a port of GEOS's buffer algorithm. `"sf"` computes the same closing as `"fm"`: a buffer by `convex + concave`, then by `-concave`. It does so with GEOS's polygonal buffers (64 segments a quarter circle) and Douglas–Peucker simplification, where the default `"fm"`, which is covered, uses a lattice. |
| Low | 3-D Delaunay tetrahedralisations (`fm_delaunay_3d`, Qhull through the geometry package) | `src/spde/mesh_3d.jl` | M | `fm_mesh_3d` and everything on it are covered. A possible extension through a Julia Qhull wrapper, with the R geometry package for goldens. |
| — | `bru_method$autodiff` and `$agg` = `"pandemic"` | — | — | Legacy; not planned. |
