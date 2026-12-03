# Renaming the public names, phase (b): deprecating the former names

Phase (a) added the new names beside the former ones: their methods in
`src/frontend/api_names.jl` (most of them forwarders), the StatsAPI methods
in `src/frontend/statsapi.jl`, and inlabru's names, whose implementations
the bru agent renamed, leaving the former names as forwarders in
`src/bru/inlabru_names.jl`. Phase (b) deprecated the former names and moved
every use to the new ones. `renames.jl` is the table; `rename.jl` does the
mechanical part, and can run again on a tree it has already renamed:

    julia dev/api_rename/rename.jl            # the occurrences of each former name, per file
    julia dev/api_rename/rename.jl --apply    # rewrite the uses, list what is left, --check
    julia dev/api_rename/rename.jl --check    # fail on a method, forwarder or call of a former name

## Bringing a branch across

For a branch begun before phase (b):

1. Merge main. In conflicts that are only renames, take your side: the
   script renames it next. In `src/IntegratedNestedLaplaceApproximation.jl`,
   take main's side and add your own new exports again.
2. `julia dev/api_rename/rename.jl --apply` renames your new uses of former
   names, deletes any forwarder `new(args; kwargs...) = old(args;
   kwargs...)` you added, realigns the lines that continue a renamed call,
   and lists the occurrences left.
3. Edit those by hand (see below) until `julia dev/api_rename/rename.jl
   --check` passes.
4. Run the selector, `test/impact/affected.jl --run`. `Pkg.test` runs with
   `--depwarn=yes`, and the gate flags the deprecation warning of any former
   name still called.

## What --apply does

* It deletes the forwarders that the renamed implementations replace, in
  every file of the package (src, ext, the companion's src): each
  `new(args; kwargs...) = old(args; kwargs...)` of a `:name` rename, with
  its docstring unless that documents the methods after it. It also deletes
  `inlabru_names.jl`.
* In the package's code (and gpl/'s notes) it gives the implementations and
  their uses the new names (`:name`), or an internal name that the new
  names' methods call (`:internal`: `refit`'s `bru_refit` and `inla_refit`,
  `delta_ic`'s two, `observation`'s `bru_observation` and `cp_observation`,
  `INLAStack`'s `build_stack`, ...). The extensions' methods follow
  (`INLA.eval_spatial(r::AnyRaster, where)` becomes
  `INLA.evaluate_spatial(...)`), and so do the companion's hook methods.
* In the tests, docs, vignettes' sources, examples, ci and dev scripts it
  rewrites the uses: the same calls under the new names, and the patterns
  of `renames.jl` for the other call shapes (`inla_stack(; ...)` →
  `INLAStack(; ...)`, `inla_stack(a, b)` → `vcat(a, b)`, `stack_A(s)` →
  `s.A`, `cp_obs(; ...)` → `observation(nothing; family = :cp, ...)`,
  `spde_make_index(name, nbasis(mesh))` → `basis(mesh, name)`, ...).
* It moves the lines that continue a call under its opening bracket as far
  as the rename moved the bracket.
* It writes and includes `src/frontend/deprecated_names.jl`. It drops the
  former names from the export lists, makes the 53 engine names `public`
  instead of exported, and makes the deprecated macros and the geometry types
  (`Polygon`, `Polyline`, `MultiPoint`) `public` where they were exported.

It leaves alone the names of R's, inlabru's and fmesher's own functions:
"inlabru's `bru_obs`" (or "inlabru's `a`, `b` and `c`"), the phrases in
`R_PHRASES`, the first column of the coverage pages' tables and of the
tables whose header names R, R-INLA, inlabru, fmesher or the former names,
and the vignettes' R versions. Bare words in prose are left alone too.

## What --check checks

* No file of the package (src, ext, the companion's src) defines a method
  of a former name: the deprecations do.
* None forwards a new name to a former one, and no method calls its own
  function with its own arguments, as a forwarder does once renamed
  (`new(x) = new(x)` recurses forever).
* No code but the deprecations' test calls a former name: `old(...)`,
  `old.(...)`, `INLA.old`, `using M: old`, or `f(old, ...)`, in the
  package, the tests, the examples and the scripts.

## By hand

The script lists what it cannot rewrite:

* the uses of a joint marginal's functions on fits
  (`joint_marginal_sample(fit, n)` → `rand(fit.selection, n)`,
  `transform_joint_marginal(j, A)` → `transform_marginal(A, j)`,
  `joint_marginal_summary(fit)` → `summarise(fit.selection)`),
  `spde_make_index(name, n)` with a count, `spde_make_block_A` with
  keywords, `cp_obs` with a predictor, and a former name passed as a value
  (`MethodError(reproject, ...)`);
* former names in prose, where they name the package's functions, and
  testset titles;
* the public names that are no longer exported, in vignettes, examples and
  docs (`using IntegratedNestedLaplaceApproximation: Polygon, laplace`).

## The last prefixed names (on main 7dfc534)

A sweep of the exported and public names found three more with a library
prefix, now rows of the table: the Makie extension's `bru_convergence_plot`
and `bru_timings_plot` (`convergence_plot` and `timings_plot`: they return
multi-panel Figures, so plain functions rather than Makie recipes), and the
engine's `inla_summary`, R-INLA's tabulated summary of a marginal beside
`exact_summary` (`tabulated_summary`; public, so its alias is public and not
exported). No identifier has R's dots. The `INLA`/`Bru` type names, `inla`,
`bru`, `rinla_family`, `rinla_link` and `geobugs2inla` name the libraries
on purpose. `--apply` now gives a rename its new name in the export and
`public` statements when nothing declared the new name yet, and finds
former names in `using M: ...` lists that span lines. The opt-in groups
(`test/optional/runtests.jl plots rasters`) check at run time, with their
extensions loaded, that every former name is a deprecation only.

## Arguments the former names took (on main bf4f6f4)

A comparison of the former names' methods at a377da0 with the new names'
(each signature and its keywords, `hasmethod`) found the calls that phase
(b)'s rewrite or the aliases pass to methods that refuse them:

* `spde_make_index("field", n)`, rewritten as `basis(mesh, "field")`: the
  `basis(mesh, name)` methods took a `Symbol` only; they take R-INLA's
  string names too.
* `spde_make_A` took any mesh: `basis(mesh, points; group, replicate, ...)`
  and `basis(mesh; ...)` now route R-INLA's keywords for lattices, tensor
  spaces and reparametrised spaces as for SPDE meshes.
* `delta_IC` took any Tables.jl tables and `deltaIC` any pairs; `delta_ic`
  sorts pairs by their values, and with nothing to compare is an
  ArgumentError, as before.
* `joint_marginal_sample` took any integer count; so does `rand` of a joint
  marginal.
* `transform_joint_marginal(joint, A)`'s order under the new name,
  `transform_marginal(joint, A)`, is a deprecation of the new order.
* `split_groups(s; numerics)`: fmesher's fixed split no longer depends on
  the numerics, so the alias drops the keyword.

The others differ by design, and their aliases bridge them: `cp_obs(; ...)`,
`inla_stack(stacks...)` (`vcat`), `spde_make_block_A(A, block)`
(`basis(A; block)`), and the joint marginals' functions of fits
(`fit.selection`).

## Phase (b) on main a377da0

`--apply` rewrote 113 files and deleted the forwarders of `api_names.jl`
and of `src/spde/geointerface.jl`. By hand: the tests above,
`test_api_names.jl` (each former name warns, `@test_deprecated`, and gives
the new name's result; every method of a former name is a deprecation; the
engine names, geometry types and macros are public, not exported),
`test/public_names.jl` (the tests' imports of the public names), the
internal implementations' docstrings (moved to the public methods'), the
docs (the API page's "Renamed functions", the guides' imports and
`CurrentModule`), the vignettes' and examples' imports, and the README.
