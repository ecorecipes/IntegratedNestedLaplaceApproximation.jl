```@meta
CurrentModule = IntegratedNestedLaplaceApproximation
```

# Design notes

The decisions behind the package's design, which the code's comments cite.

## Two numerics

Every fit takes its numerics ([Numerics and parity](@ref)):

* `ExactNumerics()`, the default, computes what R-INLA approximates exactly
  where that is cheap: log-likelihoods and their derivatives, summaries of
  marginals by quadrature instead of R-INLA's 45-point tabulation, the
  integration over the hyperparameters, and a mode search that restarts when
  a design point beats the mode.
* `INLACompat()` follows R-INLA's algorithm, not only its approximations:
  the same evaluation sequence and warm starts, the same optimiser path
  (R-INLA's own optimiser, ported as [`INLAOptimizer`](@ref)) and Hessian
  stencil, the same integration designs, variational Bayes correction and
  tabulated marginals, the same stopping rules, tables, fast special
  functions and finite-difference steps, and R's arithmetic where R
  computes. Its results should then agree with R-INLA's to within a few
  units in the last place: a larger difference means that a step of the
  algorithm has not been matched yet. R-INLA's "integration" marginal
  likelihood, with its design-dependent offsets, is part of its
  approximation, so `INLACompat` keeps it. R writes initial values, fixed
  hyperparameters and prior parameters to R-INLA's program with 7
  significant digits, and `INLACompat` rounds them in the same way. Bit
  parity is with R-INLA's reference build for macOS on arm64.

Fits run BLAS on one thread inside the package, so that their results do
not depend on the BLAS or Julia thread counts.

## Upstream bugs

R-INLA's bugs are fixed under both numerics: `INLACompat` follows R-INLA
with the fixes of the fork [ecorecipes/r-inla](https://github.com/ecorecipes/r-inla),
not the official program, where the two differ. fmesher's and inlabru's bugs
are fixed in the same way, with their forks
[ecorecipes/fmesher](https://github.com/ecorecipes/fmesher) and
[ecorecipes/inlabru](https://github.com/ecorecipes/inlabru), so that
`INLACompat`'s fits use the fixed packages' meshes, bases and integration
points. The test suite's goldens come from the forks' fixed builds
(`test/reference/README.md`), and emulate the official programs only where
a test still needs them (`test/rinla_bugs.jl`). [Upstream bugs and fixes](@ref)
lists the bugs by number, with the forks' branches that fix them, which the
comments cite (`fix/NNN-description`).

## The GPL companion

The package is MIT-licensed. What derives from GPL code (GSL's and R's
algorithms, R's and inlabru's arithmetic, and the compiled C of R's nmath
and of R's FFT) is a separate package, INLACompatGPL, under
GPL-3.0-or-later. The package defines hooks with MIT implementations, and
one package extension, loaded with the companion, overrides them. So:

* `ExactNumerics()` never needs the companion;
* `INLACompat()` reaches R-INLA's results bit for bit only with the
  companion loaded (`using INLACompatGPL`). Without it, it refuses, unless
  opted in to the MIT implementations (`INLACompat(fallbacks = true)`),
  which agree with R-INLA only approximately ([Numerics and parity](@ref),
  "How close without the companion").

## Code and dependencies

* No C code: R-INLA's numerical kernels (its sparse Cholesky factorisation,
  METIS's ordering, the summation orders and maths functions of its build)
  are ported to Julia. Only `INLACompat` calls a C library, the platform's
  maths library, where R-INLA's build calls it; `ExactNumerics` never does.
* Dependencies are standard, lean packages (Distributions.jl, ForwardDiff,
  SpecialFunctions, Tables and DataFrames, ...); plotting and rasters are
  package extensions. inlabru is GPL-licensed, so its features are written
  from their algorithms and documentation, and what follows its arithmetic
  is in the companion.

## One front end

`inla(formula, data)` fits R-INLA's models, and `inla(effects,
observations...)` inlabru's: several observation models sharing effects,
predictors that are not linear in them, and point processes. `bru` and
`lgcp` remain, as inlabru's names. Both kinds of model are written with
[`@inlaformula`](@ref) ([Fitting models](@ref)). The macro front ends of the
first versions (`@inla`, `@bru`, `@bru_obs`, ...) are deprecated and will be
removed before version 1.0.

## Likelihood families

A likelihood family is one object, from which the package derives its
log-likelihood's derivatives, its criteria (CPO, PIT, DIC, WAIC), censored
and truncated responses, fitted values and predictive draws. Users write
`Family(name; distribution or logpdf, ...)`; the package's own families use
a small type-based interface. Every built-in family uses it, and parity
with R-INLA is shown both by expressing R-INLA's families in it and against
R-INLA's `cloglike` ([Adding a likelihood](@ref),
[Family parity with R-INLA](@ref)).

## Public names

The public names follow Julia's conventions, with the module as namespace:

1. no `inla_`, `bru_` or `fm_` prefixes (`import
   IntegratedNestedLaplaceApproximation as INLA` qualifies them as R does);
   a name that would clash gets a more specific word, not a prefix;
2. one name per concept, its variants methods chosen by the arguments'
   types;
3. methods of existing functions before new names: StatsAPI's for fits
   (`coef`, `confint`, `predict`, ...), Base's, Random's and
   Distributions' for collections and distribution-like objects (`rand`,
   `vcat`), GeoInterface's for geometries and coordinate reference systems;
4. Julia's case and grammar: types in UpperCamelCase, functions in
   lowercase snake\_case, verbs for functions that compute or transform,
   nouns for queries, objects from their types' constructors;
5. R's names are found through the documentation: every docstring names
   its R counterpart, and the coverage pages map R's names to the
   package's;
6. the workflow is exported; the engine's names (Laplace approximations,
   precision matrices, designs, likelihood internals), the geometry types
   and the deprecated macros are `public` but not exported.

Renamed functions keep their former names as deprecated aliases until
version 1.0 ([Front end](@ref), "Renamed functions").

## Scope

The package implements R-INLA's default `compact` inference mode. Its legacy
`classic` and `twostage` modes are out of scope, so options that only they
read are not applicable.

## Licences and publication

The package is MIT-licensed, except the files derived from fmesher, which
stay under fmesher's Mozilla Public License 2.0 inside it, each with a
header, all listed in `NOTICE` ([Licences](@ref)). The companion
INLACompatGPL and its library `INLACompatGPL_jll` are separate packages under
GPL-3.0-or-later. The three repositories are public under
github.com/ecorecipes and registered in ecorecipes/EcorecipesRegistry.
Continuous integration runs on GitHub-hosted runners; the parity suite with
the companion runs on macOS arm64, and as the goldens are committed, CI
needs no R.

## Testing

`Pkg.test()` runs the suite, which compares the package with golden files
from R-INLA, fmesher and inlabru, committed as JSON so that it never needs R
(`test/reference/README.md` describes how they are made: deterministic runs
of the fixed builds, one thread, the TAUCS solver). The suite runs with the
companion, and without it (`INLA_TEST_GPL=false`), where each parity check
of `INLACompat` has a tolerance measured without the companion
(`parity(tol, standalone)` in `test/golden.jl`) or runs with the companion
only. `INLA_TEST_FILES` selects test files, and `test/impact/affected.jl`
selects those that a change affects, from a coverage map of the suite
(`test/impact/README.md`). The opt-in groups for the Makie and Rasters.jl
extensions run with `julia test/optional/runtests.jl plots rasters`.
`julia dev/check_public_refs.jl`, which CI runs too, checks that the code
and docs cite only public sources.
