# Running part of the test suite

The full suite takes 25-50 min in each of its two configurations, with
INLACompatGPL (`julia --project=. -e 'using Pkg; Pkg.test()'`) and without it
(`INLA_TEST_GPL=false`). It remains the gate for every merge to main. For
development runs, the suite can run some of its test files: those a change
affects, or all but the slow ones; and the standalone run can leave out the
testsets that compute what they compute with the companion. Docs:
docs/src/design.md.

Prefix Julia commands with `JULIA_MAX_NUM_PRECOMPILE_FILES=100`: the
checkouts that share the depot otherwise evict each other's precompiled
package (Julia keeps 10 versions), and each test run recompiles it (5-20
min). The scripts here set it for the processes they start. Julia opens every
cache of a package when it loads it, and each test run's recompiled cache is
a new file, so the old ones pile up: `julia test/impact/prune_caches.jl`
(`--dry-run` to see) keeps the newest cache of each checkout and flags of the
package, its extensions and the companion, and deletes the others. Run it
after rebuilding the map, or whenever loading the package slows down.

## Selecting test files

Every test file of `test/runtests.jl` goes through `include_test`
(`include_test.jl`), which reads these variables:

| Variable | Effect |
|---|---|
| `INLA_TEST_FILES="spde frontend/test_stack.jl"` | runs only these test files and directories (relative to `test/`) |
| `INLA_TEST_SKIP_SLOW=true` | leaves out the files of `slow.txt` (60 s or more in the full suite) |
| `INLA_TEST_STANDALONE_SCOPE=hooks` | in the standalone run, leaves out the testsets that reach no GPL hook (below) |
| `INLA_TEST_TIMINGS=timings.json` | writes each file's and each top-level testset's times and GPL hooks |
| `INLA_TEST_COVERAGE=dir` | with `--code-coverage`, writes each file's line coverage (LCOV) to `dir` |

A file left out still runs its top-level definitions, as later files use
helpers that earlier ones define, its `using` lines among them. A package
that a test file loads late, after the session has compiled code, invalidates
that code as it loads: CategoricalArrays, loaded by
`frontend/test_fixed_effects_options.jl`, took one or two minutes of the full
suite and over half an hour after some selections. The packages that test
files load but the package does not (its extensions' triggers) load at the
top of `runtests.jl`, and `include_test` warns about any that loads late.

## Opt-in groups

Makie's and Rasters.jl's tests (their extensions, `INLAMakieExt` and
`INLARastersExt`) are outside the suite and its selections, in environments
of their own, as these packages took most of the test environment's 50 min
of precompilation: `julia test/optional/runtests.jl plots rasters` runs them
(or `INLA_TEST_PLOTS=true` and `INLA_TEST_RASTERS=true` with the suite). Run
them after changing those extensions or what they draw or convert.

## The tests a change affects

```sh
julia test/impact/affected.jl              # what changed since the merge base with main, and the test files it selects
julia test/impact/affected.jl --run        # ... and runs them, and the docs build if the changes need it
julia test/impact/affected.jl --run --standalone   # ... without INLACompatGPL
julia test/impact/affected.jl --commit HEAD        # the changes of one commit
```

The changes are the commits since the merge base with main (`--base`), the
uncommitted changes and the untracked files. A changed source file selects
the test files that execute it, by a coverage map (`map.json`, out of git:
`INLA_TEST_IMPACT_MAP`, or by default `test-impact/map.json` in a directory
beside the main checkout, `common.jl`'s `default_map`); a changed test file itself and the test files that
use its definitions; a changed golden the test files that name it;
`runtests.jl` the test files it adds, if it only adds or removes
`include_test` lines; Project files and the shared helpers (`golden.jl`,
`rinla_bugs.jl`, `include_test.jl`) every test file; `docs/`, `README.md`
and docstrings none, but the docs build; GitHub's files (`.github/`) none,
but a note to check the workflows with `actionlint`; the licences
(`LICENSE`, `LICENSES/`, `NOTICE`) and other Markdown none. Any change to
`src/` but to its comments schedules the docs build too (1-2 min): moving
docstrings between files, or adding, removing or renaming a file whose
docstrings an API page collects by file name, breaks `@ref` links that no
test sees. The rules are listed at the top of `affected.jl`.

The map is per file: a change to the core that most models run (the
numerics, links and families, the Laplace step) selects most of the suite,
one to an area's own code (fmesher, inlabru) a few files. Selecting by
function (the test files that executed the changed definitions) would select
fewer, but coverage misses the calls that the compiler folds away, so it is
left as a possible refinement. A selected file pays the compilation that
earlier files pay in the full suite. Coverage cannot see load-time effects
(constants, new methods that change dispatch, macros, top-level code), so a
selection is for development runs only.

## The standalone run

```sh
INLA_TEST_GPL=false INLA_TEST_STANDALONE_SCOPE=hooks julia --project=. -e 'using Pkg; Pkg.test()'   # development
INLA_TEST_GPL=false julia --project=. -e 'using Pkg; Pkg.test()'                                   # full
```

A testset that reaches no GPL hook computes without the companion what it
computes with it, which the default run checks. With
`INLA_TEST_STANDALONE_SCOPE=hooks`, the standalone run leaves out the
top-level testsets that reached no hook in the map's standalone run. It runs
whole `numerics/test_numerical_libraries.jl` (the package without the
companion) and the test files that the differences between the map's commit
and the checkout may affect, by `affected.jl`'s rules; and it runs the
testsets that the map does not know or that name `TEST_GPL`, the companion,
the hooks' counters, fallbacks or the standalone run's helpers
(`standalone_run`, `STANDALONE_SKIP`). It runs everything if the map is missing,
older than the merge base with main or built from uncommitted changes, or if
the differences affect every test file. Its first lines say which.

## The merge gate

```sh
JULIA_MAX_NUM_PRECOMPILE_FILES=100 julia test/impact/gate.jl --logs DIR [--checkout PATH]
```

runs, one after the other in the checkout (default: this one), the full
suite with INLACompatGPL, the full standalone run (every testset: it ignores
`INLA_TEST_FILES`, `INLA_TEST_SKIP_SLOW` and `INLA_TEST_STANDALONE_SCOPE`)
and the docs build. It writes their logs (`gpl.log`, `standalone.log`,
`docs.log`) and the runs' per-file timings (`timings_gpl.json`,
`timings_standalone.json`) to `DIR`, then prints each run's passed, failed,
errored and broken counts, the docs build's exit status, and the logs'
warnings with their source lines (but Pkg's about stale precompile
pidfiles), marking as expected the standalone run's one-time "INLACompat
without INLACompatGPL" warning (with the companion it is flagged). It ends
with `GATE PASSED`, or `GATE FAILED: ...` and exit status 1 if a run fails or
errs or the docs build fails. `--files` runs only some
test files, to check the gate itself.

## Rebuilding the map

At a verified main head (at most every three hours or so), in a clean
worktree at exactly that commit, not in the main checkout, which the lead
verifies in:

```sh
git worktree add --detach ../wt-impact-map <head>   # once; then git -C ../wt-impact-map checkout --detach <head>
cd ../wt-impact-map && JULIA_MAX_NUM_PRECOMPILE_FILES=100 julia test/impact/build_map.jl
```

It runs the suite in both configurations under `--code-coverage`, in
parallel, in about the time of a full run (36-60 min on a loaded machine), and
writes the map (`INLA_TEST_IMPACT_MAP`, or `common.jl`'s `default_map`), with the runs'
logs, timings and LCOV files. On a machine whose load allows one run at a
time, `--sequential` runs the two configurations one after the other, in
about twice that. The map records the commit it was built from;
`affected.jl` says how many commits older than the merge base it is, and the
standalone run's scope needs it to be no older than the merge base.

Then prune the old caches: `julia test/impact/prune_caches.jl`.

`julia test/impact/slow_list.jl timings_gpl.json timings_standalone.json`
rewrites `slow.txt` from the timings of full runs (`INLA_TEST_TIMINGS`).

The scripts take JSON from this directory's environment (`Project.toml`).
