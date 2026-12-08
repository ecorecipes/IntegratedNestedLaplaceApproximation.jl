# R-INLA 26.11.21 with Julia's Rmath

`build.sh` builds R-INLA's `inla` program from the tag `Version_26.11.21` the
way the official macOS arm64 binary of that release was built, except that
Rmath, which the official binary links statically from R's nmath, comes from
Julia's `Rmath_jll` (Rmath-julia 0.5.2, R 4.4.1's nmath), linked dynamically.
Everything else, compiler, flags, libraries and link order, is the official
build's, so the program computes what the official binary computes except
inside Rmath. Goldens generated with it take Rmath's last bits out of the
comparison with INLACompat (which, with Rmath.jl loaded, calls the same
Rmath_jll): where the port computes as R-INLA does, the two agree bit for
bit.

```sh
test/reference/build_inla/build.sh            # all stages, about 10 minutes
INLA_REFERENCE_BINARY=rmathjl INLA_REFERENCE_SETUP=.../setup.R Rscript test/reference/R/<name>.R
```

The result is `$INLA_REFERENCE_DIR/inla-bin/Version_26.11.21-rmathjl/`:
`bin/inla`, the official `bin/inla.run`, `lib/` with links to the official
bundle's dylibs and to Rmath_jll's `libRmath-julia.dylib`, and `BUILDINFO`.
Nothing is installed elsewhere: the compiler, the downloads and the build
trees live in `$INLA_REFERENCE_DIR/build-inla` (`BUILD_ROOT`). No binary is
committed.

## How the official build was reconstructed

* **Recipe.** The bundle's `BUILDINFO` records the commit (the tag), the
  compiler (`gcc-16 (Homebrew GCC 16.2.0) 16.2.0`), the full flag string,
  the BLAS line, the sTiles release and the runner (macOS 26.7.2). The flags
  are those of the tag's `ci/build-macos.sh` with `OPT=fast LTO=1
  WITH_LIBR=2 WITH_STILES=1` and ArmPL found, which is how the `macos-arm64`
  job of `.github/workflows/build-inla.yml` runs it; `ci/deps-macos.sh`
  describes the dependencies and `ci/package-macos.sh` the bundle. `build.sh`
  follows these scripts stage by stage:

  ```
  -O3 -ftree-vectorize -funroll-loops -fvariable-expansion-in-unroller
  -fno-optimize-sibling-calls -ftracer -flto=auto -ffat-lto-objects
  -mcpu=apple-m1 -pipe -pthread -fopenmp -fopenmp-simd -flax-vector-conversions
  -DINLA_WITH_SIMDE -DINLA_WITH_DEVEL -DINLA_WITH_CLONE_TARGETS
  -DINLA_WITH_EXTERNAL_PACKAGES -DINLA_WITH_MUPARSER -DGITCOMMIT=26.11.21
  -DINLA_TAG='"26.11.21+5972dd5"' -DINLA_WITH_ARMPL -DINLA_WITH_STILES
  -DINLA_WITH_LIBR -DINLA_WITH_LIBR_DLOPEN        (RLIB_INC, WITH_LIBR=2)
  MACOSX_DEPLOYMENT_TARGET=11.0
  ```

  The makefiles add their own: `fast-math/*.c` get only `FMFLAGS`
  (`-DINLA_WITH_CLONE_TARGETS -fopenmp-simd -O3 -ffast-math -DINLA_WITH_ARMPL`
  and the include paths, so the default `-mcpu=apple-m1` and no LTO), the
  external packages `-O3 -mtune=generic -fopenmp`. `INLA_CLONE_TARGETS` is
  empty on macOS (`GMRFLib.h` tests `__APPLE`), so there are no clones.
  The link is the script's: `g++-16` with the flags above,
  `-force_load` of the seven external-package archives, `-lgsl -lgslcblas
  -larmpl -lamath -lmuparser -lz -lmetis -lGKlib -lltdl -lcrypto -lgfortran
  -lquadmath -static-libstdc++ -static-libgcc -lm -ldl -lstiles`;
  `-static-libgcc` makes GCC's Darwin driver link libgomp, libgfortran,
  libquadmath and libstdc++ statically, which is why the official binary has
  no GCC runtime dylibs.
* **Compiler.** GCC 16.2.0 is Homebrew's `gcc` bottle for arm64_tahoe
  (the runner's macOS 26), rebuild 1 (2026-09-03, current on the build day),
  unpacked into `BUILD_ROOT/toolchain` and relocated (its runtime libraries
  point into that directory; cc1 and friends use Homebrew's gmp, mpfr, libmpc,
  isl and zstd). Its configured prefix, `/opt/homebrew/opt/gcc`, is this
  machine's GCC 16.1.0; `build.sh` checks that no search path leads there.
  GCC 16.1.0 is not good enough: built with it, 498 functions of the program
  (GMRFLib's `GMRFLib_QM`, `GMRFLib_Qx2`, `GMRFLib_ai_INLA`, TAUCS, ...)
  compile to other instructions than the official binary's.
* **Headers** of the bundled libraries come from upstream tarballs of the
  bundled versions, with Homebrew's checksums: GSL 2.8 (identical to an
  installed GSL 2.8's headers), muParser 2.3.5, libltdl of libtool 2.6.2
  (`-version-info 10:6:3`, the bundled `libltdl.7.dylib` 11.6.0), SIMDE
  0.8.2 and Eigen 5.0.1 (header only, Homebrew's versions), ArmPL 26.07
  (`flang-22`, Arm's public macOS package, unpacked without installing),
  `stiles.h` from the public sTiles release `Version_2026.11.16` named in
  `BUILDINFO` (the tree has only the stand-in prototypes of
  `gmrflib/no-stiles.h`). `Rmath.h` is generated from Rmath-julia 0.5.2's
  template exactly as `ci/deps-macos.sh` generates the standalone header from
  R's. The R headers are the local R's (4.6.2; the runner's was 4.4.3 to
  4.5.3, judging by its nmath, below); only the external packages and
  rgeneric's dlopen code use them, and they compile to the same instructions.
* **Libraries.** The program is linked against the official bundle's
  dylibs themselves (through `BUILD_ROOT/deps/linklibs`), so its load
  commands are the official ones (`@loader_path/../lib/...`) plus
  `libRmath-julia.dylib`, and every symbol binds to the same library as in
  the official binary (`build.sh check` verifies this with `dyld_info
  -imports`): `exp`, `log`, `log1p`, `expm1`, `pow`, `erf`, ... from
  libamath, `lgamma`, `sqrt`, `sin`, ... from libSystem.
* **METIS and GKlib**: `ci/deps-macos.sh` clones scivision's CMake mirror
  (`METIS 5.2.1.4`, upstream KarypisLab's e0f1b88 plus a CMake build) at its
  head, which on 2026-11-21 was 456244e, with the GKlib commit its
  CMakeLists names (b4c45d1), and builds them static, Release, with CMake's
  default compiler, Apple clang. `build.sh` does the same with this
  machine's Apple clang (21, Xcode 27.2); the runner's was Xcode 26's (its
  ld is ld-1267), so 47 METIS/GKlib functions compile differently (see
  below).
* **External packages**: the seven repositories `external-packages/build`
  clones, at the last commits before the build (2026-11-21 09:45 UTC).
* **Archive export.** `git archive` leaves out every symlink of the
  repository (`.gitattributes`, export-ignore), among them four the C build
  needs (`gmrflib/GMRFLib`, `gmrflib/cores.[ch]`,
  `external-packages/cgeneric.h`); `build.sh sources` restores them from the
  tag's tree.

## Verification

`compare_disasm.py` compares the two programs function by function, with
addresses replaced by what they address (branch offsets within the function,
symbols, the bytes of constants, C strings, the targets of loader-filled
pointers), so that the same code at another address compares equal:

```sh
python3 test/reference/build_inla/compare_disasm.py \
    $INLA_REFERENCE_DIR/inla-bin/Version_26.11.21/bin/inla \
    $INLA_REFERENCE_DIR/inla-bin/Version_26.11.21-rmathjl/bin/inla --out <dir>
```

Result for the installed program against the official one (2026-11-28):

| | functions |
|---|---|
| identical (871,746 instructions) | 5,030 |
| the same instructions, operands addressing data placed elsewhere | 193 |
| the same instructions, calling Rmath in libRmath-julia instead of inside | 24 |
| different instructions: METIS and GKlib (Apple clang 21 here, Xcode 26's on the runner) | 47 |
| only in the official binary: its static Rmath | 87 |

The 24 callers of Rmath are the only R-INLA functions whose results can
change: `Qfunc_dmatern`, `inla_dmatern_cf` and `extra` (`gammafn`,
`bessel_k`: dmatern), `cWMatern` (the same, INLAspacetime's nngp model),
`inla_qgamma_cache` (`qgamma`: the Gamma quantile link's table),
`link_qbinomial`, `link_pqbinomial` (`qbeta`:
binomial/xbinomial quantile links), `link_qexppower` (`qgamma`),
`link_robit`, `map_invrobit` (`pt`, `qt`, `dt`), `loglikelihood_beta`,
`loglikelihood_obeta` (`pbeta`: censored beta), `map_invsn_core` (`pnorm`,
`dnorm`: the sn link's table), `inla_dnchisq`, `loglikelihood_fmri`
(`dnchisq`, `pnchisq`, `bessel_i`), `loglikelihood_exppower` (`pgamma`),
`ptweedie`, `ptweedie2` (`pgamma`), `priorfunc_pc_alphaw` (`gammafn`),
`inla_mix_int_simpson_loggamma` (`qgamma`), `Rf_gammafn`, `Rf_bessel_k` (for
the external packages) and `testit`. The METIS/GKlib differences are the
newer clang's loop unrolling and scheduling of integer and elementwise
float code, which does not change results (every golden, including the
METIS orderings of `metis_orderings*.json`, agrees; see "METIS's
orderings"). The 87 Rmath functions
of the official binary are instruction for instruction R 4.5.3's nmath
compiled as `ci/deps-macos.sh` does (`build.sh rnmath`; R 4.6.0 changed
`bessel_i.c`, R 4.6.2 `bessel_k.c`, so the runner's R was 4.4.3 to 4.5.3).

Built with this machine's GCC 16.1.0 (`GCC_BIN_DIR=/opt/homebrew/bin`) the
program has 498 functions with different instructions, among them
`GMRFLib_QM`, `GMRFLib_Qx2`, `GMRFLib_ai_INLA` and TAUCS's: the point
release matters, and 16.2.0 is needed.

`run_goldens.sh` runs golden scripts with either program into a scratch
directory (`INLA_GOLDEN_DIR`), and `compare_goldens.py` compares two such
directories value by value (bit for bit):

```sh
test/reference/build_inla/run_goldens.sh official <dir>/official
test/reference/build_inla/run_goldens.sh rmathjl  <dir>/rmathjl
python3 test/reference/build_inla/compare_goldens.py <dir>/official <dir>/rmathjl
```

Result: all 76 golden scripts ran with both programs (335 golden files).
319 files are identical. The 16 that differ are exactly the models that reach
Rmath:

| golden | script | Rmath |
|---|---|---|
| `compat_gamma_quantile`, `family_gamma_quantile` | compat_gamma, likelihood_families_m15 | `qgamma` (Gamma quantile link table) |
| `family_binomial_quantile`, `family_binomial_pquantile` | likelihood_families_m15 | `qbeta` |
| `family_xbinomial_quantile`, `family_xbinomial_pquantile` | likelihood_links_gaps | `qbeta` |
| `family_exppower_quantile`, `family_exppower_quantile_low` | likelihood_links_gaps | `qgamma` (1 to 3 values, last bit) |
| `family_binomial_robit` | likelihood_families_m15 | `pt`, `qt`, `dt` |
| `family_beta_censor`, `pit_beta_censor` | likelihood_families_m15, compat_pit | `pbeta` |
| `link_sn` | links_m16 | `pnorm`, `dnorm` (sn link table) |
| `family_fmri`, `family_fmrisurv` | likelihood_families_gaps | `dnchisq`, `pnchisq`, `bessel_i` |
| `latent_dmatern`, `latent_dmatern_fixed` | extended_models | `gammafn`, `bessel_k` |

Tweedie (`criteria_tweedie`, `family_tweedie`) reaches `pgamma` through its
CDF, but the two libraries agree on its arguments there.

That the differences come from Rmath alone is checked directly: with the
official binary's Rmath (R 4.5.3's nmath, `build.sh rnmath`) installed in
place of Rmath_jll's (`RMATH_LIB=... DEST=... build.sh install`), the seven
scripts above reproduce all 96 of their golden files bit for bit, these 16
included.

## Goldens generated with it

**Superseded (2026-11-29, phase 1a of INLACompatGPL.jl/notes/PLAN.md).** INLACompat now takes
R-INLA's Rmath from the companion package INLACompatGPL, whose
`libinlacompatgpl` is the official binary's Rmath bit for bit
(INLACompatGPL.jl/jll/README.md), not from Rmath_jll. The 18 goldens that were generated
with `rmathjl` (the 16 above, and `compat_latent_dmatern` and
`compat_latent_dmatern_fixed` of `compat_latent2.R`) were therefore
regenerated with the official program (`run_goldens.sh official` on the eight
scripts that write them; the other 107 files those scripts write were
identical to the committed ones). The `rmathjl` program stays for diagnosis.
What follows describes the goldens as they were.

The 16 goldens above are generated with `INLA_REFERENCE_BINARY=rmathjl`
(their `reference.binary` says so); the others are left as they were, since
either program gives the same. Against them, under INLACompat with GSL.jl and
Rmath.jl loaded (main at 4a0fa3f):

* the robit link is R-INLA's bit for bit end to end (`family_binomial_robit`:
  summaries and marginal likelihoods; 4e-7 of a posterior sd with the
  official binary's Rmath);
* the Gamma quantile link is R-INLA's bit for bit: `compat_gamma_quantile`
  through `rinla_fit_bit_for_bit` (optimiser path, mode, Hessian,
  configurations, summaries, marginal likelihoods, DIC, WAIC, CPO, PIT), and
  `family_gamma_quantile`'s summaries, marginal likelihoods and derivatives
  at R-INLA's modes; its fitted values, first mapped with the exact quantile
  (a factor 1 + 7.9e-7 off), now use R-INLA's spline table and are exact too
  (main `15803fe`);
* the sn link's derivatives at R-INLA's configurations are R-INLA's bit for
  bit (`link_sn`), and since the pc.sn prior's table was ported (main
  `991b267`) so is its fit;
* the others agree about as closely as before, in fractions of a posterior
  sd (official binary's Rmath -> Rmath_jll's): fmrisurv 2e-7 -> 9e-8,
  censored beta 2e-7 -> 9e-8, binomial quantile 6e-8 -> 3e-8, xbinomial
  quantile 2e-8 -> 3e-8, dmatern 1e-5 -> 2e-5, fmri and exppower unchanged
  (xbinomial's pquantile and exppower's alpha = 0.2 have flat posteriors),
  and the censored beta's PIT values to 5e-15. The rest of their difference
  from R-INLA is not Rmath's; dmatern's correlations, for one, the port
  computes exactly, not with Rmath's `bessel_k` and `gammafn`.

The tests that ask for these bits fail against the official binary's
goldens, which is the dependence on Rmath seen from the Julia side.

## METIS's orderings

The 47 METIS and GKlib functions whose instructions differ were compiled by
this machine's Apple clang 21 (Xcode 27.2; `ci/deps-macos.sh` builds METIS
with Xcode's clang, the runner's being Xcode 26's), with METIS's flags
(`-O3 -std=gnu99`, no `-ffast-math`). They cannot order a graph
differently, short of a compiler bug or undefined behaviour in METIS.
Nested dissection (coarsening, bisection, refinement, minimum degree) is
integer arithmetic but for a few float and double computations of balance
factors, and without fast-math clang neither reassociates nor fuses across
expressions: `-ffp-contract=on` fuses `a*b + c` within one expression, which
the front end decides from the source, the same in either version (Apple
clang 21 with these flags compiles `return a*b + c` to `fmadd` but
`t = a*b; return t + c` to `fmul` and `fadd`). compare_disasm.py counts the
floating-point instructions of the functions with different instructions
(mnemonic and operand type):

* 20 have none;
* 24 have the same operations;
* 3 have the same kinds in other numbers. Two are `raxpy` (y += a x) and
  `rscale` (x *= a), elementwise, so every element is computed the same
  however the loop is unrolled. The third is `FM_Mc2WayCutRefine`, the
  refinement for several balance constraints, which `METIS_NodeND` does not
  reach (one constraint).

The remaining differences are register allocation, scheduling and the
unrolling of integer code. It is also checked directly. `metisprobe.c`,
preloaded into either program, orders seeded graphs with the `METIS_NodeND`
inside it (both programs export it), using the options of GMRFLib's TAUCS
reordering (`gmrflib/smtp-taucs.c`). It prints a hash of each permutation
and its inverse:

```sh
cc -O2 -dynamiclib -I$BUILD_ROOT/deps/include -o libmetisprobe.dylib test/reference/build_inla/metisprobe.c
for b in Version_26.11.21 Version_26.11.21-rmathjl; do
    METISPROBE=6000 DYLD_INSERT_LIBRARIES=$PWD/libmetisprobe.dylib \
        $INLA_REFERENCE_DIR/inla-bin/$b/bin/inla > metis-$b.txt
done
cmp metis-Version_26.11.21.txt metis-Version_26.11.21-rmathjl.txt
```

The run had 6,000 graphs of nine families: 4- and 24-neighbour lattices,
bands, k-nearest-neighbour graphs, Erdős–Rényi graphs, space-time products,
a predictor and a latent field with dense fixed effects (METIS's pruning),
replicated blocks (its compression) and disconnected unions. They had 5 to
30,000 vertices each, 31.2 million in all. The two programs gave the same
permutation for every graph (the hash of all of them is `e55660da5b088f76`),
and their METIS-ordering goldens (`metis_orderings`,
`metis_orderings_large`) agree too.

## The official Rmath in Julia

R 4.5.3's nmath, compiled as the runner compiled it, is the official
binary's Rmath:

* the official program's 87 Rmath functions are instruction for instruction
  those of R 4.5.3's `src/nmath` compiled with GCC 16.2.0,
  `-O2 -DMATHLIB_STANDALONE` and R's headers, and linked against the
  bundle's libamath, so that exp, log, pow, log1p and expm1 are ArmPL's
  ("Verification");
* with that library in place of Rmath_jll's, the inla program reproduces all
  96 golden files of the seven scripts that reach Rmath bit for bit;
* Rmath.jl, given the library through Rmath_jll's preference (below),
  returns the same doubles as that inla program's library. This was checked
  for the 16 functions that R-INLA and the port call (`pnorm`, `dnorm`,
  `pt`, `dt`, `qt`, `pbeta`, `qbeta`, `pgamma`, `qgamma`, `gammafn`,
  `lgammafn`, `bessel_i`, `bessel_k`, `dnchisq`, `pnchisq`, `qnchisq`) at
  20,000 random arguments each, with no difference. Rmath_jll 0.5.2's
  library differs at 0.06% (`lgammafn`) to 7.5% (`qgamma`) of those
  arguments. The sources differ too: Rmath-julia 0.5.2 is R 4.4.1's nmath,
  and R has since changed, among others, `toms708.c` (`pbeta`), `qbeta.c`,
  `bd0.c` and `pnorm.c`'s range.
* and INLACompat with it reproduces the official binary's versions of the
  16 Rmath goldens as closely as, with Rmath_jll, it reproduces rmathjl's.
  With the official versions swapped in, the whole suite at 5f01f4a passes
  (10,390 tests, run with `probe_tests.jl` in an environment with the
  preference),
  and of the 193 numeric checks of those goldens the same 20 are exact as
  with Rmath_jll against rmathjl's. The others are off by amounts of the
  same size: the largest difference is 0.74 of its tolerance in both runs.
  With Rmath_jll, the tests that need Rmath's bits fail against the
  official versions ("Goldens generated with it").

`build.sh rnmath`, run after the toolchain and deps stages, writes two
libraries from the same objects:

* `$BUILD_ROOT/rnmath/R-4.5.3/libRmath-julia.dylib`, for an inla bundle
  (`RMATH_LIB`);
* `$BUILD_ROOT/rnmath/R-4.5.3/julia/lib/libRmath-julia.dylib`, with
  `libamath.dylib` beside it, for Julia. Rmath.jl's `__init__` stores
  Julia's random number generators in Rmath-julia's callback pointers
  (`unif_rand_ptr`, `norm_rand_ptr`, `exp_rand_ptr`), so this library
  takes Rmath-julia 0.5.2's `callback.c` and `sunif.c` in place of R's
  `snorm.c`, `sexp.c` and `standalone/sunif.c`. Those files hold only the
  random number generators, which the inla program does not call.

Julia could use it as follows (this is not wired in). JLLWrappers reads a
library's path from the preference `<library>_path` of its JLL package, so
the setting goes in the `LocalPreferences.toml` beside the environment's
`Project.toml`, with the library's absolute path:

```toml
[Rmath_jll]
libRmath_path = "/path/to/build-inla/rnmath/R-4.5.3/julia/lib/libRmath-julia.dylib"
```

* Julia applies a package's preferences only in an environment whose
  `Project.toml` lists that package (`[deps]`, `[extras]` or `[weakdeps]`).
  Rmath_jll is only an indirect dependency here, so add
  `Rmath_jll = "f50d1b31-88e8-58de-be2c-1cc44531875f"` to the environment's
  `[deps]`, for example in a test environment like the one `probe_tests.jl`
  runs in. `Rmath_jll.libRmath_path` then names the library. Rmath.jl uses
  it, and so do INLARmathExt's own `ccall`s (`bessel_i`, `lgammafn`, through
  `Rmath.libRmath`). Changing the preference recompiles Rmath_jll and the
  packages that depend on it.
* `Pkg.test()` copies the active environment's preferences into its
  sandbox. There they apply only if the sandbox's project lists Rmath_jll,
  which would mean adding it to the package's test target (not tried).
* An `Overrides.toml` in the depot's `artifacts/` would do the same for
  every project that uses the depot, which is not suitable on a shared
  machine.
* The library needs ArmPL's libamath (macOS arm64 only).
* Rmath-julia's thread-local state (its `patches/thread-local.patch`, for
  the random generators' caches and `signrank`/`wilcox`'s tables) is not
  applied, so those functions are only as thread-safe as in R. Their results
  are unchanged.

## R-INLA with the fixes (`Version_26.11.21-fixes`)

The branch `fixes` of the fork https://github.com/ecorecipes/r-inla is
b696fc7, the upstream `devel` commit that the bug reports
(docs/src/upstream_fixes.md) were checked against, plus the fixes of the R-INLA
bugs that the port fixes in both numerics (docs/src/design.md, "Upstream bugs"), backports of upstream's
later fixes of the same bugs, and documentation and licensing fixes (its
FORK.md has the branch layout). b696fc7's C code is the 26.11.21 tag's except
for formatting and `gmrflib/seasonal.c`. Built with the official recipe and
R 4.5.3's nmath linked statically (`RMATH=static`, the `rmath` stage, as
`ci/deps-macos.sh` builds it), the program differs from the official one
only by those fixes. It is the reference for the models they change:
`INLA_REFERENCE_BINARY=fixes` runs it (`golden_io.R`), with the R package of
the same commit from `$INLA_REFERENCE_DIR/Rlib-fixes` (`INLA_FIXES_RLIB`). The
program here is that of `fixes` at 53cccf2 (build tag
`26.11.21+fixes-53cccf2`), whose code is that of c4d04a2, the head of
`fixes` (FORK.md since), and the R package that of ed0f755 (cb17bd8 added
118, 3f9a4f0 119 to 121, 0c297c6 122, d763295 123, d03d4cd 124, b745bff
125, e2fe1f1 126, 80a32a9 127, dfb9368 the rest of 003, 515ff58 129,
3a8d374 128, 4f38f9e 132, 0a32e95 131, 8a9f5a1 134, 59a9bf2 136, 5267481
135, 7518907 137, a17d977 139, 89036bf 138 and 53cccf2 074's follow-up,
all in the program's C code only). The goldens below were
written with the program of 0200c03, which differs from 53cccf2's only in
118 to 129, 131, 132, 134 to 139, 003's rest and 074's follow-up
(`hyper_interpolators`, the one golden 118 changes, was
written again with cb17bd8's, the two that 120 changes with 3f9a4f0's, the
462 that 122 and 123 change with d763295's, the 84 that 124 changes with
d03d4cd's, the one that 125 changes and the two it adds with b745bff's, the
18 that 126 and 127 change and the five they add with 80a32a9's, the two
that 003's rest changes and the one it adds with dfb9368's, the one
that 129 adds with 515ff58's, the 111 that 131 changes and the two it
adds with 01dfdd1's and 0a32e95's, whose machine code is the same, the
one that 134 adds with 8a9f5a1's, 392 of the 394 that 135 and 136
change and the one that 136 adds with 5267481's, and 400 of the 405 that
137 to 139 change and the two they add with 89036bf's or that of its test
build with 074's follow-up, whose machine code is 53cccf2's but for the
build tag; below),
and the R package of 0200c03 or
a585c6c; the R functions
changed since (`inla.rerun()` by 068's revert, `inla.matern.cov()` at ν ≤ 0
by 114, `inla.nmix.lambda.fitted()` by 116, `extract.groups()` by 117) are
ed0f755's wherever a script calls them.

```sh
REF=$INLA_REFERENCE_DIR
# RINLA_REPO: a clone of the fork https://github.com/ecorecipes/r-inla
export BUILD_ROOT=$REF/build-inla-fixes/fixes RINLA_REPO=<the fork's clone> SOURCE_REF=fixes \
       RMATH=static INLA_BUILD_TAG=26.11.21+fixes-<short sha> \
       DEST=$REF/inla-bin/Version_26.11.21-fixes \
       TOOLCHAIN_ROOT=$REF/build-inla/toolchain DL=$REF/build-inla/downloads
test/reference/build_inla/build.sh            # every stage but the toolchain's (shared)
test/reference/build_inla/build.sh install check
```

* **Incremental builds.** `sources` re-extracts the whole tree, after which
  everything is compiled again. After a change to `fixes`, copy the changed
  files into `$BUILD_ROOT/src` instead (`git show fixes:<path>`) and run
  `build.sh gmrflib inla install check` (4 to 12 minutes here): make
  recompiles the changed files and the link (LTO) does the rest. `inla.c`
  includes the other program files (`inla-likelihood.c`, `inla-parse.c`,
  ...), and the build tag is compiled into it, so touch it for a new tag.
  `install` replaces `$DEST`: while goldens are being run with the program,
  install to another `DEST` and rename the directories when none is running
  (a script that starts a fit during the renaming fails). Other work (the
  vignettes' sections on R-INLA with the fixes) runs `Version_26.11.21-fixes`
  too: run experimental or instrumented builds by their own paths
  (`INLA_FIXES_CALL` for goldens, with the fixes' R package; `INLA_CALL`
  elsewhere), and announce a change of the shared name before making it.
* **The R package.** `rinla/` of the same commit with its symlinks resolved
  (`cp -RL`; `package/` is upstream's symlink-free copy, which the fixes do
  not update), `Version` and `Config/INLA/BinaryVersion` of its DESCRIPTION
  set to 26.11.21 (b696fc7 says 26.11.20), installed with the reference
  library on the path for sTiles:
  `R_LIBS=$L/reference/Rlib R CMD INSTALL --library=$L/reference/Rlib-fixes <copy>`.
* **Against b696fc7 built the same way** (`compare_disasm.py`, build
  `fixes-0200c03`): 5,007 functions identical (761,843 instructions); 374
  differ, 93 only by the placement of the data they address and 281 by their
  instructions (77 without floating point, 148 with the same floating-point
  operations, mostly `__LINE__` and moved constants, 35 with the same kinds
  of operations on other numbers, 21 with other kinds: the functions the
  fixes change, and those LTO inlines them into); 10 are new
  (`GMRFLib_SHA_Final_Fix`, `GMRFLib_opt_f_approx`, `inla_graph_ncc`,
  `inla_poisson_interval_diff`, `priorfunc_pc_cor0pos`, `inla_mapped_mode`
  and `inla_mapped_mode_logdens` for hrue/r-inla#130 item 15, and
  `GMRFLib_ai_cpopit_manual` with its two integrand functions for 095).
  `build.sh check`: two imports more than the official binary, GSL's
  `gsl_cdf_negative_binomial_Q` (fix/010-censored-tail-cancellation) and `gsl_integration_qagp`
  (095). Successive builds differ only where `fixes` did: 0ab508a and
  c56d135 in `extra` (rw2diid, below), c56d135 and e6d841e in
  `inla_update_density` (096), e6d841e and ac342e5 in `inla_integrate_func`'s
  `COMPUTE_MODE` (item 15), ac342e5 and 0200c03 (095 in compact mode, 036's
  rw2diid rank deficiency, 100 to 102, 111) in `GMRFLib_ai_INLA_experimental`,
  `inla_parse_ffield`, `priorfunc_pc_ar` and `extra` by their floating-point
  operations, in `priorfunc_ref_ar` and `priorfunc_jeffreys_df_student_t` by
  a constant, and in 87 others by `__LINE__` constants and moved data;
  0200c03 and cb17bd8 (118) in `GMRFLib_ai_marginal_one_hyperparamter` by
  its floating-point operations, and in 17 others by `__LINE__` constants
  and moved data.
* **Reproducers.** Every draft's reproducer was run with this build (the
  topic-only fixes with a build of `fixes` plus their branches) and gives
  its expected output, with these notes. 022 and 049 fit models that are not
  log-concave, and with 054's default `cmin = -Inf`, now no bound as on
  Linux, they aborted at `Q->a[0] >= 0` (`GMRFLib_tabulate_Qfunc_core`)
  unless given `cmin = 0` (the goldens pass `cmin = 0` anyway), until 125,
  with which they fit. 017's observation beyond the
  support gets PIT 0 with failure 1. 030 and 032 were checked with adapted
  scripts, 069 through its fallback path, and 051 by reading the code.
  hrue/r-inla#130's item 13 with the constant clock: `min.overlap = 1` gives
  the groups and values of `min.overlap = 0` bit for bit. Without the clock,
  runs of the same model differ in the last digits (R-INLA's timing-based
  tuning), and so, through ties of their correlations, do GCPO groups.
  091, 092, 093 and 095 to 099 were run with the R package and program of
  `fixes`. 095's `inla.cpo()` in compact mode gives 0.001031 for y5's CPO
  (0.001667 before; classic mode's manual CPO, unchanged, 0.001005).
  096's `control.update` fit has the marginal likelihood of the same prior
  given as a table with the split normal's constant (-25.84506 both).
  097's `inla.cut()` gives the expected p-values (0.154, 0.787, 0.598,
  0.050, 0.597 and 0.775; 0.494, 0.325 and 0.441 with 2 degrees of
  freedom). 098's log densities are within 1.5e-5 of the density of the
  skew-corrected law at each draw (the qsn spline's accuracy). 099's
  `inla.1djmarginal()` gives the marginals. 118's `ccdintegrate` marginals
  (cb17bd8) are 1.9641/0.1378, 2.9470/0.6253 and 3.9902/0.6004 (mean/sd),
  as with `numint.abserr = 0`, where the official program's first is a spike
  at 3.0969 (sd 0); with the draft's coarser `numint` settings 1.9640/0.1378,
  2.9470/0.6252 and 3.9896/0.6003, where the official program's are all
  three spikes. 094 was run with a build of
  `fixes` plus its branch (`reordering = "amd"`, `"identity"` and `"band"`
  change `inla.qinv()` by 3e-16 and `inla.qsample()`'s draws; with `fixes`
  alone, not at all). 036's extended reproducer: bym2 and rw2diid equal
  their two-part models, and a grouped rw2diid's default fit equals the one
  with `rankdef = 3` (ρ's posterior mean 0.954, sd 0.046, both). 100's fit
  with `pc.ar` has a log marginal likelihood of -137.645 (-135.326 with a
  flat prior, 9.1e10 before); 101's with `ref.ar` -161.9422737, against
  -161.9422671 with the exact density as a table; 102 only computes the
  constant. 103 to 108, 110, 113, 114 and 115 (R functions) were run with
  the branch's function patched into the session, and 112 and 111 with
  builds of b696fc7 plus their branch (`build-inla-fixes/t111`, the base
  build's tree): 112's compact grid fit then changes with
  `adjust.weights`; 111's search with `stupid.search.max.iter = 1000`
  takes 14 attempts (24 before) and with 5 stops after 5, but the fits that
  give up early continue from a poor Hessian and this model then fails an
  assertion (`Q->a[0] >= 0`) on some tries, with 2 on both (fix/111-stupid-search-counter). With
  `fixes`, the reproducer's grouped rw2diid (036 counted) finds its mode
  without the stupid search.
* **rw2diid's rank deficiency.** fix/036 counts 2n − r dimensions in the
  bym2 and rw2diid constants. For rw2diid, R-INLA's `f_rankdef` is the number
  of its constraints, 1 for the sum to zero that R makes of `constr = TRUE`,
  while its rw2d part has a 3-dimensional null space, which the port counts
  (and R-INLA's rw2d model too). The fix raises it to that where
  `inla-parse.c` determines the rank deficiency, before the group expansion,
  so that a grouped rw2diid counts 2n − 3 dimensions per group in its group
  constant too (bc48562; the topic branch has it). Its first version
  (c56d135) took the larger of the two in `extra()`, after the expansion,
  where `f_rankdef` is already multiplied by `ngroup` and `f_Qfunc_arg` is
  the group model's: a grouped rw2diid crashed the program.
* **093's names.** `model.matrix()` prefixes the columns of a matrix-valued
  variable with its name, where MatrixModels' `model.Matrix()` keeps them, so
  with `model.matrix()` in all cases the factors that
  `expand.factor.strategy = "inla"` expands got `wwa` for level `a` of `w`.
  The fix (amended, and on `fixes` as e3ec586) names their columns by level,
  which gives `wa`, the official names (with MatrixModels) and the port's.
* **Goldens.** All 141 scripts of main c611731 (`run_goldens.sh fixes
  <dir>`, in three runs as main grew; 512 files) with the program of 0200c03
  and its R package, against the committed goldens of c611731, which are the
  official program's (`compare_goldens.py`; the set goldens-0200c03 in
  `$INLA_REFERENCE_DIR/build-inla-fixes`): 54 identical (fmesher's, and the R helpers the fixes do
  not touch), 327 that differ only in the `mode` columns of their summaries
  (hrue/r-inla#130 item 15: the modes of the hyperparameters on the user
  scale, of fitted values and of the other transformed marginals), and 131
  changed otherwise. Four committed goldens have no counterpart:
  `ccd_designs`, `fm_mesh_2d_exact_predicates` and `fmesher_rcdt_exactinit`
  are not written by a script (nor by the program), and
  `compat_control_inla_cmin_default` cannot be: with 054 the fixed program
  reads the default `cmin = -Inf` as no bound, as R-INLA on Linux does, and
  its Newton iterations then fail on that case's Student-t model ("Newton
  did not converge"), which stops `compat_control_inla.R` before its last
  case, `compat_control_inla_nostupid`, run alone instead (from a copy of
  the script reduced to that case). The package
  converges there. The draws of `selection` (`inla.qsample()` seeds from
  /dev/urandom) and of `bru_api_predict`'s `augment()` are random, so they
  differ between any two runs; run again, every other golden is identical,
  except those whose fits `fixes` changed between the two runs (`refit_cpo`
  by 095 in compact mode, `gcpo_joint`, `gcpo_prior` and `gcpo_single` by
  111, whose models take the stupid search). The changed goldens by the
  fixes of the models they fit, besides item 15's mode columns and those
  draws (a golden can be under several):
  * 001 (dgp's probabilities): `family_dgp`
  * 002 (gaussianjw's Jacobian): `family_gaussianjw`
  * 003 (tweedie's series): `criteria_tweedie`, `family_tweedie`
  * 004 (iidgamma's constant): `family_iidgamma`
  * 005 (type 2's zero-inflation link): `family_zeroinflatedbetabinomial2`,
    `family_zeroinflatedbinomial2`, `pit_zeroinflatedbinomial2`
  * 006 (zeroninflatedbinomial2's normalisation):
    `family_zeroninflatedbinomial2`
  * 008 (fl at η = 0): `family_fl`
  * 010 (upper-tail censoring): `family_cennbinomial2`, `family_cenpoisson2`,
    `family_zeroinflatedcenpoisson0`, `family_zeroinflatedcenpoisson1`,
    `pit_cenpoisson2`, `pit_zeroinflatedcenpoisson0`,
    `pit_zeroinflatedcenpoisson1`
  * 011 (PIT of the zero-truncated Poisson): `family_1poisson`,
    `family_1poissonS`, `pit_nzpoisson`
  * 017 (egp's PIT beyond the support): `family_egp`, `family_egp_negative`
  * 018 (control.mix's PIT): `family_mix_gaussian`, `family_mix_loggamma`,
    `family_mix_mloggamma`
  * 019 (PIT NA, not 0, without a CDF): `compat_weibullsurv`,
    `criteria_exponentialsurv`, `criteria_weibullsurv`, `family_fmrisurv`,
    `family_iidgamma`, `family_iidlogitbeta`, `family_iidlogitbeta_loga`,
    `family_loggammafrailty`, `family_nmix`, `family_nmixnb`,
    `family_occupancy`, `family_occupancy_cloglog`,
    `family_zeroninflatedbinomial2`
  * 027 (logflat and logiflat): `prior_logflat`, `prior_logiflat`
  * 028 (pc.cor0's factor ½): `compat_group_iid_ar2`, `compat_group_rw1_ar1p`,
    `compat_latent_ar1c`, `compat_latent_ar2`, `latent_ar1c`, `latent_ar2`
  * 029 (pc.alphaw): `compat_weibull`, `compat_weibull_quantile`,
    `compat_weibull_variant1`, `compat_weibullsurv`, `criteria_weibullsurv`,
    `family_weibull`, `family_weibull_quantile`, `family_weibull_variant1`,
    `family_weibullsurv`, `family_weibullsurv_cure`
  * 030 (`inla.pc.ddof()`'s KLD table, R side): `pc_prior_functions`
  * 031 (`inla.pc.ddof()`'s KLD series): `pc_prior_functions`
  * 032 (exchangeablepos's default prior):
    `compat_latent_group_exchangeablepos`, `latent_group_exchangeablepos`
  * 034 (dmatern's `extra()`): `compat_latent_dmatern`,
    `compat_latent_dmatern_fixed`, `latent_dmatern`, `latent_dmatern_fixed`
  * 035 (bym and generic2 constants): `bru_bym`, `bru_generic2`,
    `compat_group_bym`, `compat_group_generic2`, `compat_latent_bym`,
    `compat_latent_generic2`, `compat_zeros_generic2`, `latent_bym`,
    `latent_generic2`
  * 036 (bym2 and rw2diid constants): `bru_bym2`, `bru_bym2_copy`,
    `bru_bym2_group_replicate`, `bru_bym2_nonlinear`, `bru_bym2_replicate`,
    `bru_rw2diid`, `compat_control_inla_nostupid`, `compat_group_bym2`,
    `compat_group_rw2diid`, `compat_latent_bym2`, `compat_parity`,
    `knmodels`, `latent_bym2`, `latent_rw2diid`
  * 037 (scopy's constant): `bru_scopy`, `latent_scopy`, `result_helpers`
  * 039 (group rank deficiencies): `latent_group_besag`,
    `latent_group_rw2_cyclic`
  * 040 (ar(p) group constant): `compat_group_rw1_ar1p`
  * 042 (hyperparameter marginals with dic or po):
    `compat_group_rw1_noconstr_iid_intercept`, `control_mode_norestart`
  * 043 (`log.posterior.mode` at the reported mode): `bru_nonlinear_m2`,
    `compat_group_rw1_noconstr_iid_intercept`, `control_mode_norestart`,
    `control_mode_norestart_nocriteria`, `fixed_effects_options`, `frontend`,
    `latent_log1exp`, `latent_logdist`
  * 047 (GCPO groups at the mode): `bru_diagnostics_gcpo`,
    `compat_gcpo_vb_variance`, `compat_parity_gcpo_stack`, `gcpo_joint`,
    `gcpo_overlap`, `gcpo_single`
  * 048 (the saturated log-likelihood search): `bru_diagnostics_lgcp`,
    `compat_control_inla_bstrategy`, `compat_control_inla_cmin_inf`,
    `compat_poisson_large`, `family_0binomial`, `family_fmri`,
    `family_fmrisurv`, `family_nmix`, `family_nmixnb`
  * 049 (quantiles through a decreasing link): `link_cgevit`
  * 050 (powerlogit's standardisation): `link_powerlogit`,
    `link_powerlogit_nointercept`
  * 053 (the stored VB precision): `compat_gcpo_vb_variance`,
    `compat_vb_options`, `compat_vb_variance_poisson`,
    `compat_vb_variance_poisson_eb`, `compat_vb_variance_tokyo`
  * 055 (0nbinomial's hyperparameters): `family_0nbinomial`,
    `family_0nbinomialS`
  * 057 (the loglogisticsurv label): `family_loglogisticsurv`
  * 058 (`inla.models()` names): `rinla_names`
  * 065 (spde2's 1-D default prior): `spde_fractional_objects`,
    `spde_mesh1d_degree2`
  * 073 (zeroinflatedcenpoisson0's PIT): `family_zeroinflatedcenpoisson0`,
    `pit_zeroinflatedcenpoisson0`
  * 074 (leave-one-out NaN densities): `family_egp`, `family_egp_negative`,
    `family_zeroinflatedcenpoisson0`, `pit_zeroinflatedcenpoisson0`
  * 082 (user.expert's CPO): `compat_design_user_expert`
  * 084 (GCPO with the VB correction): `compat_gcpo_vb_variance`
  * 089 (IDs of a copy's hidden half): `bru_bym2_copy`
  * 090 (`inla.pc.[dpq]sn()` for negative skewness): `pc_prior_functions`
  * 091 (`inla.group(n = 1, idx.only = TRUE)`): `bin_covariate`
  * 092 (`inla.group()` with collapsed quantiles): `bin_covariate`
  * 093 (the fixed-effects design without MatrixModels):
    `fixed_effects_options`
  * 095 (`inla.cpo()` in compact mode): `refit_cpo`
  * 096 (`control.update`'s normalisation): `control_update`, `conflict_pvalues`
  * 097 (`inla.cut()`'s degrees of freedom): `conflict_pvalues`
  * 098 (log densities of skew-corrected draws): `selection`
  * 099 (`inla.1djmarginal()` at high skewness): `selection`
  * 100, 101 and 102 (pc.ar's order, ref.ar's AR(3) constant, jeffreystdf's
    constant): `prior_gaps`
  * 106 (`inla.knmodels()`'s linear combination names): `knmodels`
  * 111 (the stupid search's counter): `gcpo_joint`, `gcpo_prior`,
    `gcpo_single`
  * 116 (`inla.nmix.lambda.fitted()`'s mode): `result_helpers`
  * 118 (the tail integrals of the interpolators that integrate, after the
    switch): `hyper_interpolators` (the Gaussian model's `ccdintegrate`
    marginals no longer degenerate; the Poisson model's integrated marginals
    within 2.4e-3 relative of the official program's)
  * 130-13 (GCPO's `min.overlap` screening, hrue/r-inla#130 item 13):
    `gcpo_overlap`
  * 130-14 (the CDF of non-Gaussian marginals, upstream's fix):
    `smaller_options`
  * 130-15 (item 15 beyond the mode columns: the hyperparameters' modes in
    inlabru's state): `bru_api_fit`
* **Dry run of the comparison.** Before the switch (below), an opt-in mode
  of the tests (`INLA_REFERENCE=fixes`, with the goldens' directory in
  `INLA_FIXES_GOLDEN_DIR`) read the goldens from such a directory and
  switched off the emulations of the bugs that `fixes` corrects. INLACompat
  was made to compute as the fixed program does where the package's
  arithmetic used to differ from it: the likelihoods of 005 and 006,
  pc.cor0pos for 032, the constants of 035, 036 (grouped and replicated too,
  by the compat agent's two-part constants) and 037 in log π̃ rather than in
  the marginal likelihood, GSL's ψ for 050, pc.ar for 100, the modes of item
  15 (the fixed program's search, `mapped_mode`) and the NA PIT values of
  019. Against goldens-0200c03 (the whole suite with the companion, then the
  test files changed after it, in a local dry run):
  * Bit for bit wherever the tests compare bit for bit (and within their
    tolerances elsewhere), with the emulations switched off: 001 to 006,
    008, 010, 011, 017, 018, 019, 027, 028, 029, 032, 034 to 037, 039, 042,
    049, 050, 053, 055, 073, 074, 082, 084, 091, 092, 093, 095, 096, 100,
    101, 102, 106, 111 and item 15 in the fits. The goldens of the fixes
    without an emulation (030, 031, 040, 043, 047, 048, 057, 058, 065, 089,
    090, 104, 105, 107, 108, 116, 130-13 and 130-14) pass their tests as
    before.
  * Close, by design: 097's p-values agree to the 1e-10 that R's LAPACK
    allows, 098's log densities are those of R-INLA's qsn spline, 3.3e-7
    from the package's exact ones (the tests allow 1e-6; the spline is the
    GPL-licensed sn package's, not ported for that), and 099's quantiles are
    `sn::qsn()`'s, within the tests' 1e-8 of the tail probability.
  * Item 15 from R-INLA's mode: the tests that compute the marginals at the
    golden's θ̂ and design (test_theta_posterior.jl, and the fits from
    R-INLA's mode in test_links_gaps_inla.jl) get densities that agree to
    about 1e-9, and so modes, now a search on those densities, that agree
    only to about the square root of that: 3e-11 to 2.4e-4 for the
    hyperparameters on the user scale, 1.7e-7 for fitted values. Those
    tests have their own tolerances for the modes.
  * Not testable: 054's `compat_control_inla_cmin_default` (above).
* **The switch.** Since the commit after 435a645 (main's last with the
  official goldens), the goldens are R-INLA's with the fixes: `golden_io.R`
  runs this program and its R package by default
  (`INLA_REFERENCE_BINARY=fixes`), and the goldens that differ from the
  official program's (461, of the 517 with a counterpart; 3 more scripts
  of main 435a645, `bru_algebra`, `delaunay` and `hyper_interpolators`, were
  run for it) are those of goldens-0200c03, `prior_gaps` rewritten for its
  script's new description. The other 56 are the same with either program.
  The tests compare the package with them as it is: the emulations are gone
  from test/rinla_bugs.jl, and with them the tests of the emulations
  themselves, but for one golden, `compat_control_inla_cmin_default`, kept
  on purpose as the official program's (above; its test takes the official
  program's cmin, modes of mapped marginals and hyperparameter marginals
  with the DIC). `compat_control_inla.R` writes it only with
  `INLA_REFERENCE_BINARY=official`, and the script's other goldens only
  without (checked: with the default program it rewrites those bit for
  bit). The tests of item 15's modes from R-INLA's mode and of 098's log
  densities have the tolerances above. After the switch, 118 was added to
  `fixes` (cb17bd8) and the package (its integrated marginals bit for bit
  with the program of cb17bd8 under INLACompat with the companion), and
  `hyper_interpolators` written again with that program.
* **119 to 121** (with `control.inla`'s `diagonal` and `parallel.linesearch`
  in the package), cherry-picked from their topic branches onto `fixes`
  (3f9a4f0, then FORK.md in db198e4) and built incrementally (2 to 3
  minutes; cb17bd8's program kept as `Version_26.11.21-fixes-cb17bd8`):
  * 119: `control.inla(diagonal = d)` stays in the trust region's damped
    precision (`c_new = d + lambda Q_ii + lambda d + lambda`, computed as
    `fma(lambda, d, fma(lambda, Q_ii, d)) + lambda`, the package's
    `trust_region`) and in `config$Q`;
  * 120: `bfgs4_robust_minimize()`, the robust quadratic fit's minimum
    that bfgs3's line search takes where its sectioning stalls (and
    bfgs4's parallel sectioning at every step), takes its Newton steps only
    where the fit is convex, and otherwise returns the best point seen, as
    for a failed fit (a first version, which kept the grid's minimum, an
    end of the range, was replaced before it was reported; its program,
    f9c23bd, is kept as `Version_26.11.21-fixes-f9c23bd-superseded`);
  * 121: bfgs4's parallel sectioning moves the steps `aa[]` with the
    values and points when it drops non-finite values.

  Machine code (`compare_disasm.py`, cb17bd8 against 3f9a4f0): 5,345
  functions identical; 47 differ, 13 by the placement of the data they
  address and 34 by their instructions (3 without floating point, 27 with
  the same floating-point operations: `__LINE__` constants and moved data,
  and 4 with other numbers: `GMRFLib_init_GMRF_approximation_store__intern`
  and `GMRFLib_ai_store_config_preopt.part.0` for 119,
  `bfgs4_robust_minimize` and `vector_bfgs4_iterate`, into which LTO inlines
  bfgs4's `minimize()`, for 120). Each topic branch was also built alone on
  b696fc7 (`build-inla-fixes/base`, programs `Version_26.11.21-t119`,
  `-t120` and `-t121`): against b696fc7's build, new floating-point
  operations only in the same two functions for 119 and for 120, and none
  for 121. The drafts' reproducers give their expected output with both
  builds, and those of 119 and 121 the bug with the official program; 120's
  is the function itself, in R and in C (cut from bfgs4.c, compiled with
  GSL 2.8).

  All 148 scripts of main a377da0 with 3f9a4f0's program (`run_goldens.sh
  fixes`, one R process at a time, 55 minutes;
  `build-inla-fixes/goldens-3f9a4f0`) against main's goldens: 516
  identical, the three random ones (`bru_api_predict`,
  `bru_diagnostics_lgcp`, `selection`) differ, the four that no script
  writes are absent (`ccd_designs`, `fm_mesh_2d_exact_predicates`,
  `fmesher_rcdt_exactinit`, and `compat_control_inla_cmin_default`, written
  with the official program only), and 120 changes two, both through
  bfgs3's fallback (its robust fits traced with the package, which follows
  R-INLA's optimiser bit for bit):
  * `compat_group_rw1_noconstr_iid_intercept` (the improper posterior of
    `compat_group_improper.R`): the third of three fallback fits is concave
    (5 values on [0, 1], c₂ = −4.93); the step was its maximum, 0.0471,
    where the best value seen is at 0.0004. The optimiser now ends at θ =
    (4.0426, 2.3523), log π̃ −10.770, against (3.9565, 2.3376), −10.819.
  * `prior_gaps`, in its pc.ar AR(2) fit: the second of two fallback fits is
    concave (16 values on [0, 0.2507], c₂ = −144.5); the step was its
    maximum, 0.0507, where the best value seen is at 0.2490. The optimiser
    reaches the same mode after 405 evaluations instead of 327, with other
    final directions, and so another Hessian, design, hyperparameter
    marginals and marginal likelihood (−151.384 against −151.977).

  Run with cb17bd8's program, the scripts of these two (and
  `bru_diagnostics.R`) write main's goldens again bit for bit (but
  `bru_diagnostics_lgcp`, which is random). The two goldens are 3f9a4f0's
  in the package, whose `robust_line_minimum` returns the best point tried
  where the fit is not convex (both numerics), and so follows 120 bit for
  bit; its `trust_region`, the variance correction's diagonal
  (`fma(cⱼ, τⱼ, d)`, as the program computes `c_add`) and
  `parallel_sectioning` follow 119 and 121, and `control.inla`'s new
  goldens (`compat_control_inla_diagonal`, `_diagonal_vb` and `_parallel`,
  written with cb17bd8's program) are the same with 3f9a4f0's.
* **122** (the VB correction of the mean in units of the nodes' sds),
  cherry-picked from its topic branch onto `fixes` (0c297c6, then FORK.md
  in 6ea990c and 6acf3ee) and built incrementally (3f9a4f0's program kept as
  `Version_26.11.21-fixes-3f9a4f0`). `GMRFLib_ai_vb_correct_mean_preopt()`
  divides the corrected nodes' covariance columns by their sds (`Mt`'s
  rows times `scale = 1.0 / sd[j]`, or 1 where `sd[j]` is not positive)
  before its iterations, so that `MM = MᵀQM + FLT_EPSILON I` is about the
  nodes' correlation matrix plus ε, and ε and the pseudo-inverse's
  threshold are relative to each node's variance. The steps `dx = M δ`
  stay in the nodes' units; the stop, the truncation and the test for
  cycles are unchanged (the last now on δ in sd units).

  Machine code (`compare_disasm.py`, 3f9a4f0 against 0c297c6): 5,361
  functions identical; 30 differ, 13 by the placement of the data they
  address and 17 by their instructions (1 without floating point, 15 with
  the same floating-point operations: `__LINE__` constants and moved data,
  and 1 with other numbers: `GMRFLib_ai_vb_correct_mean_preopt`). The
  topic branch built alone on b696fc7 (`Version_26.11.21-t122`): against
  b696fc7's build, new floating-point operations in the same function
  only. The reproducer of the bug report (the SPDE book's rainfall model
  with flat priors, the distance to the coast in km or in thousands of km)
  gives VB corrections of -0.0879 and -0.0027 sd with the official
  program, and -0.0027 sd in both units with either build (the two units
  agree to 2e-5 in mean/sd with the spatial field, to 1e-7 without it).

  All 153 scripts of main 35baa59 with 0c297c6's program (`run_goldens.sh
  fixes`, one R process at a time, 4 hours on a loaded machine;
  `build-inla-fixes/goldens-0c297c6`) against main's goldens: 167
  identical, the four that no script writes absent (as for 3f9a4f0),
  `bru_api_predict` different in its random draws only, and 364 changed
  by 122, fits with a VB correction of the mean (with
  `bru_diagnostics_lgcp` and `selection`, whose random draws differ too).
  Of the 361 among them that the 3f9a4f0 run wrote, 359 were the
  package's goldens bit for bit, and the other two differ in their random
  draws; the other three are `control.inla`'s `diagonal`, `diagonal_vb`
  and `parallel`. The corrections take other steps and stop
  (at 0.01 sd) at other points: the posterior means of the summaries move
  by 3e-8 sd (median over the files; 2e-7 at the 90th percentile), at most
  8e-4 sd (`family_egp_negative`). The package's `compat_vb_mean` divides
  the covariance columns by the nodes' sds as the program does, and
  follows it bit for bit; its goldens are d763295's (123, below).
* **123** (the skewness correction's evaluations from the mode's latent
  field), cherry-picked from its topic branch onto `fixes` (d763295, then
  FORK.md in f48f7ac) and built with 122 (0c297c6's program kept as
  `Version_26.11.21-fixes-0c297c6`). Before each of its two evaluations
  along an eigenvector, at θ* ± √2 sd, the skewness correction of
  `GMRFLib_ai_INLA_experimental()` evaluates the log posterior at the mode
  in the same store, so that each starts from the mode's latent field
  instead of the one the previous evaluation left; two more evaluations per
  hyperparameter, which count in `nfunc` and, where one beats the best
  value by its last bits, in the optimiser's trace and the best point.

  Machine code (0c297c6 against d763295): 5,350 functions identical; 41
  differ, 14 by the placement of their data and 27 by their instructions,
  none with other floating-point operations (2 without floating point, the
  skewness loop's extra calls; 25 with the same operations: `__LINE__`
  constants and moved data). The reproducer of the bug report (a Weibull
  model of the deaths of `okiss`, CRAN package compeir) gives corrections
  of 0.0870 and 11.4996 at `tolerance = 1e-5` with the official program and
  with 0c297c6's, with `internal.opt` `TRUE` or `FALSE`, and 1.1607 and
  0.8616 with d763295's, its α summaries those of the default tolerance;
  122's reproducer gives -0.0027 sd in both units with d763295's too.

  All 153 scripts of main 38b5346a with d763295's program (`run_goldens.sh
  fixes`, one R process at a time, 2 hours on a loaded machine;
  `build-inla-fixes/goldens-d763295`) against main's goldens: 69
  identical, the four that no script writes absent, `bru_api_predict`
  different in its random draws only, and 462 changed, attributed against
  the run of 0c297c6's program (122 alone): 324 by both fixes, 38 by 122
  only (fits without hyperparameters, so without the skewness
  evaluations), 98 by 123 only (fits with hyperparameters and without a VB
  correction of the mean), and `bru_diagnostics_lgcp` and `selection`,
  whose random draws differ too. 123's changes: the skewness corrections by
  7e-8 (median, relative; 3e-6 at the 90th percentile) and the summaries'
  means by 1e-7 sd (4e-6 sd at the 90th percentile), but in the improper
  grouped rw1 fits of `compat_group_improper.R`
  (`compat_group_rw1_noconstr_iid_intercept`, whose summaries move by up
  to 2.2 sd, and `compat_group_rw1_noconstr_ar1_intercept`, 0.5 sd), whose
  inner optimisations along the flat direction end elsewhere from another
  start. The 462 are d763295's in the package, whose INLACompat
  `skewness_scales` evaluates at the mode, from the store, before each
  point, as the program does, bit for bit. The official program's golden
  `compat_control_inla_cmin_default` (its macOS build's default cmin) is
  compared up to the θ mode only (its path, basis and Hessian, bit for
  bit), as 122 and 123 change the package's arithmetic after it; the
  emulations of that program's mapped modes and hyperparameter marginals
  that its other parts needed are gone. The package's `refit_cpo` agrees
  with R-INLA's `inla.cpo()` to 2 ulps where it refits (GSL's adaptive
  quadrature against QuadGK's; before 122 the values happened to coincide),
  and its test compares them within 1e-12. In
  `compat_group_rw1_noconstr_ar1_intercept` the heaviest configuration now
  has negative predictor variances (rows 4, 5 and 26, the improper
  posterior's rounding): R-INLA with the fixes drops the NaN leave-one-out
  densities there (fix/074-loo-density-nan; the package dropped only
  infinite values), and its summaries of those rows have mean NaN and sd 0
  (its components' means are sd·0 + mean, and its `DMAX` is C's `fmax`),
  which the package now reproduces, and the parity checks count NaN against
  NaN as equal. Three tolerances on R-INLA's values rose with the new
  configurations: the log-posterior offsets of `latent_seasonal` (5.05e-7),
  the spde Qprior (2.3e-16 of its largest entry) and the modes of
  `selection`'s joint marginals (2e-13). Two more in the standalone run
  only (the gate of 0b0e9330, 2 failures; with the companion all 18633
  passed): `weibullsurv_cure`'s log posterior at R-INLA's configurations
  (2.5e-10 relative at one of them, from its pc.alphaw prior's one-sided
  difference of step 1e-6 of a distance from Γ, the MIT function against
  Rmath's gammafn; 3.4e-13 with the companion), and the modes of
  `bru_diagnostics_ic`'s second fit's fitted values (1.0e-8 sd: maxima of
  the package's natural splines rather than GSL's, which last-bit
  differences move by about their square root).
* **124** (the VB correction along the combinations that the constraints
  fix): `fix/124-vb-mean-correction-constrained-combinations`, a single
  commit on `fix/122` (8c33e39, whose units it needs; the two go upstream
  together), cherry-picked onto `fixes` (d03d4cd, then FORK.md in 051641f and 64c6e15)
  and built incrementally (d763295's program kept as
  `Version_26.11.21-fixes-d763295`). With 122's units, the matrix
  `MᵀQM + FLT_EPSILON·I` of `GMRFLib_ai_vb_correct_mean_preopt()` is only
  `FLT_EPSILON` along the combinations of the corrected nodes that the
  constraints fix (`M w = 0`), and its inverse multiplies the rounding in
  the gradient there by 8.4e6. The fix takes the constraint rows that lie
  on the corrected nodes, times the nodes' sds, orthonormalises them
  (modified Gram–Schmidt; a row whose remainder is below √ε of its norm is
  dropped) and adds `c·WWᵀ` to the matrix, `c` its largest diagonal
  element. Its loops use explicit `fma`s: in the machine code the
  reductions are scalar `fmadd` chains in order, and the elementwise
  updates `fmla` vectors, which round each element as `fma` does. Rows
  that each also reach other nodes are not covered (ExactNumerics finds
  those too). Machine code (d763295 against d03d4cd): 5,316 functions
  identical; 75 differ, 59 by the placement of data, 15 by `__LINE__`
  constants, and `GMRFLib_ai_vb_correct_mean_preopt` by its new
  floating-point operations. The topic branch's file compiles alone
  (`-Wall`, with its own headers). 124's reproducer (vignette 16's ST4,
  with the constant clock): every configuration of both constraint
  matrices converges in two steps (second steps 0.0012 to 0.002 sd), the
  second matrix moves the temporal effect by 0.004 sd and the DIC by 0.02
  (0.0039 sd without the correction), and the means satisfy the
  constraints as without the correction (2.4e-6); with d763295's program,
  as the draft shows (about half the configurations drift for all 25
  iterations; 0.32 sd).

  ST4 is not repeatable from run to run even with the constant clock: the
  heap's alignment changes between processes (R-INLA's log reports its
  `Memory.alignment.check` as passing in some and failing in others), and
  in 6 sessions of the reproducer with d03d4cd's program, 5 of 30 fits
  ended the θ optimisation at a second point about 0.006 away (`st4_alt`
  in 3 sessions), moving the temporal effect by up to 0.004 sd and the DIC
  by up to 0.01; 89 repeated fits outside the reproducer did not. With
  122 alone the drift amplified such differences: the run of 1 session in
  9 whose fit differed (DIC 6724.298 against 6723.863) did not have the
  constant clock either (`vignettes/common.R` finds it relative to a
  vignette's `R/` directory, and the script ran elsewhere), so R-INLA's
  timing-based tuning varied between its processes too; threads were 1:1
  and R's BLAS is its single-threaded reference BLAS. The goldens' 470
  reruns show no such differences.

  The golden scripts that can change: those that wrote a golden with a VB
  correction of the mean (the 80 whose goldens 122 changed) and fit a term
  with a constraint (52; the other 101 cannot change and were not run
  again, after 38 had run when the machine's load made a full run take
  most of a day), with d03d4cd's program into
  `build-inla-fixes/goldens-d03d4cd`: 86 differ from the package's, 84
  of them by 124 (their configurations, summaries and criteria; the
  means of the summaries move by 1.3e-12 sd, median, 4e-7 sd at the 90th
  percentile and 7.4e-4 sd at most, `global_constraints`), and
  `bru_api_predict` and `bru_diagnostics_lgcp` in their random draws only
  (main's kept). The 84 are d03d4cd's in the package, whose INLACompat
  `compat_vb_mean` adds `c·WWᵀ` as the program does
  (`vb_fixed_combinations`), bit for bit.
* **125** (with no bound on the curvature, the Newton iterations abort
  where the precision is not positive definite):
  `fix/125-unbounded-curvature-newton-abort`, a single commit on b696fc7
  (0ceda4e), cherry-picked onto `fixes` (b745bff, then FORK.md in 5800b52)
  and built incrementally (d03d4cd's program kept as
  `Version_26.11.21-fixes-d03d4cd`). With `cmin = -Inf` (054's default, no
  bound) or any negative `cmin`, an observation in a convex part of its
  log-likelihood (a Student-t outlier) contributes a negative curvature.
  Where a Newton iteration's precision is then not positive definite,
  `GMRFLib_tabulate_Qfunc_core()` aborts at `Q->a[0] >= 0`, or the
  factorisation fails and the trust region, whose damping can push such a
  diagonal further down, fails or ends early; an early end returned the
  damped approximation as the posterior's. The fix:
  * the tabulation returns `GMRFLib_EPOSDEF`, which
    `GMRFLib_init_problem_store()` passes on, as it does a failed
    factorisation;
  * where an iteration's precision is not positive definite, `cmin < 0`
    and the data are not all Gaussian, the iteration expands the
    likelihood again with the curvature bounded at 0 and takes that step,
    halved until the log density `Σ dᵢ log π(yᵢ | ηᵢ) − ½xᵀ(Q + diag c)x +
    bᵀx` rises (`GMRFLib_newton_log_density`: serial, in a fixed order,
    with explicit `fma`s, as is the update of the mode). Such an iteration
    neither converges nor diverges, and the next is not compared with it;
  * where the trust region ends above `lambda_lim`, the iterations continue
    without the damping from its mode. Where they fail there too, the
    damped call is repeated from its start and kept, with a warning ("the
    Newton iterations converged only for a damped precision"): the official
    program's result, bit for bit.

  The topic branch's three files compile alone (`-Wall`, with its own
  headers). Machine code (d03d4cd against b745bff): 5,331 functions
  identical; 59 differ, 14 by the placement of data and 45 by their
  instructions (8 without floating point, 35 with the same floating-point
  operations), and new kinds of operations only in
  `GMRFLib_init_GMRF_approximation_store__intern` and
  `GMRFLib_tabulate_Qfunc_core`. `GMRFLib_newton_log_density` is new
  (scalar `fmadd`s in source order), and GCC now clones the expansion's
  outlined loop (`._omp_fn.0.constprop.0`).

  125's reproducer (brinla's `usair`, a Student-t regression; constant
  clock, 1:1 threads, TAUCS). With `cmin = -1e300` or `-Inf`, d03d4cd's
  program aborts at the assertion and b745bff's fits: θ mode about
  (−5.271, 1.708), mlik about −207.29, the Hessian of log π(θ | y) with
  eigenvalues 12.8 and 2.0, 40 bounded iterations at the first θ points
  (among them θ = (0.005, 5.0)) and one early end of the trust region,
  after which the undamped iterations converge. With `cmin = 0` its trust
  region ends early (λ = 1e4) and the undamped iterations fail, so b745bff
  gives d03d4cd's result, bit for bit, with the warning. This model is not
  repeatable from one `inla()` call to the next, with either program: four
  calls in one R session gave four results (mlik −207.2953 to −207.2966, θ
  modes 0.002 apart). Run directly on one saved model directory, the
  program gives the same output every time, and the two programs agree bit
  for bit (at `cmin = 0`, and at `−1e300` and `−Inf`, which give identical
  results); an `inla()` call and a direct run of the same model directory
  can differ. The program's 64-byte alignment check fails in these runs
  (its BLAS is ArmPL's). 124's ST4 varies the same way. The goldens' fits
  repeat within a session (their reruns' noise is 0) and between the
  survey's runs below. The reproducers of 022 and 049, which abort at the
  assertion with d03d4cd's program, fit with b745bff's.

  The golden survey: all 154 scripts, with an audit build of b745bff (the
  same arithmetic plus a line per event in a file; identical output on the
  reproducer's model directories), into `build-inla-fixes/goldens-b745bff`.
  * 526 trust regions in 10 scripts, 490 of them ending at λ ≤ 1e-6, as
    before.
  * 36 early ends, 18 in each of `golden_inla()`'s two runs. In 17 the
    undamped iterations fail and the damped approximation is kept, and
    those goldens are unchanged: `compat_control_inla_cmin_inf` (the
    Student-t fit at `cmin = Inf`) 1, `likelihood_families_gaps` 2,
    `likelihood_families_m17` 1, `likelihood_families_mdata` 12 and
    `likelihood_links_gaps` 1. In one the undamped iterations converge:
    `family_mix_mloggamma`, whose integration grid gains θ = (5.613, 1.222),
    0.90 below the mode's log posterior, which the official program's
    damped approximation left out. The five configurations after it move
    by up to 3.7e-5 in log posterior (their inner optimisations start
    elsewhere), the fixed effects' means by 0.008 sd and their sds by
    2.3%, and the integrated mlik by 0.059; θ's mode and the
    hyperparameters' summaries are unchanged.
  * Bounded iterations: 4, all in the new
    `compat_control_inla_cmin_nobound` (2 in each run).
  * Of the 534 goldens written, 528 are identical to the package's.
    Besides `family_mix_mloggamma`, `bru_api_predict`,
    `bru_diagnostics_lgcp` and `selection` differ in their random draws
    only, and `marginal_utilities` because the package's was written from
    an older `poisson_iid_rw1` golden (the input tables differ by 1e-8);
    main's are kept. The five scripts added since (`ar1_mean`,
    `compat_a_local`, `compat_seasonal_scaled`, `inlabma_sids`,
    `joint_models`) have no trust region; their goldens are identical but
    `compat_a_local`'s, whose θ mode differs by 1e-4: the same model files
    give the package's result from one R session's `inla()` call, and the
    survey's from the survey's calls and from direct runs, with either
    program (bit for bit on a saved model directory); main's is kept.

  The two goldens that 125 changes or adds were written again with
  b745bff's program (identical to the audit run's, as are the two scripts'
  other 25): `family_mix_mloggamma`, and the new
  `compat_control_inla_cmin_nobound`, the Student-t fit with outliers at
  R-INLA's default `cmin = -Inf`, on which d03d4cd's program fails (its
  rerun noise is 0). The official program's
  `compat_control_inla_cmin_default` stays. A third, also new,
  `compat_control_inla_cmin_nobound_lm`, is a Student-t regression whose
  first Newton step from R-INLA's initial values is bounded and halved 11
  times (the script's last case, after which its other goldens are
  unchanged). The package's INLACompat follows the program in
  `compat_newton_mode` (the bounded retry, and the halving with
  `CompatNewtonLogDensity`, R-INLA's log density in its order and `fma`s)
  and `laplace_newton` (`undamped_mode`): with the companion, the two new
  goldens and `compat_control_inla_cmin_inf`, whose trust region ends early
  and keeps the damped approximation with the warning, agree bit for bit,
  and `family_mix_mloggamma`'s configurations, the new one among them,
  within the tolerances of its tests.
* **126** (censored and truncated survival likelihoods lose their digits
  where the survival function is small):
  `fix/126-survival-truncation-precision-loss`, a single commit on b696fc7
  (8ebea4a), cherry-picked onto `fixes` (e2fe1f1) and built incrementally
  (b745bff's program kept). `loglikelihood_generic_surv()` computed every
  censored and truncated term from the family's CDF clamped to
  `[eps, 1 - eps]` (`eps = 0.001 FLT_EPSILON`): `1 - F(t0)` for a truncation,
  `log(1 - F)` for a right-censored observation, `log1p(F - 1)` for a
  left-censored one and `F(upper) - F(lower)` for an interval, which keep
  only a few digits where `S` or `F` is small and are constant beyond the
  clamp; the Newton iterations' 5-point stencil (step 1e-4) multiplies that
  rounding by 5e8. The fix takes the terms from each family's
  `logsurvival_<family>()`: minus the cumulative hazard (exponential,
  Weibull, Gompertz, defective Gompertz), `-log1p(1/w)` for the CDF
  `1/(1 + w)` (log-logistic, quantile log-logistic), Rmath's
  `pgamma(t, shape, scale, 0, 1)` (gamma, modal gamma, gammajw) and
  `pnchisq(t, df, ncp, 0, 1)` (fmri), and for lognormalsurv
  `inla_logsurv_normal_fast()`, the approximation's `log S` without its
  cancellations. An event is `log f(t) - log S(t0)`, a right-censored
  observation `log S(t) - log S(t0)`, a left-censored one
  `log1mexp(log S(t) - log S(t0))`, an interval
  `(log S(lower) - log S(t0)) + log1mexp(log S(upper) - log S(lower))`, and
  an event in a known interval `lf - (log S(lower) + log1mexp(…))`, where
  `log1mexp(d)` is `log(fmax(-expm1(d), eps))` for `d > -log 2` and
  `log1p(-exp(d))` otherwise (FDIFF's floor, on the probability of the
  interval given survival to its lower end), and `log S` is bounded below
  at `-DBL_MAX` (`fmax`), so that an infinite rate keeps the terms finite.
  The cure fraction enters as before (`logsum(log1p(p - 1), log1p(-p) +
  …)` for a right-censored observation). The families' CDFs (`m < 0`, also
  the non-survival families' PIT values) are unchanged.

  The topic branch's three files compile alone (`-Wall`). Machine code
  (b745bff against e2fe1f1): 5,274 functions identical; 118 differ, 24 by
  the placement of data and 94 by their instructions (20 without floating
  point, 73 with the same floating-point operations), new kinds of
  operations only in `loglikelihood_generic_surv`; 12 functions are new
  (the 11 `logsurvival_<family>` and `inla_logsurv_normal_fast`). The only
  fused operations in the new code are the link's `off + scale * x`, as in
  every family's CDF; the bounds are `fmaxnm` (vectorised as `fmaxnm.2d` in
  the wrapper's loops, as are its subtractions), the libm functions scalar
  calls (`exp`, `expm1`, `log`, `log1p`), and Rmath's `pgamma` and
  `pnchisq` statically linked. 126's reproducer (frailtypack's readmission
  data in calendar time, Weibull with left truncation and an iid frailty;
  constant clock): the shape is 0.8421 (sd 0.0374) in years and in days,
  the frailty's precision 0.9181 and 0.9183, as ExactNumerics' (b745bff's:
  0.8117 (0.0071) and 0.8202 (0.0205); the official program's: 0.8419
  (0.0142) and 0.8426 (0.0113)).
* **127** (lognormalsurv's censored and truncated observations take their
  probabilities from an approximation of the normal CDF):
  `fix/127-lognormalsurv-approximate-normal-cdf`, a single commit on
  `fix/126` (0d8ff01), cherry-picked onto `fixes` (80a32a9) and built
  incrementally (e2fe1f1's program kept). `logsurvival_lognormal()` takes
  `log S(z) = pnorm(z, 0, 1, 0, 1)` from Rmath instead of the approximation
  `inla_cdf_normal_fast()` (`S` 8.5% too small at z = 2, 34% at 3, 96% at
  6; `F` 25 times too small at −6), whose `log S` 126 had added; its other
  callers (PIT values, the skew-normal densities, pom's probit link,
  tweedie) are unchanged. Machine code (e2fe1f1 against 80a32a9): 5,323
  functions identical; 80 differ, 14 by the placement of data and 66 by
  their instructions (2 without floating point, 63 with the same
  floating-point operations, and `logsurvival_lognormal` with the same
  kinds in other numbers: it calls `pnorm5`); `inla_logsurv_normal_fast` is
  gone.

  The golden survey: all 161 scripts with 80a32a9's program, one R
  process at a time (68 minutes), into `build-inla-fixes/goldens-80a32a9`.
  529 goldens are identical to the package's. The known others differ as
  before (`bru_api_predict`, `bru_diagnostics_lgcp` and `selection` in their
  random draws, `joint_predict_*` in its Monte Carlo predictions, and
  `marginal_utilities`; main's kept), and four are not written by the
  scripts with this program (`ccd_designs`, the official program's
  `compat_control_inla_cmin_default`, `fm_mesh_2d_exact_predicates`,
  `fmesher_rcdt_exactinit`). The 18 that change are those with censored or
  truncated survival likelihoods: `compat_weibullsurv`,
  `criteria_{exponential,weibull}surv`, `family_{dgompertz, exponential,
  exponential_cure, exponential_neglog, fmri, gammajw, gamma, gompertz,
  loglogistic, lognormal, mgamma, qloglogistic, weibull, weibull_cure}surv`
  and `joint_sre_weibull`. None reaches the tails at its mode, so 126
  changes their terms in the last bits only (the first evaluations of
  log π(θ | y) differ by about 1e-8):
  * 15 move their posterior means by at most 1e-5 sd (median 1e-7 sd);
  * `family_lognormalsurv` by 2.3e-3 sd, 127's (with e2fe1f1's program,
    126 alone, by 2e-9 sd);
  * two fits are path-sensitive, not tail effects: their θ optimiser's
    paths diverge from those first-evaluation differences.
    `joint_sre_weibull` (INLAjoint's shared random effects with a Weibull
    baseline, whose follow-up INLAjoint splits at its 8 cutpoints: 377
    truncated rows, with `S(t0)` at least 0.013 at the mode) diverges at
    evaluation 10 of 138 and ends after 109 at a mode 0.0094 higher in log
    posterior, the Weibull's `alpha_intern` 2.840 where it was 2.627, along
    a flat direction: means move by up to 0.051 sd (median 0.01 sd), sds by
    up to 5%, the same with e2fe1f1's program. `family_weibullsurv_cure`
    diverges at evaluation 28 of 68 and moves by up to 2.2e-4 sd.

  The 18 were written again with 80a32a9's program, with five new ones
  from `compat_survival_tails.R`, for the tails (all reruns' noise 0):
  * `compat_survival_late_entry_{days,years}`: recurrent events in calendar
    time (40 patients, 354 left-truncated intervals), Weibull with an iid
    frailty; 127 rows have `S(t0) < 1e-6` at the mode, 87 below 1e-12 (the
    smallest 1e-35). The two units agree (shape 0.8172 and 0.8171, sd
    0.0452; the frailty's precision 1.0359 and 1.0360; the mlik by the
    Jacobian, 314 log 365.25). b745bff's program, with the clamped
    arithmetic, gives the shape's sd as 0.0000 and the frailty's precision
    as 49 in days, 0.0014 and 51 in years;
  * `compat_survival_tails_{loglogistic,gamma,lognormal}`: 50 rows from the
    model, five late entries at `S(t0) = 1e-9` (at the mode 1e-6 to 6e-8)
    followed by an event, a censoring, an interval, a left-censoring and an
    event in a known interval, and three rows at 1e-3 unconditionally.
    b745bff's program moves their means by up to 0.006, 0.22 and 0.74 sd.
    With 126 alone, lognormalsurv's approximate tails enter the late
    entries in full: the precision is 10.3 (sd 0.10) where it is 2.49 (sd
    0.52) with 127 (b745bff's: 2.75), so 126 and 127 belong together.

  The package's INLACompat follows both: `compat_survival_loglik` takes each
  family's `compat_logccdf` (minus the cumulative hazard, `-log1p(1/w)`, or
  Rmath's log upper tail through the companion), with the program's order
  of operations, its `log1mexp` (the branch at `-log 2`, the floor at `ε`)
  and its bound at `-floatmax`. With the companion, the five new goldens
  and the 18 written again agree bit for bit where their tests compare bit
  for bit; ExactNumerics agrees with them within 0.004 sd, and fits the
  late entries in days and in years alike.

* **003, completed** (the tweedie series' lower bound searched from the
  largest term): `fix/003-tweedie-series-drops-largest-terms`, amended
  (7384f884c, one commit on b696fc7), and on `fixes` as a follow-up of its
  first version (dfb9368, then FORK.md in 0e3e7f3), built incrementally
  (80a32a9's program kept as `Version_26.11.21-fixes-80a32a9`). The first
  version compared with the largest term's Stirling estimate, `a1 j*`, but
  still searched downwards from `jmax = max(10, j*)`. For `j* < 10` the terms
  rise from `jmax` towards `j*`, and when `j = 5`'s is already 30 below the
  largest the search stops there and leaves out `j = 1..4`, the largest: at
  `y = 0.00023, mu = 0.55, p = 1.544, phi = 1.88` the log-density is
  −33.78 with 80a32a9's program (and the official one's), 0.4857 with
  dfb9368's, the series' value (small observations, p below about 1.55 and
  a large dispersion: a rainfall series to four significant digits). The
  downward search now starts at `j*`; nothing changes when `j* >= 10`.
  Machine code (80a32a9 against dfb9368): 5,388 functions identical, 15
  differ, 14 only in the placement of the data they address and
  `dtweedie2` in its instructions (the same kinds of floating-point
  operations in other numbers).
  * Goldens: `family_tweedie` and `criteria_tweedie` (the same fit) move by
    up to 1.6e-3 sd (the θ mode by 9e-4 in `p`'s internal scale, the mlik
    by 2.7e-4), and the new `family_tweedie_small` (p = 1.54, phi = 1.9,
    three trace amounts among 60 observations) is the regime the first
    version missed. The package's INLACompat follows (`inla_tweedie_series`
    searches downwards from `j*`), bit for bit with the companion.

* **129** (the Wishart prior's Jacobian under `control.update`):
  `fix/129-update-prior-keeps-wishart-jacobian` (426d9a675, one commit on
  b696fc7), on `fixes` as 515ff58 (FORK.md in 79cce68), built incrementally
  from dfb9368's tree (dfb9368's program kept). With `control.update`,
  `extra()` sets `evaluate_hyper_prior = 0`, which zeroes every
  `PRIOR_EVAL()`, but the Wishart models (`iid2d` to `iid5d`, `intslope`)
  added their Jacobian outside it, so the update's density was multiplied
  by ∏ τᵢ ∏ (1 − ρᵢⱼ²)/2. The fix adds the Jacobian only with the prior.
  Found through vignette 11's conflict p-values (`inla.cut()` on the BUGS
  rats, `iid2d` and a copy): its within-group fits differed from the first
  evaluation by θ₂ + θ₃ + log((1 − ρ²)/2); with the fix INLACompat's refits
  and p-values are R-INLA's bit for bit, and the 30 p-values move by up to
  0.0043. Machine code (dfb9368 against 515ff58's twin built as
  `dfb9368-upd`): 5,385 functions identical, 18 differ, 13 only in the
  placement of the data they address, four in the line numbers they pass
  to their error messages (`__LINE__`, 7 lines further down; one also in
  the offset of a constant it loads) and `extra` in its instructions.
  * Goldens: no golden changes (`control_update` and `inla_cut`, the two
    with `control.update`, have no Wishart model, and are bit-identical
    when written again); the new `control_update_wishart` (an `iid2d` with
    a copy, and an `intslope`, fitted to ten subjects and updated with six)
    has the fix's case. The package's INLACompat followed already for
    `iid2d`; it added `intslope`'s Wishart prior and a user model's prior
    with the term's constant even under the update, and now leaves them
    out. `iid2d` is bit for bit; `intslope`'s first fit parts from
    R-INLA's at evaluation 18 by 2e-6 in log π̃ (intslope's precision of
    1e8 makes its log density that noisy), so its update agrees to 2e-3.

* **128** (`iniparser_getline()` wrote the terminating `'\0'` one byte past
  its buffer for every line of `Model.ini` of `BUFSIZ` − 1 characters or
  more, 1023 on macOS, as `iidkd`'s Wishart parameters): `fix/128-iniparser-getline-heap-overflow`
  (509101207, one commit on b696fc7), on `fixes` as 3a8d374 (FORK.md in
  078b6f9), built incrementally from 515ff58's tree (515ff58's program
  kept). It changes no result: it stops the heap corruption that crashed
  `inla.run.many()`, and so INLAjoint's `predict()`, in about one run of
  three. Machine code (515ff58 against 3a8d374): 5,402 functions identical,
  and `iniparser_getline` alone differs (no floating point). The 59 goldens
  of `control_update_wishart`, `control_update`, `compat_safe`,
  `likelihood_criteria_m15` (`criteria_tweedie` among them),
  `compat_latent2` (`iidkd`'s long line among them), `result_helpers` and
  `likelihood_families_m15` (the Tweedie and pom goldens among them),
  written again with 3a8d374's program, are bit-identical to those here.

* **132** (`mfunc_cgeneric()` asserted that the names of the other
  hyperparameters were set, which only `Qfunc_cgeneric()` did, on its first
  call, while `GMRFLib_bfunc_eval()` evaluates a model's mean before its
  precision: with `internal.opt = FALSE`, which skips the timing runs that
  evaluate a precision first, every `cgeneric` model aborted):
  `fix/132-cgeneric-mean-before-precision-abort` (111d74e6c, one commit on
  b696fc7), on `fixes` as 4f38f9e (FORK.md in 7199d51), built incrementally
  from 3a8d374's tree (3a8d374's program kept). It changes no result: both
  functions now set the names through one helper. Machine code (3a8d374
  against 4f38f9e): 5,370 functions identical; `Qfunc_cgeneric` and
  `mfunc_cgeneric` differ in their instructions, and the helper is new; 19
  others differ only in the line numbers they pass to their error messages
  (6 lines further down) or in their alignment, and 12 in the placement of
  the data they address, all with the same floating-point operations. The
  40 goldens of `rgeneric_mean`, `gaussian_regression`, `control_update`,
  `compat_latent2` and `extended_models`, written again with 4f38f9e's
  program, are bit-identical to those here.

* **131** (all-Gaussian data's log posterior of the hyperparameters from
  the likelihood's expansion about 0: its terms, about κΣy²/2 for a
  precision κ, cancel, and its constants come from a three-point difference
  with a step fixed at 1e-4, multiplied by η²):
  `fix/131-gaussian-data-large-precision-loses-digits` (254832a80, one
  commit on `fix/125`, whose `GMRFLib_newton_log_density()` it calls), on
  `fixes` as 0a32e95 (FORK.md in 2452d8f), built incrementally from
  4f38f9e's tree (4f38f9e's program kept; 01dfdd1's, the same code under a
  first commit message, wrote most of the goldens below, and its machine
  code differs from 0a32e95's in the build tag alone). For Gaussian data,
  `GMRFLib_ai_marginal_hyperparam()` now takes the log density of the
  latent field and the data at the mode minus the Gaussian approximation's
  there, which is the same in exact arithmetic; the recomputation of the
  constants at the mode is left in place, unused. 131's reproducer
  (deterministic): the log marginal likelihood's error with ρ and τ fixed
  is −4.2e-7 (data of about 2) and 2.6e-7 (ten times those) at every
  precision from e^10 to e^25, against −42.9 and 4340 at e^25 with
  3a8d374's program; what remains is the 7 significant digits of the fixed
  τ and ρ in `Model.ini` (the exact value at those agrees to 2e-9).
  `slm`'s documented example (Boston, ρ and τ free, "zero variance" e^25)
  gives a log marginal likelihood of 103.37 (−612.55 with 3a8d374's
  program; 103.34 at e^10), and INLABMA's `sem.inla()` on the Columbus
  crime rates at e^25 fits every ρ of its grid, within 0.5 of the log
  marginal likelihoods at e^10, where with 3a8d374's program they were
  about 150,950 below them and one fit aborted. Machine code (4f38f9e
  against 01dfdd1): 5,359 functions
  identical; `GMRFLib_ai_marginal_hyperparam` (with
  `GMRFLib_newton_log_density` inlined) alone differs in its
  floating-point operations; 29 others differ in the line numbers they pass
  to their error messages (36 lines further down) or in their layout
  (`GMRFLib_gcpo`'s branches), and 15 in the placement of their data.
  * The golden survey, all 170 scripts with 01dfdd1's and 0a32e95's
    programs, one R process at a time (`build-inla-fixes/goldens-01dfdd1`,
    7.9 hours on a loaded machine, and the four that main added since in
    `goldens-0a32e95-main`): 111 goldens change, every one a fit with
    Gaussian data or computed from one, as the probe (part 4 of the fix's
    specification: INLACompat with the change, a full run of the suite)
    predicted, with three more of the same kind that it had not listed
    (`compat_lincomb_apredictor`, `latent_rw_cyclic_scaled` and
    `excursions`'s AR(1) fit); the known others differ as before in their
    random draws (`bru_api_predict`, `bru_diagnostics_lgcp`,
    `joint_predict_*`, `marginal_utilities`; main's kept).
    The first evaluations of log π(θ | y) differ by 3e-10 to 1.5e-4, most
    by 1e-8 to 1e-5, and the θ optimiser carries that along its path:
    89 move their posterior means by at most 1e-4 sd, and five
    more by at most 7.4e-4 sd (`barrier`'s fit of 52 evaluations,
    `latent_mec_default`, `intslope_gamma`, `inla_cpo`'s Gaussian fit and
    `spde_fractional_gaussian`). The others are path-sensitive, and their
    shifts are not corrections:
    * the improper posteriors (by design: an rw1 without its constraint
      next to an intercept, posterior sds of order 1e6)
      `compat_group_rw1_noconstr_iid_intercept` and
      `compat_group_rw1_noconstr_ar1_intercept`: their first evaluations
      differ by 3.9e-5 and 8e-5 (the expansion at 0 rounds along the
      improper direction), their paths part at evaluations 3 and 5 (13 and
      24 evaluations, where there were 10 and 12), θ̂ moves by 0.73 and
      0.45, the log marginal likelihood by 0.24 and 4.8, and the means by
      up to 48 and 23 sd: not a regression;
    * pc.ar's fit in `prior_gaps`: its partial autocorrelations sit at the
      PC prior's cusp at 0, where the Hessian of log π(θ | y) has no limit
      (second differences of −2.2e4 and −1.7e5 at steps 0.005 and 0.001),
      and the AR's precision is nearly flat; the first evaluation differs
      by 1.6e-6, the path parts at evaluation 5, θ̂ moves by 0.0098 and
      the log marginal likelihood by 1.5;
    * M18's `latent_log1exp` (first difference 7.5e-8, parting at
      evaluation 3; θ̂ 0.012, mlik 0.11, means 0.11 sd), `latent_sigm`
      (0.0038 and 0.0021) and `latent_revsigm`; their fitted values, nearly
      deterministic given θ (sds of 4e-9), move by up to 2e7 of those sds;
    * the fgn fits `latent_fgn` and `compat_latent_fgn` (mlik 0.0096),
      `bru_fgn` (first difference 9.8e-8, parting at evaluation 2; mlik
      0.017, means 0.009 sd) and `bru_fgn2`, and the copies of
      `latent_copy` and `compat_latent_copy` (first difference 4.7e-7,
      parting at evaluation 3; mlik 0.012, means 0.005 sd);
    * inlabru's iterated fits (`bru_nonlinear_m2`, `_m3`, `bru_rerun_m2`,
      `bru_eval`), whose last iteration starts from the previous one's
      mode: up to 0.0066 in θ̂, 0.0017 sd in the means.
    One shift is the fix's: intslope's update in `control_update_wishart`,
    whose precision of 1e8 made the expansion at 0 cancel, moves by 0.14
    at its first evaluation (its path parts at evaluation 5; means move by
    0.003 sd). INLACompat now follows that update bit for bit, where its
    noise had let it agree to 2e-3 only (above, 129).
  * Two new goldens, `slm_zero_variance` and `gaussian_large_precision`
    (all reruns' noise 0): 131's reproducer's model with ρ and τ fixed at e^20 and
    e^25, its data and ten times those, and free; a queen grid whose ρ
    bounds come from W's eigenvalues, which R writes to `Model.ini` to 7
    significant digits; and iid effects observed with precision e^18, data
    of about 30. With the hyperparameters fixed, the log marginal
    likelihoods are exact to 2e-9 (slm) and 1.2e-7 (iid and intercept,
    whose posterior is ill-conditioned) at the hyperparameters as
    `Model.ini` holds them.

  The package's INLACompat follows: `compat_newton_mode` takes
  `CompatNewtonLogDensity` at the mode, with the caller's diagonal, minus
  `gmrflib_logdensity_at` there, and the CHOLMOD path the same. The prior's
  quadratic form there evaluates each model's Qfunc at both orders of a
  pair, and `inla_spde3_Qfunction(i, j)` is not symmetric to the bit (the
  terms of M₁, and its M₃ sum over the neighbours of i on ties):
  `spde3_gaussian` parted from the fixed program at evaluation 5, by 1 to 3
  ulps in that form alone (the instrumented build of
  `diagnosis/build_trace.sh`, which now builds from `fixes` too, gave the
  log-likelihood, η and the mode equal), until INLACompat took spde3's values
  below the diagonal in that order (`compat_transposed_precision`). With
  the companion, every golden written again and the two new ones agree bit
  for bit; ExactNumerics agrees with the new ones' exact values. Under
  INLACompat, `slm`'s bounds of ρ are now rounded to 7 significant digits
  as R writes them (`ini_latent`): the documented example's fits, whose
  bounds come from eigenvalues, are then R-INLA's bit for bit, where they
  differed by 5e-4 from the first evaluation.

* **134** (the Newton iterations for the latent mode stopped below
  `tolerance.step` only, and ended as diverging where a step was 4 times
  the previous one: below their rounding floor the steps never reach the
  tolerance, their rounding noise ended the iterations, and the trust
  region's damped approximation, whose mode is not the posterior's, was
  kept): `fix/134-newton-tolerance-below-rounding-floor` (9341e2976, one
  commit on b696fc7), on `fixes` as 8a9f5a1 (adapted to 125's floored
  steps; FORK.md in cb2365a), built incrementally from 0a32e95's tree
  (0a32e95's program kept). The iterations now stop where steps below
  1e-7 (1 + max|x|) no longer shrink, or shrink so slowly that what remains
  is below that too: ExactNumerics' rule (`rounding_floor`), with its
  constants. Machine code (0a32e95 against 8a9f5a1): 5,362 functions
  identical; `GMRFLib_init_GMRF_approximation_store__intern` alone differs
  in its floating-point operations; 26 others differ in the line numbers
  they pass to their error messages (6 lines further down), and 15 in the
  placement of their data. Reproducers (134's, and with the constant
  clock): poisson_iid_rw1's model with `tolerance.step` 1e-14 and 1e-16
  gives the default fit's log marginal likelihood, −52.32843, where
  0a32e95's program gave −97.32 and −176.58 (with 1e-6 to 1e-12 the two
  programs are bit-identical); vignette 60's `inla.rerun()` of the robins
  fit (three SPDE fields, 2535 latent nodes, steps of 2e-9 to 1e-8 at the
  floor) takes 42 s and ends at a log posterior of −33407.48 at the mode
  (the fit's −33408.31), where it had not ended after 20 minutes; the
  reproducer's linear trend and rw2 on 100 times (steps of about 1e-9 at the
  floor) reruns to the fit's log marginal likelihood (−205.4533 for
  −205.4530), where the official program's rerun gives −210.12.
  * The golden survey, all 170 scripts with 8a9f5a1's program
    (`build-inla-fixes/goldens-8a9f5a1`, 1.1 hours): no golden changes.
    562 of the 570 goldens are bit-identical to those here; the other 8
    differ only where they differ from run to run, their fits
    bit-identical: the random draws of `bru_api_predict`,
    `bru_diagnostics_lgcp`, `joint_predict_*`, `marginal_utilities` and
    `selection`, and `latent_2diid`'s `ID` column of the 2diid's second
    half, which holds values such as 2.1e-314 that change from run to run
    (main's kept for all). The probe (part 3 of
    the fix's specification: INLACompat with the rule, a full run of the
    suite) predicted none: the rule fired only in the refit of a joint
    model that no golden holds (1,185 latent nodes, steps of 2e-9 to 7e-9).
  * A new golden, `compat_newton_floor` (all reruns' noise 0):
    poisson_iid_rw1's model with `tolerance.step` 1e-14 and 1e-16, and
    `inla.rerun()` of a linear trend and an rw2 on the same 100 times
    (Poisson counts), whose steps settle at about 1e-9: the rw2's null
    space holds the trend.

  The package's INLACompat follows: `compat_newton_mode` and the CHOLMOD
  path take `rounding_floor`, now one rule for both numerics, on the
  iterate before the step and ahead of the divergence test. With the
  companion `compat_newton_floor` agrees bit for bit, without a recovery;
  with the rule off its fits take the damped approximation and differ.

* **136** (the likelihoods' curvatures by five-point differences with a
  step of 1e-4: the second difference multiplies the rounding of the
  log-likelihood's values by 16/(3 h²), the values are rounded at the
  magnitude of the terms a likelihood adds, about y |η| for the negative
  binomial, and for counts in the thousands log π(θ | y) varied by 1e-3
  between evaluations at the same θ):
  `fix/136-likelihood-derivative-step-rounding-noise` (ea1eae9c3, one
  commit on b696fc7), on `fixes` as 59a9bf2, and **135** (2diid's
  `summary.random` IDs of its second half read past the end of its
  locations, changing from run to run):
  `fix/135-2diid-summary-ids-read-past-locations` (e39d7553a, one commit
  on b696fc7), on `fixes` as 5267481 (FORK.md in ddcfae7 and c30cdc8),
  built together, incrementally from 8a9f5a1's tree (8a9f5a1's program
  kept). The five-point step's default is now 1e-3 (the seven-point stencil
  keeps 5e-4, and Gaussian data take 1), and the 2diid model's second
  components take the units' locations. Machine code (8a9f5a1 against
  5267481): 5,379 functions identical; `inla_parse_ffield` differs in 135's
  code,
  `inla_parse_INLA` in the step's constant and the line numbers after the
  comment, `inla_parse_problem` in the build tag; 10 others differ only in
  the line numbers they pass to their error messages (10 or 20 lines
  further down), and 12 in the placement of their data. The verbose logs
  give the step as 0.001 (0.0001 before). Reproducers (the constant
  clock): 136's first example (3000 negative binomial counts with an iid
  effect at fixed θ, from six starts 1e-9 to 6e-9 from the mode) spreads
  its log marginal likelihood over 3.2e-5 (4.7e-3 with the official
  program); its second (vignette 60's American robins, eight
  hyperparameters, empirical Bayes) stops 0.092 below the reference mode
  in log posterior from each of its four starts (the official program:
  0.33); 135's three runs give the IDs 1, …, 60 in both halves; vignette
  33's bike rentals (negative binomial) give a log marginal likelihood of
  −6066.056447 and θ̂ (3.100022, 6.604752, 10.893193), for −6066.057149 and
  (3.100173, 6.604442, 10.901435), which INLACompat with the step
  reproduces bit for bit.
  * The golden survey, all 172 scripts with 5267481's program
    (`build-inla-fixes/goldens-5267481`, 81 minutes, niced on a loaded
    machine; `compat_seasonal_scaled.R`, whose data the vignettes'
    reorganisation had moved, again after its path was fixed): no fit of
    Gaussian data changes (the Gaussian fits of the ten goldens that also
    hold others are bit-identical; `smaller_options`' fit with
    `disable.gaussian.check` moves by 3e-8), and every golden with a fit of
    non-Gaussian data does: 393, the 358 that the probe (part 4 of the
    fix's specification: INLACompat with the step, on the 86 test files
    that the coverage map selects for `derivative_method`) loaded, the 28
    PIT goldens and five other fits that it did not load
    (`criteria_exponentialsurv`, `criteria_weibullsurv`, `excursions`'
    Poisson rw1, `latent_besag_scale_scotland`, `compat_safe_off`), and the
    fits of `bru_api_predict` and `marginal_utilities`, whose random draws
    differ too (main's kept: their tests compare draws within their Monte
    Carlo errors, and R's utilities on the golden's own marginals).
    `latent_2diid` changes in its 60 IDs alone (135), and `joint_predict_*`
    in their random draws alone (main's kept). Of the
    608 fits, 587 move by at most 3.8e-3 sd in their means, 8e-4 in the
    log marginal likelihood and 2.3e-3 in θ̂, with medians of 5e-7 sd,
    1.6e-6 and 1.8e-6; their first evaluations of log π(θ | y) differ by
    a median of 2.2e-8. The other 21 are path-sensitive: their first
    evaluations differ by 1e-9 to 1e-6 (the S families' by more, below),
    their paths part at evaluations 2 to 5, and their shifts are not
    corrections. Those of the specification's table moved as the probe
    predicted, to two digits:
    * INLAjoint's `joint_multi` (first difference 3.1e-7, parting at
      evaluation 5, with 110 evaluations where there were 100; log marginal
      likelihood 0.16, θ̂ 0.019), `joint_cv_cs` (−6.1e-7, 4; 0.031,
      0.0058; its association copies' marginals, bimodal over the sign of
      their scaling β, 0.66 ± 0.76, move by up to 17 sd),
      `joint_sre_weibull` (8e-8, 4; 0.027, 0.037) and `joint_sre_ind`
      (1.8e-7, 4; 3.7e-4, 1.0e-3);
    * `family_iidlogitbeta_loga` (−5.8e-5, 3; 0.034, 0.0055), whose
      posterior is flat, and `family_weibullsurv_cure` (2.3e-8, 2; 0.032,
      0.002);
    * `knmodels`' type IV fits, whose precisions are flat (2d, 3d and 4d:
      1.6e-7 to 3e-7, 3 and 4; up to 0.012);
    * `compat_control_inla_hessian` (−1.2e-9, 2; 0.0072, 2.3e-7), whose
      deliberately pathological options (a diagonal Hessian, skewness
      scales not normalised) make its hyperparameters' marginals move by
      up to 492 sd, and `compat_control_inla_cmin_inf` (6.2e-8, 5; 0.0022,
      0.0039), whose adaptive loop starts at the default step;
    * the 24th of `inlabma_sids_bma`'s fits (8.0e-4).

    Nine more, which the probe failed too, without printing the sizes, or
    whose files it did not run (`lgcp_1d_spde`, `inla_cut`):
    * `family_sn` and `criteria_sn` (one fit: 3.6e-9, parting at
      evaluation 3, with 92 evaluations where there were 89; 0.43, 8.6e-3,
      means 0.18 sd), a skew-normal with an iid effect whose precision,
      2e4 ± 9e3, is that of a vanishing effect, flat in its log;
    * `family_egp` (−5e-7, 2; 0.10 in the Gaussian approximation's log
      marginal likelihood, 0.021 in the integrated one, θ̂ 9.5e-4), whose
      tail is 0.07 ± 0.11;
    * `lgcp_1d_spde` (−8.4e-9, 2; 0.011 in the integrated log marginal
      likelihood alone, θ̂ 3e-6), whose range, 67 ± 102 on [0, 10], places
      its outer integration points far out;
    * `family_stochvolln` (5.1e-8, 2; 4.3e-3), `family_stochvolnig` (6.3e-8,
      2; 2.5e-3, 5.3e-3; the AR's precision 2e4 ± 2e4), `family_pom`
      (7.5e-9, 2; 2.4e-3) and `family_exppower` (3.2e-9, 3; 1.2e-3);
    * `inla_cut`'s large counts: group 2's fit without its counts and its
      fit of them alone (θ̂ 4.1e-3; 2.0e-3 and 3.8e-3), where the other 11
      group fits move by 1e-5 at most: counts in the thousands, the fix's
      own class;
    * `family_1poissonS` (below).

    Where `family_sn` and `family_egp` stop now, log π(θ | y) is higher
    than where they stopped: by 8.0e-4 and 2.7e-6 with 5267481's program
    (8.0e-4 and 2.4e-6 with 8a9f5a1's), both points evaluated in one run as
    a user design (`int.strategy = "user"`). ExactNumerics agrees: its mode of
    the skew-normal is 0.030 of R-INLA's posterior sds from where 5267481's
    program stops and 0.034 from where 8a9f5a1's did, and its log π(θ | y)
    is higher at the former by 1.0e-3; its mode of egp is 2.6e-4 sd from the
    former (2.5e-8 below it in log π(θ | y)) and 2.0e-3 sd from the latter
    (1.9e-6 below).

    The zero- and one-inflated S families (`0poissonS`, `1poissonS`,
    `0binomialS`) start at a degenerate θ, β = (−4, 0), where the inflation
    probability is nearly unidentified: its logit drifts (to −17 for
    1poissonS), where the likelihood is flat, and log π(θ | y) there
    moves by up to 1 with any change of the step
    (1poissonS: −682.72, −683.29, −682.23 and −682.24 with the old default,
    an explicit 1e-4, an explicit 1e-3 and the new default; with the
    explicit 1e-4 the inner mode's intercept is −14.8). Their first
    evaluations differ by 0.33, 1.07 and 1.9, and they end within 7.4e-4,
    2.6e-3 and 4e-6 in the log marginal likelihood. Fix 125's fallback to
    the damped approximation, at θ far from the mode, now fires 16 times in
    0poissonS's run (0 before), 8 times in 1poissonS's (10) and 14 times in
    0binomialS's (14). `family_gamma_inverse` (mean 1/η) twice reaches the
    rescue of a non-finite curvature (a stencil point beyond η = 0, at a θ
    far from the mode); its fit moves by 2.8e-7 in the log marginal
    likelihood.
  * A new golden, `nbinomial_large_counts` (all reruns' noise 0): 300
    negative binomial counts (mean e^8, size 2) with an iid effect of 30
    groups, at fixed θ from the mode and from three starts 1e-9 to 3e-9
    from it, and free. Its log marginal likelihoods at fixed θ spread over
    1.45e-5 (9.1e-4 with 8a9f5a1's program); the free fit moves by 2.2e-3
    in the log marginal likelihood and 3e-3 in θ̂. ExactNumerics' free fit
    is 0.003 of R-INLA's posterior sds from its θ̂, and 3.4e-3 from its
    Gaussian approximation's log marginal likelihood.

  The package's INLACompat follows: `INLA_DEFAULT_STEP` is
  `INLA_STEP_SCALE * 1e-3`, for the Newton iterations' expansions
  (`derivative_method(::INLACompat, ::ControlINLA)`) and everywhere else
  that R-INLA takes `step.len` (the criteria's and CPO's expansions, the
  saturated deviance, `ll.info`); the three-point initial values keep
  1e-4. With the companion, every golden written again and the new one
  agree bit for bit: the 109 test files that the changes select pass, with
  these tests changed for the new step:
  * the official program's `compat_control_inla_cmin_default` is compared
    with that program's step too (`rinla_control`, test/rinla_bugs.jl), as
    a `ControlINLA`: `control_inla`'s `step_len` is rounded to the 7 digits
    that R writes, and the official default is 1e-4 (1 + 1.1e-10). Its θ
    stage is that program's bit for bit again, and the test now checks the
    warning of 125's fallback there, as `compat_control_inla_cmin_inf`, the
    fixed program's fit, no longer has one: with the new step its trust
    region does not end early;
  * R-INLA's new path for `taucs_poisson_iid_rw1` evaluates its mode three
    times, with Newton iterations started elsewhere (−log π̃ 54.03749545211,
    54.037495448353 and 54.037495448313), and takes the second: the trace's
    last value, 4e-11 higher in log π̃, is not the mode's, and the test
    compares with the trace's value at the mode that R-INLA prints;
  * `egp_negative`'s Laplace approximations at R-INLA's configurations start
    from R-INLA's mode, as `egp`'s do: from x = 0 the iterations with the
    new step stop elsewhere at one configuration.

  Without the companion, three fits' gaps grow past their tolerances, which
  are now about three times the gaps measured: `compat_control_inla_bstrategy`'s
  DIC and WAIC (1.08 and 1.01), the skew-normal's hyperparameters and
  marginal likelihoods (0.29 and 0.41; its group effect's precision is
  flat), and `lgcp_1d_spde`'s field (0.2 sds in its upper quantiles).
  INLACompat warns once per fit where it keeps a damped approximation, at
  each θ where R-INLA with the fixes does: now in 0poissonS's fit too,
  which is R-INLA's bit for bit; 1poissonS's and 0binomialS's warned
  before.

* **137** (the VB correction of the means forms its Newton matrix from a
  tabulation of the precision made before its iterations, so that its
  updates recompute the Gaussian approximation's precision at the mode,
  never the objective's Hessian):
  `fix/137-vb-mean-correction-hessian-never-updated` (943ae7b9a, one commit
  on b696fc7), on `fixes` as 7518907; **139** (an unconverged correction
  kept, its test unreachable): `fix/139-vb-mean-correction-unconverged-kept`
  (a879fb98a), on `fixes` as a17d977; and **138** (compact CPOs whose
  leave-one-out density the regularisation shapes, not flagged):
  `fix/138-cpo-regularised-density-bump-unflagged` (9d0538624), on `fixes`
  as 89036bf (its header conflict with 5267481's resolved); built together,
  incrementally from 5267481's tree, and with 074's follow-up below as
  53cccf2 (FORK.md in c4d04a2), the final build, whose machine code is that
  of the test build `89036bf-guardtest` but for `inla_parse_problem`'s build
  tag (5,403 functions identical). Machine code (5267481 against
  89036bf): 5,281 functions identical; of the 123 that differ, four differ
  in their floating-point operations, `GMRFLib_ai_vb_correct_mean_preopt`
  (137, 139), `GMRFLib_compute_cpodens` and its part, and
  `GMRFLib_ai_INLA_experimental`'s CPO loop (138); the others in the
  placement of their data (89) or the line numbers they pass (12), or in
  branch offsets with the same operations. Reproducers (the constant
  clock): 137's (300 Poisson counts with an iid effect of sd 2) corrects
  every configuration in 3 to 6 steps, the intercept −0.9724 (0.2696),
  where the official program abandoned 3 of 10 and gave −1.0601 (0.3909);
  139's (iidgamma's model) drops the correction with a warning with
  `iter.max` 24, 25 and 26, its last steps 0.0149, 0.0137 and 0.0131 sd, and
  the covariate stays at 0.7574; 138's flags all 60 CPOs, among them the
  six that were 124 to 1327 times too small without a flag, with their
  values unchanged;
  vignette 73's serotine bats with the correction give the intercepts
  −6.0279 (1.2755) and −9.8384 (1.2734), with no correction abandoned.
  * The golden survey, all 173 scripts with 89036bf's program
    (`build-inla-fixes/goldens-89036bf`): the θ stage of every fit is
    unchanged. Every fit with a VB correction of the means moves after it:
    542 fits in 388 goldens, by a median of 1.7e-5 sd in their latent
    means; the largest are `compat_vb_options`' fit with `iter.max = 2`,
    0.07 sd, whose unconverged corrections 139 drops, egp with a negative
    tail, 0.013 sd (its correction was abandoned at five configurations and
    kept unconverged at three), the gamma with an inverse link, 0.012 sd
    (one kept unconverged; the mean and sd of its fitted values, 1/η with η
    0.92 ± 0.30, are not finite in exact arithmetic and move by 0.35 sd),
    and bgev, 2.4e-3 sd. The specification's per-correction changes (up to
    1.01 sd for egp with a negative tail) are those of single
    configurations; mixed, they are these. 138 adds 1,273 failure flags in
    81 fits of 78 goldens and removes none; 565 flags that were fractional
    change with the configurations they mix (CPO values change only
    through the VB correction). `inla_cpo`'s Poisson fit now flags observation 5,
    so `inla.cpo()` refits it, and its Gaussian fit (an rw1 with little
    noise) flags all 30. `bru_api_predict`, `marginal_utilities` and
    `joint_predict_*` change in their random draws too (main's kept).
  * `compat_group_improper` crashed in its fourth fit (an rw1 without its
    constraint next to an intercept, improper by design): a segmentation
    fault in `GMRFLib_free_tabulate_Qfunc()`, about one run in ten (4 of 40
    with 89036bf's program, 1 of 30 with 5267481 and 138 alone, 0 of 55 with
    5267481's). Guard Malloc found the cause, in 5267481's program too:
    `GMRFLib_ai_correct_cpodens()`, where no value of a leave-one-out density
    is finite, ends its search from the right at `idx = -1` and writes a
    byte before its work array (`Memset(&code[-1], 1, 1)`). The official
    program keeps NaN values and reaches it only where every value is
    infinite; with `fix/074`, which drops them, it is reached where every
    value is NaN, as at one configuration of this model. The byte, 0x01,
    lands in the neighbouring block of the allocator's size class; 138's
    two small arrays changed which block that is, a tabulated Qfunc's
    arguments, whose `Q_idx` became 0x0100000000000000. With a guard (no
    points where none is finite; the caller already treats four points or
    fewer as no density), the test build `89036bf-guardtest` runs clean
    under Guard Malloc and 40 times of 40, its machine code differs from
    89036bf's only in that function (and the line numbers after it, in 10
    others, with the same floating-point operations), and the four fits are
    those of 89036bf's runs that did not crash, bit for bit. `fix/074` is
    amended with the guard (6234ca58c), and `fixes` has it as a follow-up,
    53cccf2.
  * Two new goldens: `vb_mean_hessian`, 137's model at the mode and
    integrated, with the correction's steps from the program's log (at the
    mode before the integration, then by configuration), all converged;
    and `family_iidgamma_vb`, 139's, with `iter.max` 24, 25 and 26.

  The package's INLACompat follows: `compat_vb_mean` forms its matrix from
  that iteration's expected curvatures (`compat_precision` with C, as the
  untabulated `GMRFLib_preopt_Qfunc` reads them) in its first
  `hessian_update` iterations and where the steps grow, inverting it as
  `GMRFLib_gsl_spd_inv` does, by Cholesky until a factorisation fails and by
  eigenvalues after (`try_first`), and drops an unconverged correction with
  a warning; `leave_one_out` flags a configuration's CPO where
  `regularisation_check`, with libamath's `exp`, finds the density shaped
  and `compat_cpo_check`, the Gaussian approximation's CPO expanded with the
  fit's finite differences, differs by more than 5%. With the companion,
  every golden written again and the two new ones agree bit for bit: the 85
  test files that the changes select pass. Without it, the grouped rw2diid
  fits, whose θ̂ is 0.35 sd from R-INLA's, differ in one configuration's
  flag (a failure value 0.20 apart; their criteria's tolerance is now 0.6),
  and gamma_inverse's fitted values are compared by their quantiles and
  mode: the mean and sd of 1/η are not finite, and R-INLA's sd of the 24th
  moved from 4.2 to 100 with 137.
