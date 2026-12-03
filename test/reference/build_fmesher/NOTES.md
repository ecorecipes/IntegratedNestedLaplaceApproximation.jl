# fmesher and inlabru with their fixes (`Rlib-fmesher-fixes`)

The owner's decision of 2026-12-02 (docs/src/design.md, "Upstream bugs"): fmesher's and
inlabru's goldens come from the forks' fixed builds, as R-INLA's come from
its fixed program (test/reference/build_inla/NOTES.md, "R-INLA with the
fixes"), and `INLACompat` follows them.

## The builds

* **fmesher:** the branch `reference` of https://github.com/ecorecipes/fmesher,
  which is its `fixes` without the fixes of reports 006 (`exactinit()`, the
  robust predicates) and 016 (the in-circle test by its sign), as the
  owner's mesh decision keeps default meshes on fmesher's in-circle
  tolerance, with `exact_predicates = true` as an option. `reference` is
  `fixes` rebased with those two commits dropped (no conflicts), and is
  rebuilt whenever `fixes` changes. At 9802ca5d it is `fixes` 213917a1 less
  9930b204 (006) and 93ce430d (016). fmesher's own tests pass on it (454,
  2 skipped; `fixes` has two more, those of 016). `fixes` has moved on
  since by FORK.md commits only (d6d05a5f); `reference` is rebuilt when
  its code changes.
  016 also holds a fix that is not about the predicates: when a big
  triangle's Steiner point cannot be inserted, fmesher erases the triangle
  from the skinny queue instead of the big one, so the refinement repeats
  it for ever (the port's `RefinementError` in both numerics unless
  `exact_predicates = true`). Leaving 016 out leaves that bug in the
  reference too, deliberately: alone, it turns that hang into a refinement
  that grows without end (below, "016's queue part alone"; the owner's
  decision of 2026-12-01).
* **inlabru:** the branch `fixes` of https://github.com/ecorecipes/inlabru,
  575b0037.
* Both are installed in `$INLA_REFERENCE_DIR/Rlib-fmesher-fixes` (its
  `BUILDS.txt` names the commits) by `build.sh` here, with the packages they
  import from `$INLA_REFERENCE_DIR/Rlib`.
* `golden_io.R` loads them by default (`FMESHER_REFERENCE = "fixes"`;
  `"official"` keeps the setup script's packages): it unloads the INLA and
  fmesher that the setup script loaded, puts the library first on
  `.libPaths()` and loads INLA again, over the fixed fmesher, before the
  inla program's switch (`INLA_REFERENCE_BINARY`, still `fixes`, whose R
  package it then loads). Goldens record it as `reference.fmesher`, which
  `compare_goldens.py` ignores, as it does `reference.binary`.
* Two more builds of fmesher alone give the goldens of the predicates'
  fixes, each in a library of its own with its `BUILDS.txt`, which
  `Rlib-fmesher-fixes/BUILDS.txt` lists too (`build.sh` with `LIB_NAME`;
  golden_io.R's `FMESHER_FIXES_BUILD` names the library, and the scripts
  set it): `fixes` with all its fixes (d6d05a5f) in
  `$INLA_REFERENCE_DIR/Rlib-fmesher-fixes-all`, for `fm_mesh_2d_exact_predicates`
  (`FMESHER_MESH_VARIANT=exact_predicates`, the reference for
  `exact_predicates = true`), and `reference` with fix/006 (09a05c8c, picked
  without conflicts) in `$INLA_REFERENCE_DIR/Rlib-fmesher-exactinit`, for
  `fmesher_rcdt_exactinit` (`FMESHER_RCDT_VARIANT=exactinit`, the reference
  for `ExactNumerics`' exact orientation predicates). Against
  `fm_mesh_2d.json` and `fmesher_rcdt.json`, now the reference build's,
  the same cases differ as against the official build's (19 and 1), with
  the same meshes.

## Goldens

The 63 scripts of main a377da0 that call fmesher or inlabru (every script
whose source names `fm_`, fmesher, inlabru, `bru`, `inla.mesh`, `inla.spde`,
`inla.barrier`, `inla.nonconvex`, `inla.delaunay`, `inla.simplify`,
`inla.contour`, `inla.diameter`, `lgcp` or sf, less `matern_cov_oscillating`
and `compat_parity_binomial`, which match only in comments) were run with the fixed builds
(`run_goldens.sh fixes <dir>`, serially, 133 files, 15 minutes) and with the
official ones (`FMESHER_REFERENCE=official`, the same inla program), and
compared (`compare_goldens.py`). Two
scripts needed changes, as the fixes turn bugs that they record into
errors or results:

* `fm_lattice.R`: `fm_lattice_Nd` with a duplicated axis value is an error
  with 009's fix ("The x elements must not contain duplicated values."),
  which the golden records (`nd.list.error`).
* `fmesher_rcdt_sphere.R`: its four `hangs` cases finish with 032–035's
  fixes (252, 3220, 300 and 124 vertices; with `fixes`' 006 and 016 too, 252,
  3215, 300 and 559), so the golden has their meshes.

With the official packages, the goldens are main's but for three: the
draws of `bru_api_predict` and `bru_diagnostics_lgcp`, which differ between
any two runs, and `prior_gaps`, whose `pc_ar` fit is not main's with
today's fixed inla program and R package either (deterministic, and the same
with the official fmesher: not about fmesher; its committed golden is
older). With the fixed packages, 23 goldens change by the fixes (and
`bru_api_predict` by its draws only); 109 are identical. By fix (a golden
can be under several):

* fmesher 001 (degree-2 clamped free end): `spde_mesh1d_degree2` (its
  free-clamped mesh: `g2`, `g02`, `g12`, `d2A`)
* 002 (degree-2 cyclic first derivative): `spde_mesh1d_degree2` (its
  cyclic mesh: `g1`, `g01`, `g12`, `dA`), `fmesher_bugs` (`cyclic_degree2`)
* 003 (cyclic degree-2 rows with NA points): `fmesher_bugs`
  (`cyclic_degree2`: `A`, `dA`, `d2A`)
* 004 (cyclic degree-2 FEM range): `fmesher_bugs` (`cyclic_degree2`'s
  `fem`)
* 005 (cyclic direct integration): `fmesher_bugs` (`cyclic_direct`)
* 007 (points on edges): `fm_evaluator` (`toy`: a point no longer missed),
  `compat_parity_spde` (the 101 × 101 grid's projector, so the fit's
  predictions)
* 008 (half arcs of sphere lines): `fm_int_sphere_lines` (`plain`,
  `sphere`, `radius`)
* 009 (duplicated lattice axes): `fm_lattice` (`nd.list`, an error)
* 012 (sphere barycentric coordinates): `fmesher_locator_sphere`,
  `spde_sphere_mesh`, `spde_sphere_gaussian` (its projector, so the fit),
  `fm_evaluator` (`globe`), `fm_fem_extras` (`deriv_s2`), `fm_tensor`
  (`three`, with a sphere mesh); and every refined sphere mesh, as the
  generator's `MeshC::insertNode` interpolates the quality limits of new
  points with them: `fm_mesh_2d_sphere` (its 15 changed cases, all from 012
  alone, the unit sphere's and the globe CRS's), `fmesher_rcdt_sphere`
  (`sphere_boundary`, `sphere_cap_refined`, `sphere_global`; with 032,
  `sphere_radius`; and the meshes of the four `hangs` cases once they
  finish)
* 015 (a single `max.n.strict`): `fm_mesh_2d` (`max_n_strict_one`: 400
  vertices, 841 before)
* 019 (`concave = 0` hulls): `fm_hull` (`basic`, boundary segments)
* 020 (`fm_segm_split`'s boundary flags): `fm_segm_ops` (`split`)
* 022 and 023 (datums): `fm_crs` (the CRSs read from strings, their WKT,
  WGS 84 to the British National Grid with fmesher's and sf's CRSs)
* 024 (sf geometries' transformations): `fm_crs` (`polygons`: `oblique`,
  `globe_fails`)
* 025 (lattices in another CRS): `fm_crs` (`meshes`: `planar_lattice` and
  its evaluator)
* 027 (degree-0 derivatives): `fm_fem_extras` (`mesh1d` derivatives, an
  error before)
* 028 (sphere B-splines' radius): `fm_raw_basis` (`spline_radius2`)
* 031 (the intersection's CRS): `fm_mesh_intersection_sphere`
  (`sf.crs_null`)
* 032 and 035 (spheres of radius other than 1; a Steiner point equal to a
  vertex): `fmesher_rcdt_sphere` (`sphere_radius`, with 012; the `hangs`
  cases `sphere_hang_walk`, `sphere_hang_steiner` and `sphere_hang_big` by
  032, `sphere_hang_steiner_unit` by 035)
* 034 and 038 (crossing points, the constraint insertion's tolerance):
  `fm_mesh_intersection_sphere` (`globe_error`: the globe mesh intersects;
  neither fix alone), `fm_int_sphere_lines` (`radius`'s split points, by
  034, with 008's weights)

Each attribution was checked with builds of single fixes on `devel`
(a library per fix): the sphere meshes with 012, 013, 032, 033, 034, 035
and 038, case by case (033 and 013 change none).
* 037 (sphere line weights with a CRS): `fm_int_sphere_lines` (`lonlat`)
* inlabru 012 (correlation bands' bounds): `bru_spde_posterior`,
  `bru_spde_posterior_1d`, `matern_cov` (`R1`, `R2` and `S2` correlations)
* inlabru 013 (covariance band at sd 0): `matern_cov`
  (`R2_covariance_sd0`)
* inlabru 015 (inlabru's `lgcp_IC()` of intercept-only models): `bru_diagnostics_lgcp`

No golden changes by fmesher's 010, 011, 013, 014, 017, 018, 021, 026,
029, 030 (documentation), 036 and 038 alone, nor by inlabru's 001–011,
014 and 016: their cases are not in the goldens, or the fixes turn errors
into results that no script records.

## Committed goldens (phase 2, step 1)

On main 7dfc534 (tag `official-fmesher-inlabru-final`, local: the last tree
whose fmesher and inlabru goldens are the official packages'), the 66
scripts (a377da0's 63, and `fm_bary`, `fm_hull_geometry` and
`fm_mesh_intersection_fixes`, added since: `git diff --name-only a377da0
7dfc534 -- test/reference/R`) were run again with the fixed builds
(`run_goldens.sh fixes`, serially, 136 files, 10 minutes). The 133 files of a377da0's scripts
are those of the first run, but for the draws of `bru_api_predict` and
`bru_diagnostics_lgcp`. Against main's goldens, 28 differ; 26 are
committed:

* the 23 of the list above;
* `fm_bary` (new): 012 (`globe` and `sphere`: `where`, and `fm_bary_loc`'s
  `globe_loc` and `sphere_loc`) and 039 (`m1c_loc`, the cyclic mesh's
  `fm_bary_loc`: 7, 7 and 7.5 where official fmesher gives 3, 3 and 1.5);
* `fm_hull_geometry` (new): 019 (`line_basic`, a hull with `concave = 0`,
  is a boundary);
* `fm_mesh_intersection_fixes` (new): its golden came from `fixes` with all
  its fixes (5f3e776b); `reference` leaves out 006 and 016, which change the
  planar base mesh (`base_tv`) and so its four intersections (52 triangles
  each, as before), and number the globe mesh's triangles differently
  (`globe_tv`; its three intersections are the same). The script now takes
  the build from golden_io.R (`FMESHER_REFERENCE`, recorded in the golden as
  `fmesher_build`).

Not committed: `bru_api_predict` (only its draws differ) and `prior_gaps`
(R-INLA's fix 120, not fmesher's: rinla-fork-2 commits it). golden_io.R
records the build as `reference.fmesher` ("fixes: " and its line of the
library's BUILDS.txt), which compare_goldens.py ignores. The goldens of
`exact_predicates` (`fm_mesh_2d_exact_predicates` from `fixes` with all its
fixes, `fmesher_rcdt_exactinit` from `reference` with 006) come with the
mesh generator's changes (step 2). The new goldens' tests are
test/spde/test_barycentric.jl, test_nonconvex_hull.jl and
test_mesh_intersection.jl.

### 016's queue part alone

016's second part (a big triangle whose Steiner point cannot be inserted
is erased from the skinny queue, which is empty at that point, instead of
the queue of big triangles) was built alone on `reference` (a local branch
`reference-016-queue` of the fork, 7f3a7ba8, with a testthat test). It changes none of the 53 default meshes
(`fm_mesh_2d`, `fmesher_rcdt`) nor the sphere meshes (`fm_mesh_2d_sphere`,
`fmesher_rcdt_sphere`), as expected: without it, that path never returns,
so a refinement that finishes never takes it. Alone it does not make small
coordinates work: on 016's points on a 1e-4 scale, with the in-circle
tolerance, the refinement no longer repeats one triangle but grows without
end (1000, 3000, 10000 and 30000 vertices with those `max.n`, in under a
second, the longest edge 1.04e-4 throughout, 7 times `max.edge`; without
`max.n` it had not finished after 120 s), where `fixes` gives 107 vertices.

## Dry run (phase 1)

The 23 changed goldens copied over main's (a377da0), and the 16 test
files that read them run with the companion (`INLA_TEST_FILES`, 9.5
minutes): 2480 pass, 132 fail, 9 errors. Every failure is a check
of `INLACompat` against a golden that a fix changed, or a test that asserts
the bug; none is elsewhere. By area, with the fix, the failing checks and
the port's code that reproduces official fmesher or inlabru (to follow the
fix, or to remove):

**The mesh generator** (FmesherRCDT, src/spde/fmesher; mesh_generation.jl,
mesh_intersection.jl)

* 012: test_mesh_generation:277 (the 15 sphere cases), :288;
  test_fmesher_rcdt:111/116 (`sphere_boundary`, `sphere_cap_refined`,
  `sphere_global`). `barycentric` in fmesher/mesh.jl (spherical area ratios
  in both numerics), used by `insert_node!` in meshc.jl (split pattern,
  quality-limit interpolation): the fix's gnomonic coordinates.
* 032 and 035: test_fmesher_rcdt:111 (4 errors: the `hangs` cases raise
  `RefinementError`, now meshes), :111/114 (`sphere_radius`), :116
  (`sphere_hang_steiner`, `sphere_hang_big`). The `M.compat` paths of
  fmesher/mesh.jl and meshc.jl: the π/R cap test, the arcs as angles (033),
  the crossing point on the unit sphere (034), `insert_node!`'s copy of a
  vertex (035), and the cycle and no-progress guards that raise
  `RefinementError` where official fmesher hangs.
* 015: test_mesh_generation:101/102/131 (`max_n_strict_one`: 400 vertices,
  841 before). mesh_generation.jl's refinement options (~L110): a single
  `max_n_strict` limits only the inner layer under `INLACompat`.
* 034 and 038: test_mesh_intersection:95 (`globe_error`). mesh_intersection.jl
  (on main): `INLACompat`'s `ArgumentError` for radius ≠ 1, and the
  absolute tolerance of the constraint insertion (`CDTSplitSegment`); the
  038 port (branch fmesher-cdt-tolerance, 1000740) has them under
  `ExactNumerics` only.
* 013 (no golden): `insert_node!` checks only the first coordinate under
  `INLACompat` (`bad = M.compat ? bary[1] < limit : ...`).
* 014 and 017 (no golden): already adopted under `ExactNumerics` only.

**Barycentric coordinates, bases, hulls, CRSs, lattices and projectors**

* 001: test_degree2:34/38 (clamped `d2A`, `g2`). bspline.jl
  `bspline_boundaries` (L128, `fmesher ? -dx[e] : -d2x[e]`).
* 002, 003 and 004: test_degree2:33/37 (cyclic `dA`, `g1`), :60/62/66/67
  (`cyclic_degree2`: `A`, `dA`, `d2A`, `fem`). bspline.jl L110 (`dr`),
  L111 (`shifted`), L221 (`last_end`); the tests assert that
  `ExactNumerics` differs from the golden, which inverts.
* 005: test_lgcp:46/47/49/53 (cyclic `:direct` `fm_int`).
  src/bru/integration.jl (~L322: `INLACompat` leaves the wrapping interval
  out).
* 007: test_lattice:112–114 (`toy`: a point no longer missed),
  test_stack:185–196 (1 error) and golden.jl:283/284 (`compat_parity_spde`'s
  prediction grid). `FmesherLocator` in fmesher_locator.jl, which reproduces
  the locator that misses points on edges.
* 008 and 037: test_sphere_lines:27 (`plain`, `sphere`, `radius`: half
  arcs), :31 (`lonlat`: km on WGS 84). src/bru/sphere_integration.jl
  (`fmesher_arc_points`, `fmesher_geodesic_points` and the `INLACompat`
  CRS path, L78 and L118; the latter's `geodesic_km` is the GPL hook).
* 009: test_lattice:98/99 (2 errors: the golden is an error now).
  lattice.jl drops duplicated axis values in both numerics; follow the
  fix's error.
* 012: test_sphere:46–48, 77/79/82, 104 and golden.jl:225–233 (the sphere
  fit, through its projector); test_lattice:189/190 (`globe` evaluator);
  test_tensor:33/41; test_fem_extras:96 (`deriv_s2`). `sphere_barycentric`
  in sphere.jl (`INLACompat`'s area ratios, L222 for the locator).
* 019: test_nonconvex_hull:69. nonconvex_hull.jl (`concave = 0` hulls as
  interior segments under `INLACompat`).
* 020: test_nonconvex_hull:132. segments.jl (`split_segments`' boundary flags
  under `INLACompat`).
* 022 and 023: test_crs:49, 83, 97. crs.jl (L124–131, the text read as
  `fm_crs` reads it) and reproject.jl (L143–184, radii and datums).
* 024: test_crs:109/111. reproject.jl (sf geometries' transformations).
* 025: test_crs:138/143. evaluator.jl `crs_lattice` (L96: the vertices in
  the mesh's coordinates under `INLACompat`).
* 027: test_fem_extras:76 (2 errors: matrices now). basis_extras.jl L74
  (`INLACompat`'s error for degree-0 derivatives).
* 028: test_matern:32. raw_basis.jl L51 (`INLACompat` takes the unit
  sphere's z).
* 031 (no failure): mesh_intersection.jl keeps the CRS in both numerics.
* 010, 011, 021, 029, 036 (no golden; check the ports' `INLACompat`
  paths), 030 (documentation), 039 and 040 (fmesher-bary, not on main).

**inlabru**

* 012 and 013: test_bru:885/886 (6 cases each), 935/936. The port
  corrects both in both numerics; the tests swap the golden's correlation
  bounds back (`lower, upper = ... (o.upper, o.lower)`) and must not now,
  and `R2_covariance_sd0` can compare with the golden's band.
* 015: test_lgcp:343. The port is finite; the test asserts the golden's
  NaN.

## Phase 2

* Step 1 (`fixed-references` 6dece61): main 7dfc534 merged (tag
  `official-fmesher-inlabru-final`, local), the goldens committed (above).
* Step 2, the mesh generator and inlabru's tests (`fixed-references`): the
  predicates' goldens from their builds (above); `INLACompat` follows the
  fixes in FmesherRCDT (src/spde/fmesher), mesh_generation.jl and
  mesh_intersection.jl, whose emulations of official fmesher are gone:
  * 012: `barycentric`'s gnomonic coordinates, in both numerics (the
    owner's decision of 2026-12-01);
  * 013, 014, 017: their fixes, unconditional (the merged limits by
    fmesher's rule, -1 until set); 018: the cyclic walk over the list's
    entries, which is what libc++'s circular list gave;
  * 015: a single `max_n_strict` for both layers;
  * 032–035: the cap test, the split angle, the crossing points on the
    mesh's sphere, no copies of a vertex; `RefinementError`'s hints about
    spheres of radius other than 1 and large coordinates are gone;
  * 034, 038: `mesh_intersection` directly on the mesh's sphere and with
    the relative tolerance in both numerics (no `ArgumentError` for radius
    ≠ 1, no unit-sphere-and-scale path);
  * 016: still `RefinementError` in both modes on coordinates around 1e-4,
    with a message that suggests `exact_predicates = true` or rescaling;
  * inlabru 012, 013, 015: the tests compare with the fixed goldens (the
    port already gave the fixed results in both numerics).
* The barycentric, basis, hull, CRS, lattice, projector and integration
  paths (001–005, 007–009, 011, 012's projector, 019, 020, 022–025,
  027–029, 037, 039, 040) are the fmesher-gaps agent's, on its branch
  `fixed-fmesher-paths` from 6dece61.
* The vignettes' R companions that use fmesher or inlabru (05, 06, 07, 17,
  18, 19) come with the final vignette refresh.
* The 3-D goldens (`fm_mesh_3d`, now with `fm_bary_simplex` and
  `fm_bary_loc`, and `spde_3d_gaussian`), regenerated on `fmesher-mesh3d`
  with the reference builds, are identical with the official packages'
  (`FMESHER_REFERENCE=official`): no fix touches fmesher's 3-D code.
* `prior_gaps`: R-INLA's fix 120, committed by rinla-fork-2.
