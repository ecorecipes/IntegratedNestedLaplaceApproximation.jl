# 58_barrier: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `truth.csv` | A field simulated from the Barrier model (range 3, 0.3 in the barrier, standard deviation 1) on the square (0, 10)², with a wall 0.5 wide along y = 5 that has an opening 0.2 wide in the middle, on a 61 × 61 lattice of (2, 8)² (`x`, `y`, `field`) | simulated by `../generate_data.jl` (MIT), after Bakka's "Simulation and inference with the Barrier model" (BTopic103) |
| `points.csv` | Observations of the field with noise of standard deviation 0.2 at 459 points drawn uniformly in (2, 8)², outside the wall (`x`, `y`, `value`) | as above |

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.

The analysis follows Bakka's BTopic103 and Krainski et al. (2019,
section 5.2); no text or code is copied from them.
