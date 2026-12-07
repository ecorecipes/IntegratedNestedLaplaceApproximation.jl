# 69_spatiotemporal_lgcp: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `sightings.csv` | The 2373 sightings of the four seasons of the survey: their coordinates (`x`, `y`, km, UTM zone 32) and season | inlabru's `mrsea$points`, imported from MRSea (Scott-Hayward, Walker and Mackenzie); GPL (≥ 2; MRSea GPL-3); written at render time, not checked in |
| `transects.csv` | The 9232 segments of the transects, 2308 in each season, one row per vertex (`segment`, `season`, `weight`, the segment's survey effort in km, and `x`, `y`) | `mrsea$samplers`; as above |
| `boundary.csv` | The vertices of the survey region's boundary | `mrsea$boundary`; as above |
| `mesh_vertices.csv`, `mesh_triangles.csv` | The mesh that inlabru provides with the data: its vertices and triangles | `mrsea$mesh`; as above |

inlabru and MRSea are distributed under the GNU General Public License,
so these files are not checked in: `R/69_spatiotemporal_lgcp.qmd` writes
them when rendered (see `.gitignore`), with doubles to 17 significant
digits.

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.

The analysis follows inlabru's article "LGCPs – An example in space and
time" (Bachl and Lindgren); no text or code is copied from it.
