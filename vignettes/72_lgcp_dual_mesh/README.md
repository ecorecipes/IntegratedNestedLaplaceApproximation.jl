# 72_lgcp_dual_mesh: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `points.csv` | The 189 points of a log-Gaussian Cox process on the square (0, 3)², with log intensity 3 − 0.5 f(s) + u(s), where f(s₁, s₂) = cos(s₁) − sin(s₂ − 2) and u is a Matérn field (ν = 1) of variance 0.2 and range 1.2, simulated by thinning (`x`, `y`) | simulated by `../generate_data.jl` (MIT), after Krainski et al. (2019, sections 4.1 and 4.2) |
| `lattice.csv` | The field u, drawn jointly with the points, and the log intensity on a 31 × 31 lattice of the square (`x`, `y`, `field`, `log_intensity`) | as above |
| `fires.csv` | The 8488 forest fires of Castilla-La Mancha, Spain, 1998–2007: their locations (`x`, `y`, km), cause, date and burnt area (ha) | spatstat.data's `clmfires`, compiled by Jorge Mateu; GPL (≥ 2); written at render time, not checked in |
| `region.csv` | The vertices of the region's boundary (km) | spatstat.data's `clmfires` window; as above |
| `pixels.csv` | The region's maps in 100 × 100 pixels of 4 km: the coordinates of their centres (`x`, `y`, km), elevation (m), orientation (degrees), slope and land use | spatstat.data's `clmfires.extra$clmcov100`; as above |
| `fires_mesh_vertices.csv`, `fires_mesh_triangles.csv` | The R vignette's mesh of the region (fmesher's `fm_mesh_2d`): its vertices and triangles | built from `region.csv`; as above |

spatstat.data is distributed under the GNU General Public License
(version 2 or later), so the fires' files are not checked in:
`R/72_lgcp_dual_mesh.qmd` writes them when rendered (see `.gitignore`),
with doubles to 17 significant digits.

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.

The analyses follow Krainski et al. (2019, sections 4.1 and 4.2), with
fmesher's integration points in place of the book's dual mesh, and
Gómez-Rubio (2020, section 7.4); no text or code is copied from them.
