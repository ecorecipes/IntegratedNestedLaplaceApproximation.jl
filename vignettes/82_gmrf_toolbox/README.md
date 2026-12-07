# 82_gmrf_toolbox: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `mesh_vertices.csv` | The vertices (`x`, `y`) of a triangulation of the unit square with an extension around it, which fmesher builds from the 200 locations of R-INLA's `SPDEtoy` data (`fm_mesh_2d` with `max.edge = c(0.08, 0.2)`, `offset = c(0.1, 0.3)` and `cutoff = 0.02`) | Written by `../export_data.R` (`Rscript export_data.R 82_gmrf_toolbox`). MIT (R-INLA's `SPDEtoy`). |
| `mesh_triangles.csv` | The triangulation's 1340 triangles, as rows of three vertex numbers (`v1`, `v2`, `v3`) | As above. |
| `germany_graph.csv` | The pairs of neighbouring districts (`i < j`) of the 544 districts of Germany, from R-INLA's `germany.graph`, the graph of its `Germany` data (Knorr-Held and Raßer, 2000, *Biometrics* 56, 13–21) | As above. MIT (R-INLA). |

The analyses follow Rue and Held (2005), chapters 2 and 3, Rue (2001)
and the R-INLA manual pages of `inla.qreordering`, `inla.qsolve`,
`inla.qinv`, `inla.qsample` and `inla.scale.model`; no text or code is
copied from them.
