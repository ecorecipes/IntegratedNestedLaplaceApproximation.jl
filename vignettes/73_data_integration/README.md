# 73_data_integration: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `presence_absence.csv` | The 666 sites of the Field Survey of the Bat Conservation Trust's National Bat Monitoring Programme, 2005–2015: their coordinates (`x`, `y`, km in the British National Grid, to 6 decimals), the number of point counts made along the transect (`ntrials`, twelve on each walk), and the number in which the serotine bat was detected (`npres`) | Dambly, Isaac, Jones, Boughey and O'Hara (2023), *Ecography*, doi:10.1111/ecog.06391; Dambly (2023), Dryad, doi:10.5061/dryad.zgmsbcch5 (`data_serotine1.RData`); CC0 |
| `presence_only.csv` | The 1374 verified records of the serotine bat in the National Biodiversity Network Atlas, 2005–2015: their coordinates (`x`, `y`) | as above |
| `outline.csv` | The vertices of the outline of Great Britain (`x`, `y`), a closed ring | as above |
| `mesh_fine_vertices.csv`, `mesh_fine_triangles.csv`, and the same for `medium` and `coarse` | The R vignette's three meshes (fmesher's `fm_mesh_2d`): their vertices and triangles | built from `outline.csv`; written at render time, not checked in |

`export_data.R` downloads the data from Dryad, checks the file's SHA-256
digest, and writes the three CSV files, which are checked in. Dryad
publishes its data under CC0. The meshes are written by
`R/73_data_integration.qmd` when it is rendered (see `.gitignore`), with
doubles to 17 significant digits.

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.

The analysis follows Dambly et al. (2023), with the fields alone, as
their covariates are not part of the published data, and inlabru's
article "LGCPs – Multiple likelihoods" (Bachl, 2025) for the
observation models. No text or code is copied from them or from the
authors' code repository, which has no licence.
