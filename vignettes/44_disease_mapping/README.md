# 44 Disease mapping with the BYM2 model

The vignette follows the steps of Moraga's tutorial on areal data
(*Geospatial Health Data*, 2019, chapters 5 and 6), on the data of Germany
instead of the book's own. No text, figures or code are copied from the
book, whose online text is CC BY-NC-ND 4.0.

## Data

All three files come from R-INLA and are written by
`Rscript export_data.R 44_disease_mapping`. R-INLA is MIT-licensed; the
data themselves come from third parties who state no terms of their own,
so the risk in redistributing them under R-INLA's licence is low.

| File | Source | Licence |
|:--|:--|:--|
| `germany.csv` | R-INLA's `Germany`: deaths from oral cavity cancer (`Y`), expected deaths (`E`) and a smoking index (`x`) in the 544 districts of Germany, 1986–1990 (Knorr-Held and Raßer, 2000, *Biometrics* 56, 13–21; Rue and Held, 2005, *Gaussian Markov Random Fields*) | MIT (R-INLA) |
| `germany_graph.csv` | R-INLA's `demodata/germany.graph`: the districts' neighbours, as the edges `i < j` | MIT (R-INLA) |
| `germany_map.csv` | R-INLA's `demodata/Bym.map`: the districts' boundaries, one row per vertex (`region`, `ring`, `x`, `y`) | MIT (R-INLA) |

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.
