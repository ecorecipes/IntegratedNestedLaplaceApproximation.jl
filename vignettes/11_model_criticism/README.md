# 11_model_criticism: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `rats.csv` | The weights (`weight`, g) of 30 rats (`rat`) at ages of 8, 15, 22, 29 and 36 days (`day`) | Gelfand, Hills, Racine-Poon and Smith (1990), *JASA* 85, 972–985; the "Rats" example of the WinBUGS/OpenBUGS/MultiBUGS examples, volume I. MultiBUGS is LGPL-3.0 and its example page states no licence for the data, so the file is not checked in: `R/11_model_criticism.qmd` reads the data from <https://www.multibugs.org/examples/latest/Ratsdata.html> when rendered, checks them (150 weights summing to 36398) and writes the file (see `.gitignore`). |

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.
`R/results_conflict.json` holds both builds' conflict p-values.

The analyses follow the cited paper and examples; no text or code is
copied from them.
