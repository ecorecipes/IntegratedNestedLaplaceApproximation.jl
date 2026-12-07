# 19_overdispersion: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `crab.csv` | The number of satellite males (`satellites`) of 173 female horseshoe crabs, with the female's colour (`color`, 1 to 4), spine condition (`spine`, 1 to 3), carapace width (`width`, cm) and weight (`weight`, kg) | Brockmann (1996), *Ethology* 102, 1–21; brinla's `crab` (Wang, Yue and Faraway 2018), read at commit 80c4ea33 |
| `salm.csv` | The revertant colonies of TA98 salmonella (`y`) on three plates (`rand`, 1 to 18) at each of six doses of quinoline (`dose`, µg per plate), with log(dose + 10) (`ldose`) | Breslow (1984), *Applied Statistics* 33, 38–44; the "Salm" example of the WinBUGS/OpenBUGS examples, volume I. R-INLA's `Salm`, exported by `../export_data.R`. MIT (R-INLA). |

brinla is GPL-2, so `crab.csv` is not checked in:
`R/19_overdispersion.qmd` writes it when rendered (see `.gitignore`).
brinla's columns `WEIGHT` and `WIDTH` hold the width (21 to 33.5 cm) and
the weight (1.2 to 5.2 kg) respectively; the CSV file names them
accordingly. R-INLA is MIT-licensed; the salmonella data come from
Breslow through the BUGS examples, which state no terms of their own,
so the risk in redistributing them under R-INLA's licence is low.

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.

The analyses follow Wang, Yue and Faraway (2018, ch. 4) and the BUGS
"Salm" example; no text or code is copied from them.
