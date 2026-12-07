# 20_zero_inflation: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `articles.csv` | The number of articles (`art`) of 915 biochemistry PhD students in the last three years of their PhD, with their sex (`fem`), marital status (`mar`), number of children under six (`kid5`), the prestige of their PhD department (`phd`) and their mentor's number of articles (`ment`) | Long (1990), *Social Forces* 68, 1297–1316; brinla's `articles` (Wang, Yue and Faraway 2018), read at commit 80c4ea33 |

brinla is GPL-2, so `articles.csv` is not checked in:
`R/20_zero_inflation.qmd` writes it when rendered (see `.gitignore`).
brinla stores the mentors' counts with rounding errors (7.999999 for 8),
which the CSV file rounds to integers.

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.

The analyses follow Wang, Yue and Faraway (2018, ch. 4), the inlabru
article of Perepolkin and Lindgren and Rustand et al. (§3.5); no text or
code is copied from them.
