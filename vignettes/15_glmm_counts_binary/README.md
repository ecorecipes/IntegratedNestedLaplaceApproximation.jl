# 15_glmm_counts_binary: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `nitrofen.csv` | The live offspring (`live`) of 50 water fleas (*Ceriodaphnia dubia*, `id`) in each of three broods (`brood`), at five concentrations of the herbicide nitrofen (`conc`, µg/l), one row per flea and brood | Bailer and Oris (1994); Davison and Hinkley (1997), *Bootstrap Methods and Their Application*, Cambridge University Press. boot's `nitrofen`, licence "Unlimited"; exported in long form by `../export_data.R`. |
| `ohio.csv` | Whether each of 537 children (`id`) wheezed (`resp`) at ages 7 to 10 (`age`, −2 to 1), and whether its mother smoked (`smoke`) | Fitzmaurice and Laird (1993), *Biometrika* 80, 141–151. Taken from brinla (Faraway, Yue and Wang), the R package of *Bayesian Regression Modeling with INLA* (Wang, Yue and Faraway, 2018), at commit `80c4ea33c4319f194d9212e8b9dfde34396be662` of <https://github.com/julianfaraway/brinla>. brinla is GPL-2 (`DESCRIPTION`) or GPL-3.0 (repository), so the file is not checked in: `R/15_glmm_counts_binary.qmd` writes it when rendered (see `.gitignore`). |

The analyses follow the cited books and examples; no text or code is
copied from them.
