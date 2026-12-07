# 16_crossed_effects: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `salamander.csv` | 360 pairings of salamanders in three experiments: whether they mated (`mate`), the populations of the female and the male (`cross`, roughbutt `R` or whiteside `W`), the experiment (`experiment`), and the female and the male, numbered 1 to 20 within the experiment (`female`, `male`) | McCullagh and Nelder (1989), *Generalized Linear Models*, 2nd edition, §14.5, Chapman & Hall; glmm's `salamander` |

The data come from the R package glmm (Knudson, 2024, version 1.4.5),
which is GPL-2, so the file is not checked in: `R/16_crossed_effects.qmd`
writes it when rendered (see `.gitignore`). It renumbers glmm's labels of
the animals (10 to 69) within each experiment; as in the R-INLA example
(Jamil, 2025), the animals of the first two experiments, the same
animals, have the same numbers.

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads. `R/results_mcmc.json`
holds the summaries of the R vignette's MCMC draws (JAGS) and the
densities of the hyperparameters.

The analysis follows the R-INLA example of Jamil (2025) and the analyses
of Karim and Zeger (1992), Breslow and Clayton (1993) and Fong, Rue and
Wakefield (2010); no text or code is copied from them.
