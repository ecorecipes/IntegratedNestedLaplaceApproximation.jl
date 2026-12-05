# 21_ordinal_multinomial: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `wine.csv` | 72 ratings of the bitterness of wines (`rating`, 1 to 5) by nine judges (`judge`), two bottles (`bottle`) from each combination of the temperature at crushing (`temp`, cold or warm) and the contact of the juice with the skins (`contact`, no or yes) | Randall (1989), *Biometrical Journal* 31, 781–793; ordinal's `wine` |
| `choices.csv` | Choices (`choice`) of 1000 individuals among three alternatives A, B and C, with each alternative's price (`price_A`, `price_B`, `price_C`) and the individual's income (`income`) | Simulated by `../generate_data.jl` (multinomial logit with price coefficient -1, alternative constants 0, 0.5, 1.5 and income coefficients 0, 0.5, 1) |

The ordinal package is GPL, so `wine.csv` is not checked in:
`R/21_ordinal_multinomial.qmd` writes it when rendered (see `.gitignore`).

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads. `R/results_clmm.json`
holds ordinal's `clmm()` estimates, and `R/results_clogit.json` survival's
`clogit()` estimates for the choices.

The analyses follow Rustand et al. (§3.8) and Serafini's R-INLA vignette
on multinomial logit models; no text or code is copied from them.
