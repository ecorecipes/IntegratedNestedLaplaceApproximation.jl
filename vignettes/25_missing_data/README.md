# 25_missing_data: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `fdgs.csv` | The age (`age`, years), sex (`girl`, 1 for a girl), height (`hgt`, cm) and weight (`wgt`, kg) of 1,043 children of the Fifth Dutch Growth Study 2009 (`id`): the 43 with a missing height or weight and a random sample of 1,000 of the others (R's `set.seed(1)`) | Schönbeck et al. (2011), *PLoS ONE* 6, e27608. mice's `fdgs` (van Buuren and Groothuis-Oudshoorn), licensed under the GPL (2 or 3): not checked in, written by `R/25_missing_data.qmd` when rendered (see `.gitignore`). |
| `nhanes2.csv` | The age group (`age40_59`, `age60_99`, indicators of the two older groups), body mass index (`bmi`, kg/m²) and serum cholesterol (`chl`, mg/dl) of 25 adults of the US National Health and Nutrition Examination Survey | Schafer (1997), *Analysis of Incomplete Multivariate Data*. mice's `nhanes2`, licensed under the GPL (2 or 3): not checked in, written by `R/25_missing_data.qmd` when rendered. |

The vignette follows Gómez-Rubio's *Bayesian Inference with INLA* (2020,
chapter 12). No text, figures or code are copied from the book, whose
online text is CC BY-NC-ND 4.0.
