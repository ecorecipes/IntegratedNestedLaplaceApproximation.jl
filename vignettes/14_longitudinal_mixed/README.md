# 14_longitudinal_mixed: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `reading.csv` | The reading scores (`piat`, the Peabody Individual Achievement Test) of 89 children (`id`) at ages 6.5, 8.5 and 10.5 (`agegrp`) | Singer and Willett (2003), *Applied Longitudinal Data Analysis*, Oxford University Press. Taken from brinla (Faraway, Yue and Wang), the R package of *Bayesian Regression Modeling with INLA* (Wang, Yue and Faraway, 2018), at commit `80c4ea33c4319f194d9212e8b9dfde34396be662` of <https://github.com/julianfaraway/brinla>. GPL-2 (`DESCRIPTION`) or GPL-3.0 (repository). |
| `sleepstudy.csv` | The average reaction times (`Reaction`, ms) of 18 subjects (`Subject`) on each of 10 days (`Days`, 0 to 9) of sleep deprivation, with doubles to 17 significant digits | Belenky et al. (2003), *Journal of Sleep Research* 12, 1–12. lme4's `sleepstudy` (Bates, Mächler, Bolker and Walker, 2015), GPL (≥ 2). |

Both licences are the GNU General Public License, so the files are not
checked in: `R/14_longitudinal_mixed.qmd` writes them when rendered (see
`.gitignore`). The analyses follow the cited books and examples; no text
or code is copied from them.
