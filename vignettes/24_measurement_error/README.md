# 24_measurement_error: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `simulated.csv` | 100 responses `y` = 1 + 5`x` + N(0, 1), the true covariate `x` ~ N(0, 1), its measurement `w` = `x` + N(0, 1/`d`) and the error scales `d`, uniform on [0.5, 1.5] | Simulated by `../generate_data.jl` (`julia --project=. generate_data.jl 24_measurement_error`, seed 20261205), after the simulation of Wang, Yue and Faraway (2018), *Bayesian Regression Modeling with INLA*, ch. 10. MIT, as the repository. |
| `framingham.csv` | 1615 men of the Framingham heart study: `AGE`, two systolic blood pressures at exam 2 (`SBP21`, `SBP22`) and at exam 3 (`SBP31`, `SBP32`), smoking (`SMOKE`) and the first evidence of coronary heart disease at exams 3 to 6 (`FIRSTCHD`) | Carroll, Ruppert, Stefanski and Crainiceanu (2006), *Measurement Error in Nonlinear Models*, 2nd edition. Taken from brinla (Faraway, Yue and Wang), the R package of Wang, Yue and Faraway (2018), at commit `80c4ea33c4319f194d9212e8b9dfde34396be662` of <https://github.com/julianfaraway/brinla>. GPL-2 (`DESCRIPTION`) or GPL-3.0 (repository): not checked in, written by `R/24_measurement_error.qmd` when rendered (see `.gitignore`). |
| `bronch.csv` | 1246 workers of a plant in Munich: chronic bronchitis (`cbr`), the log of the dust concentration assigned to their work place (`dust`), smoking (`smoking`) and the duration of exposure (`expo`), with doubles to 17 significant digits | Carroll et al. (2006), as above. brinla, as above: not checked in. |

The analyses follow the cited book and paper (Muff et al., 2015); no
text or code is copied from them.
