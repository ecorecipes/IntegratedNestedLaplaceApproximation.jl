# 10_cross_validation: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `temperature.csv` | The temporal example of Adin et al. (2024), Section 3.1: `time` (1–2000), a stationary AR(1) series `radiation` with correlation 0.9 and variance 1, its signed square `radiation_sq`, and `temperature`, 30 plus `radiation` plus N(0, 0.05²) noise | Simulated by `../export_data.R` (`Rscript export_data.R 10_cross_validation`) with the seed and calls of the paper's code (<https://github.com/spatialstatisticsupna/INLA_groupCV>, `R/Section3/Example1_TemporalData.R`), so that the series is the one analysed there. Doubles are written with 15 significant digits, which R and Julia read as the same values. MIT, as the repository. |

Adin, A., Krainski, E. T., Lenzi, A., Liu, Z., Martínez-Minaya, J. and
Rue, H. (2024), Automatic cross-validation in structured models: is it
time to leave out leave-one-out? *Spatial Statistics* 62, 100843. The
paper's code states no licence: the data are simulated here, and the
analyses follow the paper; no text or code is copied from it.
