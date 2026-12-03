# Data of `14_group_cv`

`temperature.csv` is simulated by `data.R` (with R's `set.seed(123)`, as in
the paper's code): `time` (1–2000), an AR(1) series `radiation` with
correlation 0.9 and unit marginal variance, its signed square
`radiation_sq`, and `temperature = 30 + radiation + N(0, 0.05²)` noise. The
values are written with 15 significant digits, which R and Julia parse to
the same doubles.

The design is the temporal example (Section 3) of Adin, A., Krainski, E.
T., Lenzi, A., Liu, Z., Martínez-Minaya, J. and Rue, H. (2024), Automatic
cross-validation in structured models: is it time to leave out
leave-one-out? *Spatial Statistics* 62, 100843
([doi:10.1016/j.spasta.2024.100843](https://doi.org/10.1016/j.spasta.2024.100843)),
whose code is at <https://github.com/spatialstatisticsupna/INLA_groupCV>
(commit `8cc05f8`, no licence stated). The simulated data are generated
here, not copied.
