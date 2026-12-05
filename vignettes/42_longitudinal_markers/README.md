# 42_longitudinal_markers: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `markers.csv` | Seven markers of 200 subjects (`id`), measured at times `time` = 0, 1, …, 5, half of them treated (`trt`): Gaussian (`y_gauss`), Poisson (`y_count`) and Bernoulli (`y_binary`) markers with correlated random intercepts; a zero-inflated count (`y_zip`); a semicontinuous marker, as whether it is positive (`positive`) and its value when it is (`level`, empty otherwise); a log-normal marker left-censored at its 10% quantile (`y_cens`, holding the limit where `censored` = 1); and an ordinal marker in five classes (`y_ord`) | Simulated by `../generate_data.jl` (`julia --project=. generate_data.jl 42_longitudinal_markers`, seed 20261242), after Rustand, van Niekerk, Krainski and Rue (2026), *Bayesian Survival, Longitudinal, and Joint Models with INLA*, ch. 3. MIT, as the repository. |

The analyses follow the cited book; no text or code is copied from it.
