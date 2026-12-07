# 80_integration_strategies: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `ar1.csv` | An AR(1) series with correlation 0.9 at 100 times, standardised (`x`), and its observations with Gaussian noise of standard deviation 0.1 (`y`), after the example of Rue's R-INLA vignette "User defined integration points" | Simulated by `../generate_data.jl` (`julia --project=. generate_data.jl 80_integration_strategies`, seed 20261213). MIT, as the repository. |
| `regression.csv` | 50 observations `y` of 1 + `x` plus Gaussian noise of standard deviation 0.2, for standard normal `x`, after the same vignette's second example | As above. |
| `epil.csv` | R-INLA's `Epil`: seizure counts of 59 patients at four visits in a randomised trial of progabide (Thall and Vail, 1990, *Biometrics* 46, 657–671), the "Epil" example of the WinBUGS/OpenBUGS examples, volume I; with the centred covariates of R-INLA's version of the example | Written by `../export_data.R` (`Rscript export_data.R 80_integration_strategies`). MIT (R-INLA). |

The analyses follow Rue's R-INLA vignette on user-defined integration
points and Gómez-Rubio (2020), section 2.5.1; no text or code is copied
from them.
