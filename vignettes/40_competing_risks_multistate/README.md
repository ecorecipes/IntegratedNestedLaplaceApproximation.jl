# 40_competing_risks_multistate: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `competing.csv` | Competing risks of 300 subjects (`id`), half of them treated (`trt`), followed for 4 years: the time of the first event or of censoring (`time`, years) and its cause (`event1`, `event2`; both 0 if censored), from constant cause-specific hazards 0.5 exp(0.5 trt) and 0.3 exp(−0.5 trt) | Simulated by `../generate_data.jl` (`julia --project=. generate_data.jl 40_competing_risks_multistate`, seed 20261240), after Rustand, van Niekerk, Krainski and Rue (2026), *Bayesian Survival, Longitudinal, and Joint Models with INLA*, sec. 2.8. MIT, as the repository. |
| `illness_death.csv` | An illness–death process of 500 subjects (`id`), half of them treated (`trt`): the time of the first transition or of censoring at 4 years (`time1`), whether it was to illness (`ill`) or to death (`dead1`), and, for the ill, the time of death or of censoring 4 years after the illness (`time2`) and whether they died (`dead2`), from constant transition hazards 0.5 exp(1.2 trt), 0.3 exp(−0.2 trt) and 0.1 exp(−1.5 trt) | As above, after sec. 2.9. |

The analyses follow the cited book; no text or code is copied from it.
